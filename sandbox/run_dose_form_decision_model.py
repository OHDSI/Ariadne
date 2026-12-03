"""
Experiment: assign OMOP dose forms to dm+d drug rows with a TypeSafe System One decision model (Jev).

Each drug row is one `choice` question over the allowed dose forms (no no_match option). Dose forms with
probability > MIN_PROBABILITY are written to the output CSV; drugs without any get one row with an empty mapping.
Responses are cached per row index, so re-runs only call the API for missing rows.
"""

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "data" / "sample_data" / "drug_codes_2_sample.csv"
INPUT_DICT_MD = ROOT / "data" / "sample_data" / "drug_codes_2_dictionary.md"
DOSE_FORMS_CSV = ROOT / "sandbox" / "dose_forms_selection.csv"
GOLD_STANDARD_CSV = ROOT / "data" / "gold_standards" / "drug_dose_forms.csv"
RESPONSES_FOLDER = ROOT / "data" / "decision_model_dose_form_responses"
OUTPUT_CSV = ROOT / "sandbox" / "dose_form_mapping_results.csv"

API_URL = "https://api.typesafe.ai/v1/systemone"
API_KEY_ENV_VAR = "TYPESAFE_API_KEY"
MODEL = "jev-1.13.0"
QUESTION_ID = "dose_form"
MIN_PROBABILITY = 0.01
TIMEOUT_SECONDS = 60
MAX_RETRIES = 3
INPUT_COST_PER_MILLION = 0.042
OUTPUT_COST_PER_MILLION = 0.0
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}

INSTRUCTIONS = """Which of the candidate OMOP dose forms best describes the drug product in the state?
Choose the closest form even if it is not an exact match, considering physical form, release characteristics and route of administration.

The state contains columns from the UK dm+d (Dictionary of medicines and devices). Column dictionary:

{dictionary}
"""


def call_api(request_body: dict) -> dict:
    api_key = os.getenv(API_KEY_ENV_VAR)
    if not api_key:
        raise EnvironmentError(f"Environment variable {API_KEY_ENV_VAR} is not set.")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        if attempt > 0:
            time.sleep(2 ** (attempt - 1))
        try:
            response = requests.post(API_URL, headers=headers, json=request_body, timeout=TIMEOUT_SECONDS)
        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = e
            continue
        if response.status_code in RETRY_STATUS_CODES:
            last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
            continue
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
        return response.json()
    raise RuntimeError(f"API call failed after {MAX_RETRIES + 1} attempts: {last_error}")


def parse_answer(response: dict, option_keys: list[str]) -> tuple[dict[str, float], float | None]:
    try:
        answer = response["answers"][QUESTION_ID]
        probabilities = {str(k): float(v) for k, v in answer["probabilities"].items()}
    except (KeyError, TypeError, ValueError) as e:
        raise RuntimeError(f"Unexpected response: {e}") from e
    missing = [key for key in option_keys if key not in probabilities]
    if missing:
        raise RuntimeError(f"Response is missing options: {missing}")
    confidence = answer.get("confidence")
    return {key: probabilities[key] for key in option_keys}, (float(confidence) if confidence is not None else None)


def build_state(row: pd.Series) -> dict:
    return {column: value for column, value in row.items() if pd.notna(value) and str(value).strip() != ""}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    RESPONSES_FOLDER.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(GOLD_STANDARD_CSV, dtype={"drug_code": str})
    # A drug can have multiple acceptable gold standard dose forms
    gold_ids = gold.groupby("drug_code")["dose_form_concept_id"].agg(lambda ids: {int(i) for i in ids}).to_dict()
    gold_names = gold.groupby("drug_code")["dose_form_concept_name"].agg("; ".join).to_dict()
    # Keep the original row index so cached responses stay valid
    drugs = pd.read_csv(INPUT_CSV, dtype=str)
    drugs = drugs[drugs["APPID"].isin(gold_ids.keys())]
    dose_forms = pd.read_csv(DOSE_FORMS_CSV)
    names = {str(int(r.concept_id)): r.concept_name for r in dose_forms.itertuples()}
    criteria = {key: {"name": name} for key, name in names.items()}
    option_keys = list(criteria.keys())
    instructions = INSTRUCTIONS.format(dictionary=INPUT_DICT_MD.read_text(encoding="utf-8"))

    input_tokens = output_tokens = 0
    output_rows = []
    best_guess_correct = []
    for n, (index, row) in enumerate(drugs.iterrows(), start=1):
        gold_id_set = gold_ids[row["APPID"]]
        base = {
            "APPID": row.get("APPID"),
            "NM_AMPP": row.get("NM_AMPP"),
            "VPID": row.get("VPID"),
            "NM_VMP": row.get("NM_VMP"),
            "DOSE_FORM": row.get("DOSE_FORM"),
            "gold_dose_form_concept_id": ";".join(str(i) for i in sorted(gold_id_set)),
            "gold_dose_form_concept_name": gold_names[row["APPID"]],
        }
        request_body = {
            "model": MODEL,
            "state": build_state(row),
            "questions": {
                QUESTION_ID: {"type": "choice", "instructions": instructions, "criteria": criteria}
            },
        }
        response_file = RESPONSES_FOLDER / f"response_{index}.json"
        request_file = RESPONSES_FOLDER / f"request_{index}.json"
        try:
            if response_file.exists():
                response = json.loads(response_file.read_text(encoding="utf-8"))
                probabilities, confidence = parse_answer(response, option_keys)
            else:
                response = call_api(request_body)
                probabilities, confidence = parse_answer(response, option_keys)
                usage = response.get("usage") or {}
                input_tokens += int(usage.get("input_tokens") or 0)
                output_tokens += int(usage.get("output_tokens") or 0)
                response_file.write_text(json.dumps(response, indent=2), encoding="utf-8")
                request_file.write_text(json.dumps(request_body, indent=2, ensure_ascii=False), encoding="utf-8")
        except (RuntimeError, requests.RequestException, ValueError) as e:
            logging.warning("Row %s (%s) failed: %s", index, base["APPID"], e)
            probabilities, confidence = {}, None

        if probabilities:
            best_guess_correct.append(int(max(probabilities, key=probabilities.get)) in gold_id_set)
        selected = sorted(
            ((k, p) for k, p in probabilities.items() if p > MIN_PROBABILITY), key=lambda kp: kp[1], reverse=True
        )
        if selected:
            for key, probability in selected:
                output_rows.append(
                    {
                        **base,
                        "dose_form_concept_id": int(key),
                        "dose_form_concept_name": names[key],
                        "probability": probability,
                        "confidence": confidence,
                        "agrees_with_gold_standard": int(key) in gold_id_set,
                    }
                )
        else:
            output_rows.append(
                {**base, "dose_form_concept_id": None, "dose_form_concept_name": None,
                 "probability": None, "confidence": confidence,
                 "agrees_with_gold_standard": False}
            )
        if n % 25 == 0:
            logging.info("Processed %d / %d drugs", n, len(drugs))

    result = pd.DataFrame(output_rows)
    result["dose_form_concept_id"] = result["dose_form_concept_id"].astype("Int64")
    result.to_csv(OUTPUT_CSV, index=False)
    cost = (input_tokens * INPUT_COST_PER_MILLION + output_tokens * OUTPUT_COST_PER_MILLION) / 1_000_000
    logging.info("Wrote %d rows for %d drugs to %s", len(result), len(drugs), OUTPUT_CSV)
    if best_guess_correct:
        logging.info(
            "Best guess agrees with gold standard for %d / %d drugs (%.1f%%)",
            sum(best_guess_correct), len(best_guess_correct), 100 * sum(best_guess_correct) / len(best_guess_correct),
        )
    logging.info("Tokens (non-cached): %d input, %d output; cost $%.4f", input_tokens, output_tokens, cost)


if __name__ == "__main__":
    main()
