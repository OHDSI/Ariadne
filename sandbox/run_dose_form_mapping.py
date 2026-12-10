"""
Maps the sample dm+d drugs that have a gold standard to OMOP dose forms and evaluates the result.

Uses the `dose_form_mapping` settings in config_drug_mapping.yaml. The sample data's column dictionary
(drug_codes_2_dictionary.md) is passed to `map_terms` for the decision model and the LLM. Decision model responses
are cached per drug code.
"""

import logging
from pathlib import Path

import pandas as pd

from ariadne.evaluation.dose_form_evaluator import evaluate_dose_forms
from ariadne.llm_mapping.dose_form_mapper import DoseFormMapper
from ariadne.utils.config_drug_mapping import ConfigDrugMapping

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "data" / "sample_data" / "drug_codes_2_sample.csv"
DICTIONARY_MD = ROOT / "data" / "sample_data" / "drug_codes_2_dictionary.md"
GOLD_STANDARD_CSV = ROOT / "data" / "gold_standards" / "drug_dose_forms.csv"
OUTPUT_CSV = ROOT / "sandbox" / "dose_form_mapping_results.csv"
EVALUATION_CSV = ROOT / "sandbox" / "dose_form_mapping_evaluation_per_drug.csv"
KEY_COLUMN = "APPID"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    config = ConfigDrugMapping()
    gold = pd.read_csv(GOLD_STANDARD_CSV, dtype={"drug_code": str})
    drugs = pd.read_csv(INPUT_CSV, dtype=str)
    drugs = drugs[drugs[KEY_COLUMN].isin(gold["drug_code"])]

    dictionary = DICTIONARY_MD.read_text(encoding="utf-8")
    mapper = DoseFormMapper(config.dose_form_mapping)
    mapped = mapper.map_terms(drugs, key_column=KEY_COLUMN, dictionary=dictionary)
    mapped.to_csv(OUTPUT_CSV, index=False)

    metrics, per_drug = evaluate_dose_forms(
        mapped, key_column=KEY_COLUMN, gold_standard_file=GOLD_STANDARD_CSV, catalog=mapper.catalog
    )
    drug_names = gold[["drug_code", "drug_name"]].drop_duplicates().rename(columns={"drug_code": KEY_COLUMN})
    gold_dose_form_names = (
        gold.groupby("drug_code")["dose_form_concept_name"]
        .agg(lambda names: "; ".join(dict.fromkeys(names.dropna())))
        .rename("gold_dose_form_concept_name")
        .reset_index()
        .rename(columns={"drug_code": KEY_COLUMN})
    )
    dose_form_names = (
        mapped.groupby(KEY_COLUMN)["dose_form_concept_name"]
        .agg(lambda names: "; ".join(dict.fromkeys(names.dropna())))
        .rename("dose_form_concept_name")
        .reset_index()
    )
    per_drug = per_drug.merge(drug_names, on=KEY_COLUMN, how="left")
    per_drug = per_drug.merge(gold_dose_form_names, on=KEY_COLUMN, how="left")
    per_drug = per_drug.merge(dose_form_names, on=KEY_COLUMN, how="left")
    per_drug.to_csv(EVALUATION_CSV, index=False)
    logging.info("Wrote %d rows for %d drugs to %s", len(mapped), len(drugs), OUTPUT_CSV)
    logging.info("Wrote per-drug evaluation results to %s", EVALUATION_CSV)
    logging.info("Evaluation: %s", metrics)
    logging.info("Cost of non-cached calls: $%.4f", mapper.get_total_cost())


if __name__ == "__main__":
    main()
