"""
Experiment 2: drug dose form mapping with and without a decision model.

Same drugs and gold standard as sandbox/run_dose_form_mapping.py. Three arms are compared:

- ``llm_only``: the LLM chooses among the full dose form catalog (a bucket choice expands to its members).
- ``dm_only``: the decision model's best dose form or bucket (summed probability), no threshold.
- ``hybrid``: the configured threshold; confident drugs are final, the rest go to the LLM with the dose forms above
  ``llm_candidate_threshold``.

Calls are made without cache (fresh per-arm cache folders) so cost and latency can be measured per drug. The hybrid
arm reuses the decision model scores of the dm_only arm; its time and cost are the decision model's plus the LLM's
for the escalated drugs. The LLM-only arm calls the mapper's private ``_choose_with_llm`` so that it uses the same
prompt and parsing as the hybrid arm, with all dose forms as candidates.

Usage (from the repo root):
    venv\\Scripts\\python.exe sandbox\\decision_model_paper\\exp2_dose_form.py [--limit N] [--results-dir DIR]
"""

import argparse
import dataclasses
import glob
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from common import (
    ARM_DM,
    ARM_HYBRID,
    ARM_LLM,
    RESULTS_DIR,
    ROOT,
    Stopwatch,
    calibration_table,
    concat_items,
    ensure_empty_cache,
    environment_snapshot,
    expected_calibration_error,
    load_previous_results,
    restore_timing,
    settings_snapshot,
    summarize,
    write_json,
)

from ariadne.evaluation.dose_form_evaluator import _load_gold, evaluate_dose_forms
from ariadne.llm_mapping.dose_form_mapper import (
    METHOD_BUCKET,
    METHOD_DECISION_MODEL,
    METHOD_LLM,
    DoseFormMapper,
    DoseFormMappingError,
    _safe_file_part,
)
from ariadne.utils.config_drug_mapping import ConfigDrugMapping

INPUT_CSV = ROOT / "data" / "sample_data" / "drug_codes_2_sample.csv"
DICTIONARY_MD = ROOT / "data" / "sample_data" / "drug_codes_2_dictionary.md"
GOLD_STANDARD_CSV = ROOT / "data" / "gold_standards" / "drug_dose_forms.csv"
KEY = "APPID"


def rows_for(key: str, concept_ids: List[int], method: str, mapper: DoseFormMapper) -> List[Dict[str, Any]]:
    return [
        {
            KEY: key,
            "dose_form_concept_id": c,
            "dose_form_concept_name": mapper.catalog.names[c],
            "map_method": method,
            "probability": np.nan,
        }
        for c in concept_ids
    ]


def evaluate_arm(rows: List[Dict[str, Any]], keys: List[str], mapper: DoseFormMapper) -> pd.DataFrame:
    """Library evaluator per drug; drugs without any output (failures) count as incorrect."""
    mapped = pd.DataFrame(
        rows, columns=[KEY, "dose_form_concept_id", "dose_form_concept_name", "map_method", "probability"]
    )
    mapped["dose_form_concept_id"] = mapped["dose_form_concept_id"].astype("Int64")
    _, per_drug = evaluate_dose_forms(mapped, KEY, GOLD_STANDARD_CSV, catalog=mapper.catalog)
    per_drug = per_drug.set_index(KEY).reindex(keys)
    gold = _load_gold(GOLD_STANDARD_CSV)
    per_drug["n_gold"] = [len(gold[k]) for k in keys]
    per_drug["correct"] = per_drug["correct"].fillna(False).astype(bool)
    for column in ("n_predicted", "n_hits"):
        per_drug[column] = per_drug[column].fillna(0)
    return per_drug


def arm_items(
    arm: str, keys: List[str], per_drug: pd.DataFrame, methods, latency, cost, n_candidates: Dict[str, float] | None = None
) -> pd.DataFrame:
    n_candidates = n_candidates or {}
    return pd.DataFrame(
        {
            "item_id": keys,
            "arm": arm,
            "correct": per_drug["correct"].to_numpy(),
            "map_method": [methods[k] for k in keys],
            "latency_s": [latency[k] for k in keys],
            "cost_usd": [cost[k] for k in keys],
            "n_llm_candidates": [n_candidates.get(k, np.nan) for k in keys],
            "n_predicted": per_drug["n_predicted"].to_numpy(),
            "n_hits": per_drug["n_hits"].to_numpy(),
            "n_gold": per_drug["n_gold"].to_numpy(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N drugs (smoke test).")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "exp2_dose_form")
    parser.add_argument("--reuse-cache", action="store_true", help="Allow populated caches (timing/cost then partial).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    results_dir: Path = args.results_dir.resolve()
    previous_items, previous_wall_clock = load_previous_results(results_dir) if args.reuse_cache else (None, None)
    cache_dir = results_dir / "cache"
    for folder in ("decision_model_hybrid", "llm_only"):
        ensure_empty_cache(cache_dir / folder, args.reuse_cache)

    config = ConfigDrugMapping()
    settings = config.dose_form_mapping
    dm_hybrid = DoseFormMapper(dataclasses.replace(settings, responses_folder=str(cache_dir / "decision_model_hybrid")))
    llm_only = DoseFormMapper(dataclasses.replace(settings, responses_folder=str(cache_dir / "llm_only")))
    catalog = dm_hybrid.catalog

    gold = pd.read_csv(GOLD_STANDARD_CSV, dtype={"drug_code": str})
    drugs = pd.read_csv(INPUT_CSV, dtype=str)
    drugs = drugs[drugs[KEY].isin(gold["drug_code"])]
    if args.limit:
        drugs = drugs.head(args.limit)
    dictionary = DICTIONARY_MD.read_text(encoding="utf-8")
    keys = [str(k) for k in drugs[KEY]]
    states = {str(row[KEY]): DoseFormMapper.build_state(row) for _, row in drugs.iterrows()}
    logging.info("%d drugs, %d dose forms in the catalog", len(keys), len(catalog.concept_ids))

    # Decision model scores for every drug (timed); shared by the dm_only and hybrid arms.
    probabilities: Dict[str, Dict[int, float]] = {}
    dm_latency: Dict[str, float] = {}
    dm_cost: Dict[str, float] = {}
    failures: Dict[str, str] = {}
    score_rows = []
    with Stopwatch() as dm_watch:
        for n, key in enumerate(keys, start=1):
            cached = os.path.exists(os.path.join(dm_hybrid.responses_folder, f"response_{_safe_file_part(key)}.json"))
            cost_before = dm_hybrid.get_total_cost()
            try:
                with Stopwatch() as stopwatch:
                    probabilities[key], confidence = dm_hybrid.score_drug(key, states[key], dictionary)
            except DoseFormMappingError as e:
                failures[key] = str(e)
                logging.warning("Decision model failed for %s: %s", key, e)
                dm_latency[key] = dm_cost[key] = np.nan
                continue
            dm_latency[key] = np.nan if cached else stopwatch.elapsed
            dm_cost[key] = np.nan if cached else dm_hybrid.get_total_cost() - cost_before
            score_rows.extend(
                {"key": key, "concept_id": c, "probability": p, "confidence": confidence}
                for c, p in probabilities[key].items()
            )
            if n % 25 == 0:
                logging.info("Decision model: %d / %d drugs", n, len(keys))
    pd.DataFrame(score_rows).to_csv(results_dir / "decision_model_scores.csv", index=False)
    logging.info("Decision model: %.1fs, %d failures", dm_watch.elapsed, len(failures))

    # dm_only: best dose form or bucket per drug.
    dm_rows: List[Dict[str, Any]] = []
    top: Dict[str, Dict[str, Any]] = {}
    dm_methods: Dict[str, str] = {}
    for key, probs in probabilities.items():
        groups = catalog.group_probabilities(probs)
        best = max(groups, key=groups.get)
        dm_methods[key] = METHOD_BUCKET if catalog.bucket_of[best[0]] is not None else METHOD_DECISION_MODEL
        dm_rows.extend(rows_for(key, list(best), dm_methods[key], dm_hybrid))
        top[key] = {"top_prob": groups[best]}
    dm_per_drug = evaluate_arm(dm_rows, keys, dm_hybrid)

    # hybrid: configured threshold; the decision model answers are cached by now.
    hybrid_rows: List[Dict[str, Any]] = []
    hybrid_latency: Dict[str, float] = {}
    hybrid_cost: Dict[str, float] = {}
    hybrid_methods: Dict[str, str] = {}
    with Stopwatch() as hybrid_watch:
        for n, key in enumerate(keys, start=1):
            hybrid_latency[key] = hybrid_cost[key] = np.nan
            hybrid_methods[key] = "failed"
            if key in failures:
                continue
            cost_before = dm_hybrid.get_total_cost()
            try:
                with Stopwatch() as stopwatch:
                    result = dm_hybrid.map_drug(key, states[key], dictionary)
            except DoseFormMappingError as e:
                failures[key] = str(e)
                logging.warning("Hybrid failed for %s: %s", key, e)
                continue
            hybrid_rows.extend({KEY: key, **r} for r in result)
            hybrid_methods[key] = result[0]["map_method"]
            hybrid_latency[key] = dm_latency[key] + stopwatch.elapsed
            hybrid_cost[key] = dm_cost[key] + dm_hybrid.get_total_cost() - cost_before
            if n % 25 == 0:
                logging.info("Hybrid: %d / %d drugs", n, len(keys))
    hybrid_per_drug = evaluate_arm(hybrid_rows, keys, dm_hybrid)

    # llm_only: every dose form is a candidate.
    llm_rows: List[Dict[str, Any]] = []
    llm_latency: Dict[str, float] = {}
    llm_cost: Dict[str, float] = {}
    llm_methods: Dict[str, str] = {}
    with Stopwatch() as llm_watch:
        for n, key in enumerate(keys, start=1):
            llm_latency[key] = llm_cost[key] = np.nan
            llm_methods[key] = "failed"
            pattern = os.path.join(llm_only.responses_folder, f"llm_response_{_safe_file_part(key)}_*.json")
            cached = bool(glob.glob(pattern))
            cost_before = llm_only.get_total_cost()
            try:
                with Stopwatch() as stopwatch:
                    chosen = llm_only._choose_with_llm(key, states[key], list(catalog.concept_ids), dictionary)
            except DoseFormMappingError as e:
                failures[key] = str(e)
                logging.warning("LLM only failed for %s: %s", key, e)
                continue
            llm_rows.extend(rows_for(key, catalog.expand(chosen), METHOD_LLM, llm_only))
            llm_methods[key] = METHOD_LLM
            llm_latency[key] = np.nan if cached else stopwatch.elapsed
            llm_cost[key] = np.nan if cached else llm_only.get_total_cost() - cost_before
            if n % 25 == 0:
                logging.info("LLM only: %d / %d drugs", n, len(keys))
    llm_per_drug = evaluate_arm(llm_rows, keys, llm_only)
    logging.info("Hybrid LLM phase %.1fs; LLM only %.1fs", hybrid_watch.elapsed, llm_watch.elapsed)

    # Options shown to the LLM: all dose forms (llm_only) or those above llm_candidate_threshold (escalated hybrid).
    llm_n_candidates = {k: len(catalog.concept_ids) for k, m in llm_methods.items() if m == METHOD_LLM}
    hybrid_n_candidates = {
        k: sum(p > settings.llm_candidate_threshold for p in probabilities[k].values())
        for k, m in hybrid_methods.items()
        if m == METHOD_LLM
    }

    items = concat_items(
        [
            arm_items(ARM_LLM, keys, llm_per_drug, llm_methods, llm_latency, llm_cost, llm_n_candidates),
            arm_items(ARM_DM, keys, dm_per_drug, {k: dm_methods.get(k, "failed") for k in keys}, dm_latency, dm_cost),
            arm_items(
                ARM_HYBRID, keys, hybrid_per_drug, hybrid_methods, hybrid_latency, hybrid_cost, hybrid_n_candidates
            ),
        ]
    )
    items = restore_timing(items, previous_items)
    items.to_csv(results_dir / "per_item.csv", index=False)

    # Calibration over (drug, dose form) pairs: each dose form's own probability against whether it is correct
    # (in the gold set or sharing a bucket with a gold dose form, as in the accuracy evaluator). The top-choice
    # version (bucket-summed probability, dm_only verdict) is kept for reference.
    gold_sets = _load_gold(GOLD_STANDARD_CSV)
    pair_rows = []
    option_rows = []
    for key, probs in probabilities.items():
        gold_buckets = {catalog.bucket_of.get(g) for g in gold_sets[key]} - {None}
        for concept_id, probability in probs.items():
            bucket = catalog.bucket_of[concept_id]
            pair_rows.append(
                {
                    "item_id": key,
                    "concept_id": concept_id,
                    "probability": probability,
                    "correct": concept_id in gold_sets[key] or bucket in gold_buckets,
                }
            )
        # Option level: a bucket is one option with the summed probability of its members (as the 0.9 threshold
        # uses); all members share the bucket, so they are correct together.
        for members, probability in catalog.group_probabilities(probs).items():
            bucket = catalog.bucket_of[members[0]]
            option_rows.append(
                {
                    "item_id": key,
                    "concept_ids": ";".join(str(c) for c in members),
                    "probability": probability,
                    "correct": any(c in gold_sets[key] for c in members) or bucket in gold_buckets,
                }
            )
    calibration_items = pd.DataFrame(pair_rows)
    calibration_items.to_csv(results_dir / "calibration_items.csv", index=False)
    option_items = pd.DataFrame(option_rows)
    option_items.to_csv(results_dir / "calibration_option_items.csv", index=False)
    option_bins = calibration_table(option_items["probability"], option_items["correct"])
    bins = calibration_table(calibration_items["probability"], calibration_items["correct"])
    bins.to_csv(results_dir / "calibration_bins.csv", index=False)
    top_items = pd.DataFrame(
        [{"item_id": k, **top[k], "correct": bool(dm_per_drug.loc[k, "correct"])} for k in keys if k in top]
    )
    top_items.to_csv(results_dir / "calibration_top_choice_items.csv", index=False)
    top_bins = calibration_table(top_items["top_prob"], top_items["correct"])

    summary = summarize(items)
    summary["experiment"] = "exp2_dose_form"
    summary["population"] = {"n_drugs": len(keys), "n_failures": len(failures), "failures": failures}
    summary["thresholds"] = {
        "threshold": settings.threshold,
        "llm_candidate_threshold": settings.llm_candidate_threshold,
    }
    summary["calibration"] = {
        "unit": "drug-dose form pairs",
        "ece": expected_calibration_error(bins),
        "n": int(len(calibration_items)),
        "ece_top_choice": expected_calibration_error(top_bins),
        "n_top_choice": int(len(top_items)),
    }
    summary["calibration_option"] = {
        "unit": "drug-option pairs (bucket probabilities summed)",
        "ece": expected_calibration_error(option_bins),
        "n": int(len(option_items)),
    }
    summary["wall_clock_s"] = previous_wall_clock or {
        "decision_model_all_drugs": dm_watch.elapsed,
        "hybrid_llm_escalated": hybrid_watch.elapsed,
        "llm_only_all_drugs": llm_watch.elapsed,
    }
    write_json(results_dir / "summary.json", summary)
    write_json(results_dir / "config_snapshot.json", {**settings_snapshot(settings), **environment_snapshot()})
    logging.info("Wrote results to %s", results_dir)
    for arm, entry in summary["arms"].items():
        logging.info(
            "%s: accuracy %.3f [%.3f, %.3f], precision %.3f, cost $%.4f, mean latency %.2fs",
            arm, entry["accuracy"], entry["accuracy_ci_low"], entry["accuracy_ci_high"],
            entry.get("precision", float("nan")), entry["total_cost_usd"], entry["mean_latency_s"],
        )


if __name__ == "__main__":
    main()
