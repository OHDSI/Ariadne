"""
Experiment 1: condition exact matching with and without a decision model.

Uses the notebook stages (cleanup, verbatim matching, Hecate search, concept context) produced by
docs/notebooks/01_evaluate_exact_mapping.ipynb in data/notebook_results/, and restricts to the terms that verbatim
matching did not resolve, i.e. those that reach the decision model. Three arms are compared on that population:

- ``llm_only``: all candidates go to the LlmMapper.
- ``dm_only``: the decision model's best option (a candidate or no_match), no thresholds.
- ``hybrid``: the configured default thresholds; confident terms are final, the rest (with pruned candidates)
  go to the LlmMapper.

Decision model and LLM calls are made without cache (fresh per-arm cache folders) so that cost and latency can be
measured per term. The hybrid arm reuses the decision model scores of the dm_only arm; its time and cost are the
decision model's plus the LLM's for the escalated terms.

Usage (from the repo root):
    venv\\Scripts\\python.exe sandbox\\decision_model_paper\\exp1_condition_mapping.py [--limit N] [--results-dir DIR]
"""

import argparse
import dataclasses
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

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
    load_previous_results,
    restore_timing,
    environment_snapshot,
    expected_calibration_error,
    settings_snapshot,
    summarize,
    write_json,
)

from ariadne.evaluation.concept_selection_evaluator import (
    BROAD_MATCH,
    EXACT_MATCH,
    PREDICATE,
    PREDICATE_B,
    TARGET_CONCEPT_ID,
    TARGET_CONCEPT_ID_B,
    evaluate,
)
from ariadne.llm_mapping.decision_model_mapper import DecisionModelMapper
from ariadne.llm_mapping.llm_mapper import LlmMapper
from ariadne.utils.config import Config

ID = "source_concept_code"
SOURCE_CONTEXT_COLUMNS = ["source_parents", "source_children"]
GOLD_STANDARD = ROOT / "data" / "gold_standards" / "exact_matching_gs.csv"
NOTEBOOK_RESULTS = ROOT / "data" / "notebook_results"


class TimedDecisionModelMapper(DecisionModelMapper):
    """Records latency, cost and whether the answer came from cache for each term."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records: Dict[str, Dict[str, Any]] = {}

    def score_term(self, source_term, source_id, *args, **kwargs):
        cached = os.path.exists(os.path.join(self.responses_folder, f"response_{source_id}.json"))
        cost_before = self.get_total_cost()
        with Stopwatch() as stopwatch:
            result = super().score_term(source_term, source_id, *args, **kwargs)
        # Later passes over the same term are served from cache and must not overwrite the real measurement.
        if source_id not in self.records or not cached:
            self.records[source_id] = {
                "latency_s": np.nan if cached else stopwatch.elapsed,
                "cost_usd": np.nan if cached else self.get_total_cost() - cost_before,
            }
        return result


def load_population(notebook_results: Path, limit: Optional[int]):
    """Returns (population, candidates): one row per unmatched term, and its candidates with context."""
    verbatim = pd.read_csv(notebook_results / "exact_matching_verbatim_maps.csv", dtype={ID: str})
    candidates = pd.read_csv(notebook_results / "exact_matching_vector_search_context.csv", dtype={ID: str})
    # Mapping and evaluation key on the source code, and a few codes occur on several rows; keep the first, as `evaluate` does.
    population = verbatim[verbatim["mapped_concept_id"] == -1].drop_duplicates(ID).copy()
    if limit:
        population = population.head(limit)
    candidates = candidates[candidates[ID].isin(population[ID])].drop_duplicates([ID, "matched_concept_id"]).copy()
    missing = [c for c in SOURCE_CONTEXT_COLUMNS if c not in candidates.columns]
    if missing:
        raise SystemExit(f"Candidate file lacks {missing}; rerun the notebook through the context step.")
    return population, candidates


def gold_truth(row: pd.Series) -> tuple[set, bool]:
    """Correct concept IDs and whether no match is correct, following the rules of `evaluate`."""
    targets = {
        int(row[col])
        for col, pred in ((TARGET_CONCEPT_ID, PREDICATE), (TARGET_CONCEPT_ID_B, PREDICATE_B))
        if row[pred] == EXACT_MATCH and pd.notna(row[col])
    }
    return targets, bool(row[PREDICATE] == BROAD_MATCH or row[PREDICATE_B] == BROAD_MATCH)


def candidate_upper_bound(population: pd.DataFrame, candidates: pd.DataFrame) -> float:
    """Fraction of terms where a correct answer is reachable: an exact gold target is a candidate, or no match is right."""
    by_term = candidates.groupby(ID)["matched_concept_id"].apply(lambda ids: set(ids.astype(int)))
    reachable = 0
    for _, row in population.iterrows():
        targets, no_match_correct = gold_truth(row)
        reachable += bool(no_match_correct or (targets & by_term.get(row[ID], set())))
    return reachable / len(population)


def option_calibration_items(scores: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """One row per term and option (each candidate, plus no_match): its probability and whether it is correct."""
    truth = {row[ID]: gold_truth(row) for _, row in population.iterrows()}
    rows = []
    for source_id, concept_id, probability in zip(scores["source_id"], scores["concept_id"], scores["probability"]):
        if source_id not in truth:
            continue
        targets, no_match_correct = truth[source_id]
        is_no_match = int(concept_id) == -1
        rows.append(
            {
                "item_id": source_id,
                "concept_id": int(concept_id),
                "is_no_match": is_no_match,
                "probability": float(probability),
                "correct": no_match_correct if is_no_match else int(concept_id) in targets,
            }
        )
    return pd.DataFrame(rows)


def evaluate_arm(predictions: Dict[str, Dict[str, Any]], population: pd.DataFrame) -> pd.Series:
    """Runs the library evaluator on one arm; terms without a prediction count as no match (-1)."""
    rows = []
    for _, row in population.iterrows():
        prediction = predictions.get(row[ID], {"mapped_concept_id": -1, "mapped_concept_name": "no_match"})
        rows.append(
            {
                ID: row[ID],
                "cleaned_term": row["cleaned_term"],
                "mapped_concept_id": prediction["mapped_concept_id"],
                "mapped_concept_name": prediction["mapped_concept_name"],
            }
        )
    evaluation = evaluate(pd.DataFrame(rows), gold_standard_file=GOLD_STANDARD, source_ids=list(population[ID]))
    if len(evaluation) != len(population):
        raise SystemExit(f"Evaluated {len(evaluation)} of {len(population)} terms; check source IDs.")
    return evaluation.set_index(ID)["is_correct"]


def run_llm(mapper: LlmMapper, candidates: pd.DataFrame, description: str) -> Dict[str, Dict[str, Any]]:
    """Maps each term separately so latency and cost can be attributed to it."""
    results: Dict[str, Dict[str, Any]] = {}
    groups = list(candidates.groupby(ID, sort=False))
    for n, (source_id, group) in enumerate(groups, start=1):
        cached = os.path.exists(os.path.join(mapper.responses_folder, f"response_{source_id}_s1.txt"))
        cost_before = mapper.get_total_cost()
        with Stopwatch() as stopwatch:
            mapped = mapper.map_terms(group, source_id_column=ID, source_context_columns=SOURCE_CONTEXT_COLUMNS)
        failed = mapped.empty
        results[source_id] = {
            "mapped_concept_id": -1 if failed else int(mapped.iloc[0]["mapped_concept_id"]),
            "mapped_concept_name": "no_match" if failed else mapped.iloc[0]["mapped_concept_name"],
            "failed": failed,
            "latency_s": np.nan if cached else stopwatch.elapsed,
            "cost_usd": np.nan if cached else mapper.get_total_cost() - cost_before,
        }
        if n % 25 == 0:
            logging.info("%s: %d / %d terms", description, n, len(groups))
    return results


def arm_items(
    arm: str,
    population: pd.DataFrame,
    correct: pd.Series,
    methods: Dict[str, str],
    latency: Dict[str, float],
    cost: Dict[str, float],
    n_candidates: Dict[str, int] | None = None,
) -> pd.DataFrame:
    ids = list(population[ID])
    n_candidates = n_candidates or {}
    return pd.DataFrame(
        {
            "item_id": ids,
            "arm": arm,
            "correct": [bool(correct[i]) for i in ids],
            "map_method": [methods[i] for i in ids],
            "latency_s": [latency[i] for i in ids],
            "cost_usd": [cost[i] for i in ids],
            "n_llm_candidates": [n_candidates.get(i, np.nan) for i in ids],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N unmatched terms (smoke test).")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "exp1_condition_mapping")
    parser.add_argument("--notebook-results", type=Path, default=NOTEBOOK_RESULTS)
    parser.add_argument("--reuse-cache", action="store_true", help="Allow populated caches (timing/cost then partial).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    results_dir: Path = args.results_dir.resolve()
    previous_items, previous_wall_clock = load_previous_results(results_dir) if args.reuse_cache else (None, None)
    cache_dir = results_dir / "cache"
    for folder in ("decision_model", "llm_only", "hybrid"):
        ensure_empty_cache(cache_dir / folder, args.reuse_cache)

    config = Config()
    dm_settings = dataclasses.replace(config.decision_model_mapping, responses_folder=str(cache_dir / "decision_model"))
    llm_only_settings = dataclasses.replace(config.llm_mapping, llm_mapper_responses_folder=str(cache_dir / "llm_only"))
    hybrid_settings = dataclasses.replace(config.llm_mapping, llm_mapper_responses_folder=str(cache_dir / "hybrid"))

    population, candidates = load_population(args.notebook_results, args.limit)
    ids = list(population[ID])
    with_candidates = set(candidates[ID])
    logging.info("%d unmatched terms, %d with candidates", len(ids), len(with_candidates))

    # Decision model scores for every term (timed); shared by the dm_only and hybrid arms.
    dm = TimedDecisionModelMapper(dm_settings, config.llm_mapping.context)
    with Stopwatch() as dm_watch:
        scores = dm.score_terms(candidates, source_id_column=ID, source_context_columns=SOURCE_CONTEXT_COLUMNS)
    scores.to_csv(results_dir / "decision_model_scores.csv", index=False)
    dm_failures = sorted(with_candidates - set(scores["source_id"]))
    logging.info("Decision model: %.1fs, %d failures", dm_watch.elapsed, len(dm_failures))

    # dm_only: best option per term.
    names = candidates.drop_duplicates("matched_concept_id").set_index("matched_concept_id")["matched_concept_name"]
    dm_predictions: Dict[str, Dict[str, Any]] = {}
    top: Dict[str, Dict[str, Any]] = {}
    for source_id, group in scores.groupby("source_id", sort=False):
        best = group.loc[group["probability"].idxmax()]
        best_id = int(best["concept_id"])
        dm_predictions[source_id] = {
            "mapped_concept_id": best_id,
            "mapped_concept_name": "no_match" if best_id == -1 else names[best_id],
        }
        top[source_id] = {"top_prob": float(best["probability"]), "top_is_no_match": best_id == -1}
    dm_correct = evaluate_arm(dm_predictions, population)

    # hybrid: configured thresholds applied to the (now cached) scores; escalated terms go to the LLM.
    dm_mapped, remaining = dm.map_terms(candidates, source_id_column=ID, source_context_columns=SOURCE_CONTEXT_COLUMNS)
    dm_resolved = {str(r[ID]): r for _, r in dm_mapped.iterrows()}
    with Stopwatch() as hybrid_watch:
        escalated = run_llm(LlmMapper(hybrid_settings), remaining, "Hybrid LLM")
    logging.info("Hybrid: %d resolved by DM, %d escalated (%.1fs)", len(dm_resolved), len(escalated), hybrid_watch.elapsed)
    hybrid_predictions = {
        sid: {"mapped_concept_id": int(r["mapped_concept_id"]), "mapped_concept_name": r["mapped_concept_name"]}
        for sid, r in dm_resolved.items()
    }
    hybrid_predictions.update(escalated)
    hybrid_correct = evaluate_arm(hybrid_predictions, population)

    # llm_only: all candidates.
    llm_only = LlmMapper(llm_only_settings)
    with Stopwatch() as llm_watch:
        llm_results = run_llm(llm_only, candidates, "LLM only")
    logging.info("LLM only: %.1fs", llm_watch.elapsed)
    llm_correct = evaluate_arm(llm_results, population)

    def dm_value(source_id: str, key: str) -> float:
        record = dm.records.get(source_id)
        return record[key] if record else np.nan

    no_candidates = {i for i in ids if i not in with_candidates}

    def per_term(values: Dict[str, float], default: float = np.nan) -> Dict[str, float]:
        return {i: 0.0 if i in no_candidates else values.get(i, default) for i in ids}

    def method(escalated_label: str, resolved_label: str, escalated_ids=()) -> Dict[str, str]:
        return {
            i: "no_candidates" if i in no_candidates else (escalated_label if i in escalated_ids else resolved_label)
            for i in ids
        }

    # Candidates shown to the LLM per term (no_match is not an option for the LLM).
    llm_n_candidates = candidates.groupby(ID).size().to_dict()
    hybrid_n_candidates = remaining.groupby(ID).size().to_dict()

    items = concat_items(
        [
            arm_items(
                ARM_LLM, population, llm_correct, method("llm", "llm"),
                per_term({i: r["latency_s"] for i, r in llm_results.items()}),
                per_term({i: r["cost_usd"] for i, r in llm_results.items()}),
                llm_n_candidates,
            ),
            arm_items(
                ARM_DM, population, dm_correct, method("decision_model", "decision_model"),
                per_term({i: dm_value(i, "latency_s") for i in with_candidates}),
                per_term({i: dm_value(i, "cost_usd") for i in with_candidates}),
            ),
            arm_items(
                ARM_HYBRID, population, hybrid_correct, method("llm", "decision_model", escalated),
                per_term({i: dm_value(i, "latency_s") + escalated.get(i, {}).get("latency_s", 0.0) for i in with_candidates}),
                per_term({i: dm_value(i, "cost_usd") + escalated.get(i, {}).get("cost_usd", 0.0) for i in with_candidates}),
                hybrid_n_candidates,
            ),
        ]
    )
    items = restore_timing(items, previous_items)
    items.to_csv(results_dir / "per_item.csv", index=False)

    # Calibration over (term, option) pairs: every candidate plus no_match, with the option's probability against
    # whether choosing it would be correct. The top-choice version is kept for reference.
    calibration_items = option_calibration_items(scores, population)
    calibration_items.to_csv(results_dir / "calibration_items.csv", index=False)
    bins = calibration_table(calibration_items["probability"], calibration_items["correct"])
    bins.to_csv(results_dir / "calibration_bins.csv", index=False)
    top_items = pd.DataFrame([{"item_id": i, **top[i], "correct": bool(dm_correct[i])} for i in ids if i in top])
    top_items.to_csv(results_dir / "calibration_top_choice_items.csv", index=False)
    top_bins = calibration_table(top_items["top_prob"], top_items["correct"])

    summary = summarize(items)
    summary["experiment"] = "exp1_condition_mapping"
    summary["population"] = {
        "n_unmatched_terms": len(ids),
        "n_with_candidates": len(with_candidates),
        "candidate_upper_bound_accuracy": candidate_upper_bound(population, candidates),
        "n_decision_model_failures": len(dm_failures),
        "decision_model_failure_ids": dm_failures,
        "n_llm_failures": sum(r["failed"] for r in list(escalated.values()) + list(llm_results.values())),
    }
    summary["thresholds"] = {
        "match_threshold": config.decision_model_mapping.match_threshold,
        "prune_threshold": config.decision_model_mapping.prune_threshold,
    }
    summary["calibration"] = {
        "unit": "term-option pairs",
        "ece": expected_calibration_error(bins),
        "n": int(len(calibration_items)),
        "ece_top_choice": expected_calibration_error(top_bins),
        "n_top_choice": int(len(top_items)),
    }
    summary["wall_clock_s"] = previous_wall_clock or {
        "decision_model_all_terms": dm_watch.elapsed,
        "hybrid_llm_escalated": hybrid_watch.elapsed,
        "llm_only_all_terms": llm_watch.elapsed,
    }
    summary["decision_model_tokens"] = dm.get_total_tokens()
    write_json(results_dir / "summary.json", summary)
    write_json(
        results_dir / "config_snapshot.json",
        {**settings_snapshot(config.llm_mapping, config.decision_model_mapping), **environment_snapshot()},
    )
    logging.info("Wrote results to %s", results_dir)
    for arm, entry in summary["arms"].items():
        logging.info(
            "%s: accuracy %.3f [%.3f, %.3f], cost $%.4f, mean latency %.2fs",
            arm, entry["accuracy"], entry["accuracy_ci_low"], entry["accuracy_ci_high"],
            entry["total_cost_usd"], entry["mean_latency_s"],
        )


if __name__ == "__main__":
    main()
