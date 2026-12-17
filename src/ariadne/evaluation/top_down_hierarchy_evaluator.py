import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from ariadne.evaluation.simple_hierarchy_evaluator import evaluate_simple_hierarchy
from ariadne.simple_hierarchy.top_down_hierarchy_mapper import PARENT_COLUMNS, select_parents

logger = logging.getLogger(__name__)


def parents_at_threshold(result: Dict[str, Any], threshold: float) -> List[int]:
    """Replays one term's cached traversal at another threshold, without API calls. Exact for thresholds at or above
    the run's ``descend_threshold``; below it, concepts that were never asked about cannot pass."""
    probabilities = {n["concept_id"]: n["probability"] for n in result["nodes"]}
    return select_parents(probabilities, result["edges"], result["root_concept_id"], threshold)


def _parents_frame(results: List[Dict[str, Any]], threshold: float) -> pd.DataFrame:
    rows = []
    for result in results:
        if "error" in result:
            continue
        names = {n["concept_id"]: n["concept_name"] for n in result["nodes"]}
        rows.extend(
            {
                "source_concept_id": result["source_concept_id"],
                "source_term": result["source_term"],
                "parent_concept_id": parent_id,
                "parent_concept_name": names[parent_id],
                "rationale": "",
            }
            for parent_id in parents_at_threshold(result, threshold)
        )
    return pd.DataFrame(rows, columns=PARENT_COLUMNS)


def _request_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
    ok = [r for r in results if "error" not in r]
    if not ok:
        return {}
    return {
        "mean_concepts_asked": sum(len(r["nodes"]) for r in ok) / len(ok),
        "mean_api_requests": sum(r["n_requests"] for r in ok) / len(ok),
        "mean_cached_requests": sum(r["n_cached"] for r in ok) / len(ok),
        "total_cost": sum(r["cost"] for r in ok),
        "n_failed": len(results) - len(ok),
    }


def evaluate_top_down(
    results: List[Dict[str, Any]],
    gold_standard: pd.DataFrame,
    hierarchy,
    threshold: float,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Scores the top-down results at ``threshold`` with :func:`evaluate_simple_hierarchy`, and adds the number of
    concepts asked about and API/cached requests per term (per term and as means in the summary)."""
    per_term, summary = evaluate_simple_hierarchy(_parents_frame(results, threshold), gold_standard, hierarchy)
    by_source = {r["source_concept_id"]: r for r in results if "error" not in r}
    per_term["concepts_asked"] = per_term["source_concept_id"].map(lambda s: len(by_source[s]["nodes"]) if s in by_source else None)
    per_term["api_requests"] = per_term["source_concept_id"].map(lambda s: by_source[s]["n_requests"] if s in by_source else None)
    per_term["cached_requests"] = per_term["source_concept_id"].map(lambda s: by_source[s]["n_cached"] if s in by_source else None)
    summary.update(_request_metrics(results))
    return per_term, summary


def sweep_descend_threshold(
    results: List[Dict[str, Any]],
    gold_standard: pd.DataFrame,
    hierarchy,
    thresholds: Iterable[float],
    run_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """Macro metrics per threshold, replayed from the cached probabilities (no API calls).

    Thresholds below ``run_threshold`` (the threshold the traversal was run with) are skipped, since the concepts
    below failing nodes were never asked about.
    """
    rows = []
    for threshold in sorted(set(thresholds)):
        if run_threshold is not None and threshold < run_threshold:
            logger.warning("Skipping threshold %s: below the run threshold %s.", threshold, run_threshold)
            continue
        _, summary = evaluate_top_down(results, gold_standard, hierarchy, threshold)
        rows.append({"threshold": threshold, **summary})
    return pd.DataFrame(rows)


def diagnose_pruning(
    results: List[Dict[str, Any]], gold_standard: pd.DataFrame, hierarchy, threshold: float
) -> pd.DataFrame:
    """For each gold parent that is not covered by the traversal, finds where it was lost: the shallowest rejected
    concept (asked about, P <= threshold, reachable from a passing parent) that is the gold parent or one of its
    ancestors. Use it to decide whether pruning-recovery (e.g. depth-dependent thresholds) is needed.

    Returns:
        One row per lost gold parent: ``source_concept_id``, ``gold_parent_id``, ``rejected_concept_id``,
        ``rejected_concept_name``, ``depth``, ``probability``. ``rejected_concept_id`` is empty when the gold parent
        was not reached for another reason (e.g. outside the filter or excluded).
    """
    columns = ["source_concept_id", "gold_parent_id", "rejected_concept_id", "rejected_concept_name", "depth", "probability"]
    gold_by_source = {
        sid: set(g["target_concept_id"].astype(int)) for sid, g in gold_standard.groupby("source_concept_id")
    }
    rows = []
    for result in results:
        if "error" in result:
            continue
        gold = gold_by_source.get(result["source_concept_id"], set())
        passed = {n["concept_id"] for n in result["nodes"] if n["probability"] > threshold}
        scored_parents = passed | {result["root_concept_id"]}
        rejected = {
            n["concept_id"]: n
            for n in result["nodes"]
            if n["probability"] <= threshold and n["parent_concept_id"] in scored_parents
        }
        found = passed & gold
        missing = gold - found
        if not missing:
            continue
        pairs = hierarchy.ancestor_descendant_pairs(set(rejected) | missing)
        for gold_parent in sorted(missing):
            culprits = [
                rejected[c] for c in rejected if c == gold_parent or (c, gold_parent) in pairs
            ]
            culprit = min(culprits, key=lambda n: (n["depth"], -n["probability"]), default=None)
            rows.append(
                {
                    "source_concept_id": result["source_concept_id"],
                    "gold_parent_id": gold_parent,
                    "rejected_concept_id": culprit["concept_id"] if culprit else None,
                    "rejected_concept_name": culprit["concept_name"] if culprit else None,
                    "depth": culprit["depth"] if culprit else None,
                    "probability": culprit["probability"] if culprit else None,
                }
            )
    return pd.DataFrame(rows, columns=columns)
