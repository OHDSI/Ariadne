import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from ariadne.evaluation.simple_hierarchy_evaluator import evaluate_simple_hierarchy
from ariadne.simple_hierarchy.top_down_hierarchy_mapper import PARENT_COLUMNS, select_parents

logger = logging.getLogger(__name__)


def parents_at_threshold(
    result: Dict[str, Any], threshold: float, accept_threshold: Optional[float] = None
) -> List[int]:
    """Replays one term's cached traversal at other thresholds, without API calls. Exact for descend thresholds at or
    above the run's ``descend_threshold`` (below it, concepts that were never asked about cannot pass) and for any
    ``accept_threshold`` (defaults to ``threshold``)."""
    probabilities = {n["concept_id"]: n["probability"] for n in result["nodes"]}
    return select_parents(probabilities, result["edges"], result["root_concept_id"], threshold, accept_threshold)


def _parents_frame(
    results: List[Dict[str, Any]], threshold: float, accept_threshold: Optional[float] = None
) -> pd.DataFrame:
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
            for parent_id in parents_at_threshold(result, threshold, accept_threshold)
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
    accept_threshold: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Scores the top-down results at the descend ``threshold`` and ``accept_threshold`` (defaults to ``threshold``)
    with :func:`evaluate_simple_hierarchy`, and adds the number of concepts asked about and API/cached requests per
    term (per term and as means in the summary)."""
    per_term, summary = evaluate_simple_hierarchy(
        _parents_frame(results, threshold, accept_threshold), gold_standard, hierarchy
    )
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
    accept_thresholds: Optional[Iterable[float]] = None,
) -> pd.DataFrame:
    """Macro metrics per (descend, accept) threshold pair, replayed from the cached probabilities (no API calls).

    Descend thresholds below ``run_threshold`` (the descend threshold the traversal was run with) are skipped, since
    the concepts below failing nodes were never asked about. Accept thresholds can be swept freely; pairs with an
    accept threshold below the descend threshold are skipped (they equal accept = descend). Without
    ``accept_thresholds``, accept equals descend.
    """
    rows = []
    for threshold in sorted(set(thresholds)):
        if run_threshold is not None and threshold < run_threshold:
            logger.warning("Skipping threshold %s: below the run threshold %s.", threshold, run_threshold)
            continue
        accepts = sorted(set(accept_thresholds)) if accept_thresholds is not None else [threshold]
        for accept_threshold in accepts:
            if accept_threshold < threshold:
                continue
            _, summary = evaluate_top_down(results, gold_standard, hierarchy, threshold, accept_threshold)
            rows.append({"descend_threshold": threshold, "accept_threshold": accept_threshold, **summary})
    return pd.DataFrame(rows)


def gold_path_report(results: List[Dict[str, Any]], gold_standard: pd.DataFrame, hierarchy) -> pd.DataFrame:
    """One row per gold-standard parent and each of its ancestors up to the root, with the decision model probability
    for that concept (null when the traversal never asked about it). Read top-down per gold parent to see where the
    traversal stopped on the way to it.

    ``status`` is ``root`` (never asked), ``passed`` / ``rejected`` (relative to the run's descend threshold, as
    stored in the nodes) or ``not_reached`` (not asked: an ancestor on every path was rejected, or the concept is
    outside the filter or excluded). ``selected_as_parent`` marks the run's final parents.

    Args:
        results: Output of :meth:`TopDownHierarchyMapper.map_terms` (failed terms are skipped).
        gold_standard: Columns ``source_concept_id``, ``source_term``, ``target_concept_id``.
        hierarchy: Provides ``ancestors_under_root(ids, root_id)``.
    """
    columns = [
        "source_concept_id",
        "source_term",
        "gold_parent_concept_id",
        "gold_parent_concept_name",
        "concept_id",
        "concept_name",
        "levels_above_gold_parent",
        "depth",
        "probability",
        "status",
        "selected_as_parent",
    ]
    ok = [r for r in results if "error" not in r]
    if not ok:
        return pd.DataFrame(columns=columns)
    gold_by_source = {
        sid: sorted(set(g["target_concept_id"].astype(int))) for sid, g in gold_standard.groupby("source_concept_id")
    }
    root_ids = {r["root_concept_id"] for r in ok}
    lineage: Dict[int, Dict[int, List[Tuple[int, str, int]]]] = {}
    for root_id in root_ids:
        gold_ids = {g for r in ok if r["root_concept_id"] == root_id for g in gold_by_source.get(r["source_concept_id"], [])}
        by_gold: Dict[int, List[Tuple[int, str, int]]] = {}
        for gold_id, ancestor_id, ancestor_name, levels in hierarchy.ancestors_under_root(gold_ids, root_id):
            by_gold.setdefault(gold_id, []).append((ancestor_id, ancestor_name, levels))
        lineage[root_id] = by_gold

    rows = []
    for result in ok:
        root_id = result["root_concept_id"]
        nodes = {n["concept_id"]: n for n in result["nodes"]}
        for gold_id in gold_by_source.get(result["source_concept_id"], []):
            ancestors = lineage[root_id].get(gold_id, [])
            gold_name = next((name for a, name, _ in ancestors if a == gold_id), None)
            if not ancestors:
                # Gold parent outside the root's subtree: report it alone so it is not silently missing
                ancestors = [(gold_id, gold_name, 0)]
            for ancestor_id, ancestor_name, levels in sorted(ancestors, key=lambda a: (-a[2], a[1] or "", a[0])):
                node = nodes.get(ancestor_id)
                if ancestor_id == root_id:
                    status = "root"
                elif node is None:
                    status = "not_reached"
                else:
                    status = "passed" if node["passed"] else "rejected"
                rows.append(
                    {
                        "source_concept_id": result["source_concept_id"],
                        "source_term": result["source_term"],
                        "gold_parent_concept_id": gold_id,
                        "gold_parent_concept_name": gold_name,
                        "concept_id": ancestor_id,
                        "concept_name": ancestor_name,
                        "levels_above_gold_parent": levels,
                        "depth": node["depth"] if node else None,
                        "probability": node["probability"] if node else None,
                        "status": status,
                        "selected_as_parent": ancestor_id in result["parent_concept_ids"],
                    }
                )
    return pd.DataFrame(rows, columns=columns)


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
