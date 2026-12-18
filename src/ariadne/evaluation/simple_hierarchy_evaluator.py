from typing import Dict, Iterable, Set, Tuple

import pandas as pd


def _prf(tp_pred: int, n_pred: int, tp_gold: int, n_gold: int) -> Tuple[float, float, float]:
    precision = tp_pred / n_pred if n_pred else 0.0
    recall = tp_gold / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_simple_hierarchy(
    predictions: pd.DataFrame,
    gold_standard: pd.DataFrame,
    hierarchy,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluates predicted parents against the gold standard, per source term and macro-averaged.

    Every gold-standard source term is scored; terms without predictions get precision, recall and F1 of 0.

    Exact: predicted and gold parent IDs must be identical. Lenient: a predicted parent counts as correct when it is
    a gold parent or an ancestor/descendant of one; a gold parent counts as found when it is predicted or an
    ancestor/descendant of a prediction.

    Args:
        predictions: Columns ``source_concept_id``, ``parent_concept_id`` (optional ``parent_concept_name``).
        gold_standard: Columns ``source_concept_id``, ``source_term``, ``target_concept_id`` (optional
            ``target_concept_name``). Names are added to the per-term output when available.
        hierarchy: Provides ``ancestor_descendant_pairs(ids)``.

    Returns:
        A per-term DataFrame and a summary dict of macro-averaged metrics.
    """
    gold_by_source = {sid: set(g["target_concept_id"].astype(int)) for sid, g in gold_standard.groupby("source_concept_id")}
    terms = gold_standard.drop_duplicates("source_concept_id").set_index("source_concept_id")["source_term"]
    pred_by_source = {
        sid: set(g["parent_concept_id"].astype(int)) for sid, g in predictions.groupby("source_concept_id")
    }

    names: Dict[int, str] = {}
    if "target_concept_name" in gold_standard.columns:
        names.update(zip(gold_standard["target_concept_id"].astype(int), gold_standard["target_concept_name"]))
    if "parent_concept_name" in predictions.columns:
        names.update(zip(predictions["parent_concept_id"].astype(int), predictions["parent_concept_name"]))

    relationships: Dict[Tuple[int, int], str] = {}
    if "relationship" in predictions.columns:
        relationships = {
            (sid, int(pid)): str(rel)
            for sid, pid, rel in zip(predictions["source_concept_id"], predictions["parent_concept_id"], predictions["relationship"])
        }

    def join_names(ids: Iterable[int]) -> str:
        return "; ".join(names.get(i, "") for i in sorted(ids))

    rows = []
    for source_id, gold in gold_by_source.items():
        predicted: Set[int] = pred_by_source.get(source_id, set())
        pairs = hierarchy.ancestor_descendant_pairs(gold | predicted) if predicted else set()
        related = {frozenset(pair) for pair in pairs}

        def is_related(a: int, b: int) -> bool:
            return a == b or frozenset((a, b)) in related

        exact_hits = predicted & gold
        exact = _prf(len(exact_hits), len(predicted), len(exact_hits), len(gold))
        lenient_pred = sum(any(is_related(p, g) for g in gold) for p in predicted)
        lenient_gold = sum(any(is_related(g, p) for p in predicted) for g in gold)
        lenient = _prf(lenient_pred, len(predicted), lenient_gold, len(gold))
        rows.append(
            {
                "source_concept_id": source_id,
                "source_term": terms[source_id],
                "gold_parents": ";".join(map(str, sorted(gold))),
                "gold_parent_names": join_names(gold),
                "predicted_parents": ";".join(map(str, sorted(predicted))),
                "predicted_parent_names": join_names(predicted),
                "predicted_relationships": "; ".join(relationships.get((source_id, i), "") for i in sorted(predicted)),
                "exact_precision": exact[0],
                "exact_recall": exact[1],
                "exact_f1": exact[2],
                "lenient_precision": lenient[0],
                "lenient_recall": lenient[1],
                "lenient_f1": lenient[2],
            }
        )

    per_term = pd.DataFrame(rows)
    metric_columns = [c for c in per_term.columns if c.startswith(("exact_", "lenient_"))]
    summary = {f"macro_{c}": float(per_term[c].mean()) for c in metric_columns} if not per_term.empty else {}
    summary["n_terms"] = len(per_term)
    return per_term, summary


def evaluate_parent_detail(
    predictions: pd.DataFrame, pool: pd.DataFrame, gold_standard: pd.DataFrame
) -> pd.DataFrame:
    """One row per source term and parent that is a gold-standard parent and/or a system-selected parent.

    Args:
        predictions: Columns ``source_concept_id``, ``parent_concept_id`` (optional ``parent_concept_name``).
        pool: Columns ``source_concept_id``, ``matched_concept_id``, ``matched_concept_name``, plus optionally
            ``origin``, ``hyde_query``, ``approved`` and ``relationship``.
        gold_standard: Columns ``source_concept_id``, ``source_term``, ``target_concept_id`` (optional
            ``target_concept_name``).

    Returns:
        Columns ``source_concept_id``, ``source_term``, ``parent_concept_id``, ``parent_concept_name``,
        ``in_gold``, ``selected``, ``in_pool`` and, when available in the pool, ``pool_origin``,
        ``pool_hyde_query``, ``llm_approved`` (the LLM approved it, before keeping only the lowest-level parents) and
        ``llm_relationship`` (``exact_equivalent`` or ``broader_ancestor`` as reported by the LLM).
    """
    terms = gold_standard.drop_duplicates("source_concept_id").set_index("source_concept_id")["source_term"]
    names: Dict[int, str] = {}
    if "target_concept_name" in gold_standard.columns:
        names.update(zip(gold_standard["target_concept_id"].astype(int), gold_standard["target_concept_name"]))
    if "parent_concept_name" in predictions.columns:
        names.update(zip(predictions["parent_concept_id"].astype(int), predictions["parent_concept_name"]))
    names.update(zip(pool["matched_concept_id"].astype(int), pool["matched_concept_name"]))

    gold_pairs = {(int(s), int(p)) for s, p in zip(gold_standard["source_concept_id"], gold_standard["target_concept_id"])}
    selected_pairs = {(int(s), int(p)) for s, p in zip(predictions["source_concept_id"], predictions["parent_concept_id"])}
    pool_rows = {
        (int(row["source_concept_id"]), int(row["matched_concept_id"])): row for row in pool.to_dict("records")
    }

    rows = []
    for source_id, parent_id in sorted(gold_pairs | selected_pairs):
        pool_row = pool_rows.get((source_id, parent_id))
        row = {
            "source_concept_id": source_id,
            "source_term": terms.get(source_id, ""),
            "parent_concept_id": parent_id,
            "parent_concept_name": names.get(parent_id, ""),
            "in_gold": (source_id, parent_id) in gold_pairs,
            "selected": (source_id, parent_id) in selected_pairs,
            "in_pool": pool_row is not None,
            "pool_origin": pool_row.get("origin", "") if pool_row else "",
            "pool_hyde_query": pool_row.get("hyde_query", "") if pool_row else "",
            "llm_approved": bool(pool_row.get("approved", False)) if pool_row else False,
            "llm_relationship": pool_row.get("relationship", "") if pool_row else "",
            "dm_probability": pool_row.get("dm_probability") if pool_row else None,
            "dm_filtered": bool(pool_row.get("dm_filtered", False)) if pool_row else False,
        }
        rows.append(row)
    detail = pd.DataFrame(rows)
    optional = {
        "pool_origin": "origin",
        "pool_hyde_query": "hyde_query",
        "llm_approved": "approved",
        "llm_relationship": "relationship",
        "dm_probability": "dm_probability",
        "dm_filtered": "dm_filtered",
    }
    return detail.drop(columns=[c for c, source in optional.items() if source not in pool.columns])


def evaluate_pool_recall(pool: pd.DataFrame, gold_standard: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Fraction of gold-standard parents that are in the candidate pool (before the LLM review), per source term.

    Args:
        pool: Columns ``source_concept_id``, ``matched_concept_id``.
        gold_standard: Columns ``source_concept_id``, ``target_concept_id``.

    Returns:
        A per-term DataFrame (``pool_size``, ``gold_in_pool``, ``pool_recall``) and the macro-averaged recall.
    """
    pooled = {sid: set(g["matched_concept_id"].astype(int)) for sid, g in pool.groupby("source_concept_id")}
    has_filter = "dm_filtered" in pool.columns
    reviewed = (
        {
            sid: set(g.loc[~g["dm_filtered"].astype(bool), "matched_concept_id"].astype(int))
            for sid, g in pool.groupby("source_concept_id")
        }
        if has_filter
        else pooled
    )
    rows = []
    for source_id, group in gold_standard.groupby("source_concept_id"):
        gold = set(group["target_concept_id"].astype(int))
        in_pool = pooled.get(source_id, set())
        row = {
            "source_concept_id": source_id,
            "pool_size": len(in_pool),
            "gold_in_pool": len(gold & in_pool),
            "pool_recall": len(gold & in_pool) / len(gold) if gold else 0.0,
        }
        if has_filter:
            sent = reviewed.get(source_id, set())
            row["sent_to_llm"] = len(sent)
            row["gold_sent_to_llm"] = len(gold & sent)
            row["gold_filtered_out"] = len((gold & in_pool) - sent)
            row["recall_after_filter"] = len(gold & sent) / len(gold) if gold else 0.0
        rows.append(row)
    columns = ["source_concept_id", "pool_size", "gold_in_pool", "pool_recall"]
    if has_filter:
        columns += ["sent_to_llm", "gold_sent_to_llm", "gold_filtered_out", "recall_after_filter"]
    per_term = pd.DataFrame(rows, columns=columns)
    summary = {
        "macro_pool_recall": float(per_term["pool_recall"].mean()) if not per_term.empty else 0.0,
        "mean_pool_size": float(per_term["pool_size"].mean()) if not per_term.empty else 0.0,
    }
    if has_filter and not per_term.empty:
        summary["macro_recall_after_filter"] = float(per_term["recall_after_filter"].mean())
        summary["mean_sent_to_llm"] = float(per_term["sent_to_llm"].mean())
        summary["gold_filtered_out"] = int(per_term["gold_filtered_out"].sum())
    return per_term, summary
