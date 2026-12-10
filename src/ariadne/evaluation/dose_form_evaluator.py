from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Set, Tuple

import pandas as pd

from ariadne.llm_mapping.dose_form_mapper import DoseFormCatalog
from ariadne.utils.utils import resolve_path

GOLD_KEY = "drug_code"
GOLD_CONCEPT_ID = "dose_form_concept_id"


def _load_gold(gold_standard_file: str | Path) -> Dict[str, Set[int]]:
    """Acceptable dose form concept IDs per drug; a drug can have several."""
    gold = pd.read_csv(resolve_path(gold_standard_file), dtype={GOLD_KEY: str})
    return {
        key: {int(concept_id) for concept_id in ids} for key, ids in gold.groupby(GOLD_KEY)[GOLD_CONCEPT_ID]
    }


def evaluate_dose_forms(
    mapped: pd.DataFrame,
    key_column: str,
    gold_standard_file: str | Path = "data/gold_standards/drug_dose_forms.csv",
    catalog: Optional[DoseFormCatalog] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Evaluates :meth:`DoseFormMapper.map_terms` output against the dose form gold standard.

    A drug counts as correct when any of its output dose forms is in its gold standard set or shares a bucket with
    a gold standard dose form. Precision and recall are reported alongside to show the cost of bucket expansion.

    Args:
        mapped: Output of :meth:`DoseFormMapper.map_terms`.
        key_column: Column in ``mapped`` holding the drug code, matching ``drug_code`` in the gold standard.
        gold_standard_file: Gold standard CSV with ``drug_code`` and ``dose_form_concept_id``.
        catalog: Dose form catalog used by the mapper, for bucket-aware correctness.

    Returns:
        (metrics, per-drug results). Only drugs with a gold standard entry are evaluated. Metrics contain:

        - ``n_drugs``, ``accuracy`` (any output in gold), ``precision`` (output rows in gold) and ``recall``
          (gold dose forms found).
        - ``fraction_llm``: fraction of drugs that needed the LLM.
        - ``by_map_method``: per ``map_method`` the number of drugs and their accuracy.
    """
    gold_sets = _load_gold(gold_standard_file)
    drug_rows = []
    for key, group in mapped.groupby(mapped[key_column].astype(str), sort=False):
        if key not in gold_sets:
            continue
        gold = gold_sets[key]
        predicted = {int(c) for c in group["dose_form_concept_id"].dropna()}
        exact_hits = predicted & gold
        correct = bool(exact_hits)
        if catalog is not None:
            correct = any(
                any(
                    predicted_id == gold_id
                    or (
                        catalog.bucket_of.get(predicted_id) is not None
                        and catalog.bucket_of.get(predicted_id) == catalog.bucket_of.get(gold_id)
                    )
                    for gold_id in gold
                )
                for predicted_id in predicted
            )
        drug_rows.append(
            {
                key_column: key,
                "map_method": group["map_method"].iloc[0],
                "n_predicted": len(predicted),
                "n_gold": len(gold),
                "n_hits": len(exact_hits),
                "correct": correct,
            }
        )
    per_drug = pd.DataFrame(
        drug_rows, columns=[key_column, "map_method", "n_predicted", "n_gold", "n_hits", "correct"]
    )
    if per_drug.empty:
        return {"n_drugs": 0}, per_drug

    metrics: Dict[str, Any] = {
        "n_drugs": len(per_drug),
        "accuracy": per_drug["correct"].mean(),
        "precision": per_drug["n_hits"].sum() / per_drug["n_predicted"].sum(),
        "recall": per_drug["n_hits"].sum() / per_drug["n_gold"].sum(),
        "fraction_llm": (per_drug["map_method"] == "llm").mean(),
        "by_map_method": {
            method: {"n_drugs": len(group), "accuracy": group["correct"].mean()}
            for method, group in per_drug.groupby("map_method")
        },
    }
    return metrics, per_drug


def sweep_dose_form_threshold(
    scores: pd.DataFrame,
    catalog: DoseFormCatalog,
    gold_standard_file: str | Path = "data/gold_standards/drug_dose_forms.csv",
    thresholds: Sequence[float] = (0.6, 0.7, 0.8, 0.9, 0.95, 0.99),
    llm_candidate_threshold: Optional[float] = 0.05,
) -> pd.DataFrame:
    """
    Evaluates the confidence threshold against the gold standard using already-computed probabilities
    (no API calls).

    Args:
        scores: Output of :meth:`DoseFormMapper.score_drugs` (``key``, ``concept_id``, ``probability``).
        catalog: The dose forms and buckets used for scoring.
        gold_standard_file: Dose form gold standard CSV.
        thresholds: Values for ``threshold`` to evaluate (each at least 0.5).
        llm_candidate_threshold: Dose forms above this are LLM candidates when nothing is selected; used to report
            how often the gold standard is not among them (None to skip).

    Returns:
        One row per threshold with:

        - ``n_drugs``: drugs with scores and a gold standard entry.
        - ``fraction_resolved``: fraction selected without the LLM.
        - ``resolved_accuracy``: fraction of those where any selected dose form is in the gold standard.
        - ``mean_dose_forms_resolved``: average rows per resolved drug (bucket expansion).
        - ``gold_missing_from_llm_candidates``: among unresolved drugs, the fraction where no gold dose form is
          an LLM candidate (so the LLM cannot be right).
    """
    gold_sets = _load_gold(gold_standard_file)
    drugs = []
    for key, group in scores.groupby(scores["key"].astype(str), sort=False):
        if key in gold_sets:
            drugs.append((gold_sets[key], dict(zip(group["concept_id"].astype(int), group["probability"]))))

    rows = []
    for threshold in thresholds:
        resolved_correct = resolved_total = resolved_forms = unresolved = unresolved_gold_missing = 0
        for gold, probabilities in drugs:
            selection = catalog.confident_selection(probabilities, threshold)
            if selection is not None:
                resolved_total += 1
                resolved_forms += len(selection[0])
                resolved_correct += bool(set(selection[0]) & gold)
            else:
                unresolved += 1
                if llm_candidate_threshold is not None:
                    candidates = {c for c, p in probabilities.items() if p > llm_candidate_threshold}
                    unresolved_gold_missing += not (candidates & gold)
        rows.append(
            {
                "threshold": threshold,
                "n_drugs": len(drugs),
                "fraction_resolved": resolved_total / len(drugs) if drugs else float("nan"),
                "resolved_accuracy": resolved_correct / resolved_total if resolved_total else float("nan"),
                "mean_dose_forms_resolved": resolved_forms / resolved_total if resolved_total else float("nan"),
                "gold_missing_from_llm_candidates": (
                    unresolved_gold_missing / unresolved if unresolved and llm_candidate_threshold is not None
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)
