from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from ariadne.utils.utils import resolve_path

GOLD_KEY = "drug_code"
GOLD_DOMAIN = "domain_id"
GOLD_NAME = "drug_name"
CATEGORIES = ["drug", "device", "other"]


def evaluate_drug_device_classification(
    classification: pd.DataFrame,
    gold_standard_file: str | Path = "data/gold_standards/drug_drug_or_device.csv",
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Evaluates :attr:`DrugDeviceSplit.classification_df` against the drug-or-device gold standard.

    Args:
        classification: DataFrame with columns ``drug_code`` and ``category`` (``drug``, ``device`` or ``other``).
        gold_standard_file: Gold standard CSV with ``drug_code`` and ``domain_id`` (``Drug`` or ``Device``).

    Returns:
        (metrics, per-code results; these include ``map_method``, ``probability`` and ``escalated_to_llm`` when the
        classification has them). Only codes in the gold standard are evaluated. Metrics contain ``n_rows``,
        ``accuracy``, ``confusion_matrix`` (gold rows by predicted category) and per-class ``precision``, ``recall``
        and ``f1`` for ``drug`` and ``device``. Predictions of ``other`` count as wrong.
    """
    gold = pd.read_csv(resolve_path(gold_standard_file), dtype={GOLD_KEY: str})
    gold = gold.assign(gold_category=gold[GOLD_DOMAIN].str.strip().str.lower())
    predicted_columns = [GOLD_KEY, "category"] + [c for c in ("map_method", "probability") if c in classification]
    results = gold[[GOLD_KEY, GOLD_NAME, "gold_category"]].merge(
        classification.astype({GOLD_KEY: str})[predicted_columns],
        on=GOLD_KEY,
        how="inner",
    )
    if "map_method" in results:
        results["escalated_to_llm"] = results["map_method"] == "llm"
    results["correct"] = results["gold_category"] == results["category"]

    confusion = pd.crosstab(results["gold_category"], results["category"]).reindex(
        index=["drug", "device"], columns=CATEGORIES, fill_value=0
    )
    metrics: Dict[str, Any] = {
        "n_rows": len(results),
        "n_gold_rows_missing": len(gold) - len(results),
        "accuracy": float(results["correct"].mean()) if len(results) else float("nan"),
        "confusion_matrix": confusion,
    }
    for category in ["drug", "device"]:
        true_positive = int(((results["category"] == category) & results["correct"]).sum())
        predicted = int((results["category"] == category).sum())
        actual = int((results["gold_category"] == category).sum())
        precision = true_positive / predicted if predicted else float("nan")
        recall = true_positive / actual if actual else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
        metrics[category] = {"precision": precision, "recall": recall, "f1": f1}
    return metrics, results
