"""
Shared helpers for the decision model experiments: per-item result tables, bootstrap summaries, calibration,
and run metadata.

Every experiment writes a long per-item table (one row per item and arm) with the columns in ``ITEM_COLUMNS``.
All summaries and plots are derived from that table, so both experiments are reported identically.
"""

import dataclasses
import json
import os
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"

ARM_LLM = "llm_only"
ARM_DM = "dm_only"
ARM_HYBRID = "hybrid"
ARMS = [ARM_LLM, ARM_DM, ARM_HYBRID]
ARM_LABELS = {ARM_LLM: "LLM only", ARM_DM: "Decision model only", ARM_HYBRID: "Decision model + LLM"}

# correct: evaluator verdict. latency_s / cost_usd: measured per item for non-cached calls (NaN if cached/unknown).
# n_llm_candidates: options shown to the LLM (NaN if the item never reached it).
# n_predicted / n_hits / n_gold are only filled by the dose form experiment (precision and recall).
ITEM_COLUMNS = [
    "item_id", "arm", "correct", "map_method", "latency_s", "cost_usd", "n_llm_candidates",
    "n_predicted", "n_hits", "n_gold",
]

N_BOOTSTRAP = 2000
SEED = 20260101


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_difference_ci(items: pd.DataFrame, arm_a: str, arm_b: str) -> Dict[str, Any] | None:
    """Mean difference in correctness (a - b) over the items both arms have, with a paired bootstrap 95% CI."""
    wide = items.pivot_table(index="item_id", columns="arm", values="correct", aggfunc="first")
    if arm_a not in wide or arm_b not in wide:
        return None
    diff = (wide[arm_a].astype(float) - wide[arm_b].astype(float)).dropna().to_numpy()
    low, high = bootstrap_ci(diff)
    return {
        "arms": f"{arm_a} - {arm_b}",
        "n": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "ci_low": low,
        "ci_high": high,
    }


def summarize(items: pd.DataFrame) -> Dict[str, Any]:
    """Per-arm accuracy (with CI), method breakdown, cost and time, plus paired accuracy differences."""
    summary: Dict[str, Any] = {"arms": {}}
    for arm in ARMS:
        arm_items = items[items["arm"] == arm]
        if arm_items.empty:
            continue
        correct = arm_items["correct"].astype(float).to_numpy()
        low, high = bootstrap_ci(correct)
        entry: Dict[str, Any] = {
            "n_items": int(len(arm_items)),
            "accuracy": float(correct.mean()),
            "accuracy_ci_low": low,
            "accuracy_ci_high": high,
            "fraction_llm": float((arm_items["map_method"] == "llm").mean()),
            "by_map_method": {
                method: {"n_items": int(len(group)), "accuracy": float(group["correct"].astype(float).mean())}
                for method, group in arm_items.groupby("map_method")
            },
            "total_cost_usd": float(arm_items["cost_usd"].sum(skipna=True)),
            "total_latency_s": float(arm_items["latency_s"].sum(skipna=True)),
            "mean_latency_s": float(arm_items["latency_s"].mean(skipna=True)),
            "median_latency_s": float(arm_items["latency_s"].median(skipna=True)),
            "n_items_without_timing": int(arm_items["latency_s"].isna().sum()),
        }
        if arm_items["n_llm_candidates"].notna().any():
            entry["mean_llm_candidates"] = float(arm_items["n_llm_candidates"].mean(skipna=True))
            entry["median_llm_candidates"] = float(arm_items["n_llm_candidates"].median(skipna=True))
        if arm_items["n_predicted"].notna().any():
            entry["precision"] = float(arm_items["n_hits"].sum() / arm_items["n_predicted"].sum())
            entry["recall"] = float(arm_items["n_hits"].sum() / arm_items["n_gold"].sum())
        summary["arms"][arm] = entry
    differences = [
        paired_difference_ci(items, ARM_HYBRID, ARM_LLM),
        paired_difference_ci(items, ARM_HYBRID, ARM_DM),
        paired_difference_ci(items, ARM_DM, ARM_LLM),
    ]
    summary["paired_differences"] = [d for d in differences if d is not None]
    return summary


def wilson_interval(successes: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score 95% interval for binomial proportions (NaN where n == 0)."""
    successes = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = successes / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def calibration_table(
    top_prob: np.ndarray, correct: np.ndarray, n_bins: int = 10, edges: Sequence[float] | None = None
) -> pd.DataFrame:
    """Reliability bins over [0, 1]: equal-width (`n_bins`) or with explicit increasing `edges` from 0 to 1."""
    top_prob = np.asarray(top_prob, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1) if edges is None else np.asarray(edges, dtype=float)
    n_bins = len(edges) - 1
    bin_index = np.clip(np.digitize(top_prob, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        in_bin = bin_index == b
        rows.append(
            {
                "bin_low": edges[b],
                "bin_high": edges[b + 1],
                "n": int(in_bin.sum()),
                "mean_confidence": float(top_prob[in_bin].mean()) if in_bin.any() else float("nan"),
                "accuracy": float(correct[in_bin].mean()) if in_bin.any() else float("nan"),
            }
        )
    table = pd.DataFrame(rows)
    table["accuracy_ci_low"], table["accuracy_ci_high"] = wilson_interval(table["accuracy"] * table["n"], table["n"])
    return table


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Weighted mean absolute gap between confidence and accuracy over the non-empty bins."""
    filled = table[table["n"] > 0]
    total = filled["n"].sum()
    if total == 0:
        return float("nan")
    return float((filled["n"] / total * (filled["accuracy"] - filled["mean_confidence"]).abs()).sum())


def settings_snapshot(*settings_objects: Any) -> Dict[str, Any]:
    """Dataclass settings as plain dicts (prompts included), for the results folder."""
    return {type(s).__name__: dataclasses.asdict(s) for s in settings_objects}


def environment_snapshot() -> Dict[str, Any]:
    """Model and provider names only; never keys or endpoints."""
    names = ["GENAI_PROVIDER", "LLM_MODEL", "DECISION_MODEL"]
    return {
        "env": {name: os.environ.get(name) for name in names},
        "python": platform.python_version(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


class Stopwatch:
    """Wall-clock timer: ``with Stopwatch() as sw: ...; sw.elapsed``."""

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._start


def ensure_empty_cache(folder: Path, reuse: bool) -> None:
    """Timing and cost only cover non-cached calls, so refuse a populated cache unless explicitly reused."""
    folder.mkdir(parents=True, exist_ok=True)
    if not reuse and any(folder.iterdir()):
        raise SystemExit(
            f"Cache folder {folder} is not empty; delete it for a fresh timed run or pass --reuse-cache "
            "(items answered from cache then have no timing or cost)."
        )


def load_previous_results(results_dir: Path) -> tuple[pd.DataFrame | None, Dict[str, Any] | None]:
    """Per-item table and wall-clock times of an earlier run, to keep their timing and cost when re-using caches."""
    items_path, summary_path = results_dir / "per_item.csv", results_dir / "summary.json"
    items = pd.read_csv(items_path, dtype={"item_id": str}) if items_path.exists() else None
    wall_clock = None
    if summary_path.exists():
        wall_clock = json.loads(summary_path.read_text(encoding="utf-8")).get("wall_clock_s")
    return items, wall_clock


def restore_timing(items: pd.DataFrame, previous: pd.DataFrame | None) -> pd.DataFrame:
    """Fills missing latency and cost (answers served from cache) with the values measured in the earlier run."""
    if previous is None:
        return items
    items = items.copy()
    old = previous.assign(item_id=previous["item_id"].astype(str)).set_index(["item_id", "arm"])
    key = pd.MultiIndex.from_arrays([items["item_id"].astype(str), items["arm"]])
    for column in ("latency_s", "cost_usd"):
        if column in old:
            restored = old[column][~old.index.duplicated()].reindex(key).to_numpy()
            items[column] = items[column].where(items[column].notna(), restored)
    return items


def concat_items(parts: Iterable[pd.DataFrame]) -> pd.DataFrame:
    items = pd.concat(list(parts), ignore_index=True)
    for column in ITEM_COLUMNS:
        if column not in items.columns:
            items[column] = np.nan
    return items[ITEM_COLUMNS]
