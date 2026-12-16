"""
Plots for the decision model experiments, from the result folders written by exp1_condition_mapping.py and
exp2_dose_form.py: accuracy per arm, reliability diagram of the decision model, and cost and speed per arm.

Usage (from the repo root):
    venv\\Scripts\\python.exe sandbox\\decision_model_paper\\plots.py [--results-dir DIR ...]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ARM_LABELS, ARMS, RESULTS_DIR, calibration_table, expected_calibration_error, wilson_interval

# Calibration bin edges: increasing, from 0 to 1. Bins are rebuilt from calibration_items.csv, so this can be
# changed without rerunning the experiments. Putting the thresholds (0.05 and 0.9) on edges keeps them clean.
CALIBRATION_BIN_EDGES = [0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]

# Which per-option file feeds each experiment's calibration plot. For dose forms, "calibration_option_items.csv"
# sums the probabilities of bucket members (one point per option); "calibration_items.csv" has one point per dose form.
CALIBRATION_ITEMS_FILES = {"exp2_dose_form": "calibration_option_items.csv"}

COLORS = {"llm_only": "#4C72B0", "dm_only": "#DD8452", "hybrid": "#55A868"}
TITLES = {"exp1_condition_mapping": "Condition exact matching", "exp2_dose_form": "Drug dose forms"}


def _save(fig: plt.Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_accuracy(summary: dict, title: str, folder: Path) -> None:
    arms = [a for a in ARMS if a in summary["arms"]]
    acc = np.array([summary["arms"][a]["accuracy"] for a in arms])
    low = np.array([summary["arms"][a]["accuracy_ci_low"] for a in arms])
    high = np.array([summary["arms"][a]["accuracy_ci_high"] for a in arms])
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(range(len(arms)), acc, yerr=[acc - low, high - acc], capsize=4, color=[COLORS[a] for a in arms])
    ax.set_xticks(range(len(arms)), [ARM_LABELS[a] for a in arms], rotation=15, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(max(0.0, low.min() - 0.1), 1.0)
    ax.set_title(f"{title} (n={summary['arms'][arms[0]]['n_items']})")
    _save(fig, folder, "accuracy")


def load_calibration(results_dir: Path, summary: dict) -> tuple[pd.DataFrame, float]:
    """Bins (per CALIBRATION_BIN_EDGES) and their ECE, rebuilt from the saved per-pair calibration items."""
    items = pd.read_csv(results_dir / CALIBRATION_ITEMS_FILES.get(summary["experiment"], "calibration_items.csv"))
    bins = calibration_table(items["probability"], items["correct"], edges=CALIBRATION_BIN_EDGES)
    return bins, expected_calibration_error(bins)


def draw_calibration(
    ax, ax_hist, summary: dict, bins: pd.DataFrame, ece: float, title: str, legend: bool = True
) -> None:
    """Reliability curve on `ax` and the bin counts on `ax_hist`, with the match and prune thresholds marked."""
    thresholds = summary["thresholds"]
    match_threshold = thresholds.get("match_threshold", thresholds.get("threshold"))
    prune_threshold = thresholds.get("prune_threshold", thresholds.get("llm_candidate_threshold"))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    filled = bins[bins["n"] > 0]
    low, high = wilson_interval(filled["accuracy"] * filled["n"], filled["n"])
    yerr = np.vstack([filled["accuracy"] - low, high - filled["accuracy"]])
    ax.errorbar(
        filled["mean_confidence"], filled["accuracy"], yerr=yerr, fmt="o-", color=COLORS["dm_only"], capsize=3,
        label="Decision model (95% Wilson CI)",
    )
    ax.axvline(match_threshold, color="black", linestyle=":", label=f"Match threshold {match_threshold}")
    ax.axvline(prune_threshold, color="firebrick", linestyle=":", label=f"Prune threshold {prune_threshold}")
    unit = summary["calibration"].get("unit", "top choice")
    pairs = "pairs" in unit
    ax.set_ylabel("Fraction correct" if pairs else "Accuracy of top choice")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{title}: ECE {ece:.3f}")
    if legend:
        ax.legend(loc="upper left", fontsize=8)
    centers = (bins["bin_low"] + bins["bin_high"]) / 2
    ax_hist.bar(centers, bins["n"], width=(bins["bin_high"] - bins["bin_low"]) * 0.9, color="lightgrey")
    ax_hist.axvline(match_threshold, color="black", linestyle=":")
    ax_hist.axvline(prune_threshold, color="firebrick", linestyle=":")
    if pairs:
        ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Predicted probability of option" if pairs else "Probability of top choice")
    ax_hist.set_ylabel("Pairs" if pairs else "Items")
    ax_hist.set_xlim(0, 1)


def plot_calibration(summary: dict, bins: pd.DataFrame, ece: float, title: str, folder: Path) -> None:
    fig, (ax, ax_hist) = plt.subplots(
        2, 1, figsize=(4.5, 5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    draw_calibration(ax, ax_hist, summary, bins, ece, title)
    _save(fig, folder, "calibration")


def plot_calibration_combined(results_dirs: list[Path], folder: Path) -> None:
    """Side-by-side reliability diagrams, one column per experiment."""
    fig, axes = plt.subplots(
        2, len(results_dirs), figsize=(4.5 * len(results_dirs), 5), gridspec_kw={"height_ratios": [3, 1]},
        sharex=True, sharey="row", squeeze=False,
    )
    for column, results_dir in enumerate(results_dirs):
        summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
        bins, ece = load_calibration(results_dir, summary)
        title = TITLES.get(summary["experiment"], summary["experiment"])
        draw_calibration(axes[0, column], axes[1, column], summary, bins, ece, title, legend=column == 0)
        if column > 0:
            axes[0, column].set_ylabel("")
            axes[1, column].set_ylabel("")
    fig.tight_layout()
    _save(fig, folder, "calibration_combined")


def plot_cost_time(summary: dict, title: str, folder: Path) -> None:
    arms = [a for a in ARMS if a in summary["arms"]]
    n = summary["arms"][arms[0]]["n_items"]
    fig, (ax_cost, ax_time) = plt.subplots(1, 2, figsize=(8, 3.5))
    for ax, key, label, scale in (
        (ax_cost, "total_cost_usd", f"Cost per 1,000 items (USD)", 1000 / n),
        (ax_time, "mean_latency_s", "Mean time per item (s)", 1.0),
    ):
        values = [summary["arms"][a][key] * scale for a in arms]
        ax.bar(range(len(arms)), values, color=[COLORS[a] for a in arms])
        ax.set_xticks(range(len(arms)), [ARM_LABELS[a] for a in arms], rotation=20, ha="right")
        ax.set_ylabel(label)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    fig.suptitle(f"{title}: cost and speed")
    fig.tight_layout()
    _save(fig, folder, "cost_time")


def plot_results(results_dir: Path) -> None:
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    title = TITLES.get(summary["experiment"], summary["experiment"])
    bins, ece = load_calibration(results_dir, summary)
    folder = results_dir / "figures"
    plot_accuracy(summary, title, folder)
    plot_calibration(summary, bins, ece, title, folder)
    plot_cost_time(summary, title, folder)


def overview_table(results_dirs: list[Path]) -> pd.DataFrame:
    """One row per experiment-arm combination, with the scalar metrics from each summary.json."""
    rows = []
    for results_dir in results_dirs:
        summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
        n_items = None
        for arm in [a for a in ARMS if a in summary["arms"]]:
            metrics = summary["arms"][arm]
            n_items = metrics["n_items"]
            row = {
                "experiment": summary["experiment"],
                "arm": arm,
                "arm_label": ARM_LABELS[arm],
                **{k: v for k, v in metrics.items() if k != "by_map_method"},
            }
            row["cost_per_1000_items_usd"] = metrics["total_cost_usd"] * 1000 / n_items
            for method, method_metrics in metrics.get("by_map_method", {}).items():
                row[f"n_items_{method}"] = method_metrics["n_items"]
                row[f"accuracy_{method}"] = method_metrics["accuracy"]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, nargs="*", default=None)
    args = parser.parse_args()
    folders = args.results_dir or [RESULTS_DIR / "exp1_condition_mapping", RESULTS_DIR / "exp2_dose_form"]
    done = []
    for folder in folders:
        if (folder / "summary.json").exists():
            plot_results(folder)
            done.append(folder)
            print(f"Wrote figures to {folder / 'figures'}")
        else:
            print(f"Skipping {folder}: no summary.json")
    if done:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        overview_table(done).to_csv(RESULTS_DIR / "overview.csv", index=False)
        print(f"Wrote overview table to {RESULTS_DIR / 'overview.csv'}")
    if len(done) > 1:
        plot_calibration_combined(done, RESULTS_DIR / "figures")
        print(f"Wrote combined calibration figure to {RESULTS_DIR / 'figures'}")


if __name__ == "__main__":
    main()
