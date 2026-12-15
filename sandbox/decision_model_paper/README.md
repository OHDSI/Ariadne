# Decision models in term mapping: experiments

Two experiments compare three arms on accuracy, calibration, cost and speed:

| Arm | Meaning |
| --- | --- |
| `llm_only` | The reasoning LLM sees all candidates (all 120 dose forms in experiment 2). |
| `dm_only` | The decision model's best guess, no thresholds. |
| `hybrid` | Current flow with the default thresholds: confident decisions are final, the rest go to the LLM. |

- **Experiment 1** (`exp1_condition_mapping.py`): condition exact matching, restricted to the gold-standard terms that
  verbatim matching does not resolve (the ones that enter the decision model). It reads the notebook intermediates
  (`exact_matching_verbatim_maps.csv`, `exact_matching_vector_search_context.csv`) from `data/notebook_results/`, so run
  `docs/notebooks/01_evaluate_exact_mapping.ipynb` through the context step first. Correctness comes from `evaluate`
  (single answer, `exactMatch` target A or B, or `-1` for `broadMatch` terms). Terms without Hecate candidates are
  `-1` in every arm (`map_method` = `no_candidates`). Codes that occur on several rows (3 of the 499 unmatched
  rows) are counted once, so the population is 496 terms.
- **Experiment 2** (`exp2_dose_form.py`): dose forms for the drugs of `sandbox/run_dose_form_mapping.py`. Correctness
  comes from `evaluate_dose_forms` (any output in the gold set or sharing its bucket); precision and recall are reported
  too, since bucket expansion inflates accuracy. "Accuracy" is therefore defined differently in the two experiments and
  should not be pooled.

## Running

From the repo root, with the repo venv (needs the `.env` with LLM and decision model settings; `matplotlib` for plots):

```
venv\Scripts\python.exe sandbox\decision_model_paper\exp1_condition_mapping.py --reuse-cache
venv\Scripts\python.exe sandbox\decision_model_paper\exp2_dose_form.py --reuse-cache
venv\Scripts\python.exe sandbox\decision_model_paper\plots.py
```

`--limit N` runs a few items only (use with `--results-dir` for a smoke test). The runs are **not cached on purpose**:
cost and latency are measured per item for non-cached calls, with a separate cache folder per arm under
`results/<experiment>/cache/`. The scripts refuse a non-empty cache; delete it for a fresh timed run, or pass
`--reuse-cache` to re-run from the cache (e.g. to add new output columns without new API calls). With
`--reuse-cache`, latency and cost of cached items are taken from the existing `per_item.csv` (and wall-clock times
from `summary.json`) in the same results folder, so keep that folder in place. Latency of API calls is noisy; it is a
single run.

The hybrid arm reuses the decision model answers of the `dm_only` arm: its time and cost are the decision model's plus
the LLM's for escalated items. The experiment scripts use the library unchanged (experiment 2 calls
`DoseFormMapper._choose_with_llm` for the LLM-only arm).

## Results (`results/<experiment>/`)

- `per_item.csv`: one row per item and arm (`correct`, `map_method`, `latency_s`, `cost_usd`, `n_llm_candidates` =
  options shown to the LLM, excluding `no_match`; dose forms also
  `n_predicted`, `n_hits`, `n_gold`). All summaries and plots derive from it.
- `summary.json`: accuracy with bootstrap 95% CI (2000 resamples over items), paired accuracy differences, share
  resolved by the decision model (`by_map_method`), cost, time, thresholds, ECE, failures, and for experiment 1 the
  candidate-recall upper bound.
- `decision_model_scores.csv`, `calibration_items.csv`, `calibration_bins.csv`: the decision model probabilities and
  the 10-bin reliability data. Experiment 1 calibrates over (term, option) pairs: every candidate (about 25 per term)
  plus `no_match`, each with its probability and whether choosing it would be correct under the `evaluate` rules
  (`is_no_match` flags the `no_match` rows). Experiment 2 calibrates over (drug, dose form) pairs (all catalog dose
  forms, each with its own probability; correct = in the gold set or sharing a bucket with a gold dose form). Note
  that the dose form threshold applies to bucket-summed probabilities, so its line is only approximate on this plot.
  The top-choice versions are in `calibration_top_choice_items.csv` and `ece_top_choice`.
- `config_snapshot.json`: settings (including prompts) and model names. Keys and endpoints are not recorded.
- `figures/`: `accuracy`, `calibration`, `cost_time` as PNG and SVG. `results/figures/calibration_combined` puts the two
  experiments' calibration plots side by side (made when both experiments have results).
