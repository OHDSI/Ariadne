# AGENTS.md

## Project Scope
- Ariadne maps source clinical terms to OMOP standard concepts using a staged pipeline: cleanup -> candidate search -> LLM selection -> evaluation.
- Core packages are under `src/ariadne/`: `term_cleanup`, `vector_search`, `llm_mapping`, `verbatim_mapping`, `evaluation`, `utils`.
- Runtime behavior is mostly configuration-driven via `config_condition_mapping.yaml` loaded by `Config` in `src/ariadne/utils/config.py`.

## Architecture and Data Flow
- Fast exact matching path: `VocabVerbatimTermMapper` (`src/ariadne/verbatim_mapping/vocab_verbatim_term_mapper.py`) normalizes source terms and looks up a local pickle index (`verbatim_mapping.verbatim_mapping_index_file`, e.g. `data/verbatim_condition_index.pkl`).
- Candidate generation path: `HecateConceptSearcher` (`src/ariadne/vector_search/hecate_concept_searcher.py`) queries external Hecate API and returns ranked candidates (`matched_concept_*`, `match_rank`).
- Context enrichment: `add_concept_context(...)` in `src/ariadne/llm_mapping/concept_context_retriever.py` joins OMOP DB metadata (parents/children/synonyms) onto candidate rows.
- Optional decision-model pre-step: `DecisionModelMapper.map_terms(...)` (`src/ariadne/llm_mapping/decision_model_mapper.py`) takes the same input as `LlmMapper`, asks a TypeSafe System One model (Jev) one `choice` question (candidate concept IDs + `no_match`), and returns `(mapped, remaining)`: options with p > `match_threshold` are final, candidates with p < `prune_threshold` are dropped from `remaining` for the LLM. Configured in `decision_model_mapping` (target context follows `llm_mapping.context`); needs `DECISION_MODEL`, `DECISION_MODEL_ENDPOINT`, `DECISION_MODEL_API_KEY`, called via `get_decision_model_response(...)` in `gen_ai_api.py`. Responses are cached per source ID in `responses_folder`; thresholds are applied after loading, and `sweep_decision_thresholds(...)` (`src/ariadne/evaluation/decision_model_evaluator.py`) tunes them from cached scores.
- Final selection: `LlmMapper.map_terms(...)` (`src/ariadne/llm_mapping/llm_mapper.py`) runs multi-step prompts from `config_condition_mapping.yaml` and outputs `mapped_concept_id`, `mapped_concept_name`, `mapped_rationale`.
- Drug dose forms: `DoseFormMapper.map_terms(drugs, key_column)` (`src/ariadne/llm_mapping/dose_form_mapper.py`) maps drug rows directly to dose form concepts, separate from `LlmDrugStructurer` (which does not extract dose forms). A TypeSafe decision model scores the dose forms in `data/dose_forms_selection.csv`; a dose form or bucket (ambiguous dose forms sharing `bucket`, scored by summed probability) above `dose_form_mapping.threshold` (the single 0.9 parameter in `config_drug_mapping.yaml`) is selected, and a bucket yields one row per member. Otherwise dose forms above `llm_candidate_threshold` go to an LLM, whose choice is also expanded to its bucket. Output columns: `dose_form_concept_id`, `dose_form_concept_name`, `map_method` (`decision_model`, `bucket`, `llm`), `probability`; failures raise. Responses are cached per drug key in `responses_folder`; `evaluate_dose_forms(...)` and `sweep_dose_form_threshold(...)` (`src/ariadne/evaluation/dose_form_evaluator.py`) evaluate against `data/gold_standards/drug_dose_forms.csv`; `sandbox/run_dose_form_mapping.py` runs it.
- Drug/device classification: `DrugDeviceClassifier.classify(df, code_column)` (`src/ariadne/llm_mapping/drug_device_classifier.py`) first asks a TypeSafe decision model (`drug`/`device`/`other`, cached per code in `drug_device_classification.responses_folder`); a category above `drug_device_classification.threshold` (0.9) is final (`map_method` `decision_model`), rows at or below go to the batched LLM (`llm`). `classification_df` also carries `map_method` and `probability`.
- Evaluation: `evaluate(...)` and `evaluate_concept_search(...)` in `src/ariadne/evaluation/` compare outputs against `data/gold_standards/exact_matching_gs.csv`.

## Critical Runtime Dependencies
- Required env vars are documented in `.env.example` (`VOCAB_CONNECTION_STRING`, `VOCAB_SCHEMA`, `GENAI_PROVIDER`, model/API settings).
- OHDSI Vocabularies DB access is required for `term_downloader` and `concept_context_retriever`.
- External services:
  - TypeSafe System One API (`DECISION_MODEL_ENDPOINT`) for the optional decision-model pre-step.
  - Hecate HTTP API (`https://hecate.pantheon-hds.com/api/search_standard`) for vector/candidate search.
  - OpenAI/Azure/LM Studio via `src/ariadne/utils/gen_ai_api.py` for embeddings + LLM calls.
- spaCy model `en_core_web_sm` must be installed for term normalization (`TermNormalizer`).
- SNOMED CT MRCM refset snapshots (Domain, AttributeDomain, AttributeRange) in `data/mrcm/` (copied from the SNOMED RF2 release `Snapshot/Refset/Metadata/`) for attribute validation.

## Developer Workflows (Observed)
- Python environment: always use the repo venv (Python 3.12) at `venv\Scripts\python.exe`; the system `python` on PATH is 3.9 and will fail (the code needs 3.12+). Do not install packages globally. Run tests with `venv\Scripts\python.exe -m pytest` and install with `venv\Scripts\python.exe -m pip install -e ".[test]"`.
- Install package in editable mode from repo root: `pip install -e .` (see `README.md`).
- No formal CLI exists; run modules/scripts directly (many files have `if __name__ == "__main__":` examples).
- Build verbatim term corpus/index:
  1. Run `download_terms()` from `src/ariadne/verbatim_mapping/term_downloader.py` to create parquet files in `verbatim_mapping.terms_folder` (e.g. `data/terms_condition/`).
  2. Instantiate `VocabVerbatimTermMapper` to auto-create/load the index at `verbatim_mapping.verbatim_mapping_index_file`.
- Docs workflow is in `sandbox/documentation.sh` (`mkdocs serve`, `mkdocs gh-deploy`).
- Tests live in `tests/` (pytest, configured in `pyproject.toml`); `sandbox/` holds run scripts.

## Project-Specific Conventions
- Sentinel "no match" concept ID is `-1` (used in `LlmMapper` and evaluators), not `None`.
- LLM responses are cached on disk by source ID + prompt step: `data/llm_mapper_responses/response_<source_id>_s<step>.txt`.
- Column naming is stable and pipeline-oriented; reuse existing names to avoid merge bugs:
  - source: `source_concept_id`, `source_term`, `cleaned_term`
  - candidates: `matched_concept_id`, `matched_concept_name`, `match_rank`, `matched_* context columns`
  - final: `mapped_concept_id`, `mapped_concept_name`, `mapped_rationale`, optional `map_method` (`verbatim`, `decision_model`, `llm`)
- Paths in config are relative to project root through `resolve_path(...)` in `src/ariadne/utils/utils.py`.
- Hierarchy role groups: `result["role_groups"] = [{"group": n, "members": [{attribute, concept_id, concept_name, concept_code}]}]` built by `group_attributes(...)` (`src/ariadne/hierarchy/role_grouper.py`); `result["attributes"]` stays flat for evaluation, and evaluator rows carry `relationship_groups` (e.g. `"1;2"`) used by the RF2 exporter. Grouping rules live in `hierarchy.mrcm.grouping`; `regroup_results(...)` regroups cached results without LLM calls; `validate_role_groups(...)` (`mrcm_validator.py`) reports violations.

## Guardrails for Changes
- Keep YAML keys in sync with the settings dataclass field names in `src/ariadne/utils/settings.py` (built by `Config` in `src/ariadne/utils/config.py` via `build_dataclass`).
- Preserve caching behavior in `LlmMapper` when changing prompt logic (it is relied on for cost control and reproducibility).
- If you add tests, place them under `tests/` so existing pytest discovery (`pyproject.toml`) picks them up.
- Tests needing local data are marked `data` and excluded by default; run them with `pytest -m data` (e.g. `tests/test_mrcm_compliance.py`, results via `ARIADNE_HIERARCHY_RESULTS`).

