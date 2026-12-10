import pandas as pd
import pytest

from ariadne.evaluation.dose_form_evaluator import evaluate_dose_forms, sweep_dose_form_threshold
from ariadne.llm_mapping import dose_form_mapper as dfm
from ariadne.llm_mapping.dose_form_mapper import DoseFormCatalog, DoseFormMapper, DoseFormMappingError
from ariadne.utils.config_drug_mapping import ConfigDrugMapping
from ariadne.utils.settings import DoseFormMapperSettings

TABLET, CAPSULE, CREAM, OINTMENT, PASTE = 10, 11, 20, 21, 22


def _write_dose_forms(tmp_path):
    path = tmp_path / "dose_forms.csv"
    pd.DataFrame(
        {
            "concept_id": [TABLET, CAPSULE, CREAM, OINTMENT, PASTE],
            "concept_name": ["Tablet", "Capsule", "Cream", "Ointment", "Paste"],
            "bucket": [None, None, "b1", "b1", "b1"],
        }
    ).to_csv(path, index=False)
    return path


def _settings(tmp_path, **kwargs):
    return DoseFormMapperSettings(
        dose_forms_file=str(_write_dose_forms(tmp_path)),
        responses_folder=str(tmp_path / "responses"),
        instructions="Pick the dose form. {dictionary}",
        llm_system_prompt="Choose one. {dictionary}",
        max_retries=0,
        **kwargs,
    )


def _response(probabilities):
    full = {str(c): 0.0 for c in (TABLET, CAPSULE, CREAM, OINTMENT, PASTE)}
    full.update({str(c): p for c, p in probabilities.items()})
    return {
        "answers": {"dose_form": {"type": "choice", "confidence": 0.9, "probabilities": full}},
        "usage": {"input_tokens": 1000, "output_tokens": 10},
    }


def _mapper(tmp_path, monkeypatch, responses, **kwargs):
    """Mapper whose decision model returns ``responses[drug name]``."""
    mapper = DoseFormMapper(_settings(tmp_path, **kwargs))
    calls = []

    def fake_call_api(request_body):
        calls.append(request_body)
        return _response(responses[request_body["state"]["NAME"]])

    monkeypatch.setattr(mapper, "_call_api", fake_call_api)
    mapper.api_calls = calls
    return mapper


def _drugs(*names):
    return pd.DataFrame({"CODE": [f"D{i}" for i in range(len(names))], "NAME": list(names)})


def test_settings_validate_thresholds():
    with pytest.raises(ValueError, match="threshold"):
        DoseFormMapperSettings(threshold=0.4)
    with pytest.raises(ValueError, match="llm_candidate_threshold"):
        DoseFormMapperSettings(threshold=0.9, llm_candidate_threshold=0.95)


def test_catalog_confident_selection(tmp_path):
    catalog = DoseFormCatalog.from_csv(str(_write_dose_forms(tmp_path)))

    assert catalog.confident_selection({TABLET: 0.95, CAPSULE: 0.05}, 0.9) == ([TABLET], 0.95)
    # A single bucket member above the threshold returns the whole bucket
    ids, probability = catalog.confident_selection({CREAM: 0.95, TABLET: 0.05}, 0.9)
    assert ids == [CREAM, OINTMENT, PASTE]
    assert probability == pytest.approx(0.95)
    # No single member above the threshold, but the bucket sum is
    ids, probability = catalog.confident_selection({CREAM: 0.5, OINTMENT: 0.45, TABLET: 0.05}, 0.9)
    assert ids == [CREAM, OINTMENT, PASTE]
    assert probability == pytest.approx(0.95)
    # Strictly above the threshold
    assert catalog.confident_selection({TABLET: 0.9, CAPSULE: 0.1}, 0.9) is None
    assert catalog.confident_selection({TABLET: 0.5, CAPSULE: 0.3, CREAM: 0.2}, 0.9) is None


def test_map_terms_uses_decision_model_and_expands_buckets(tmp_path, monkeypatch):
    responses = {
        "tablet": {TABLET: 0.97, CAPSULE: 0.03},
        "single in bucket": {CREAM: 0.95, TABLET: 0.05},
        "bucket sum": {CREAM: 0.5, OINTMENT: 0.45, TABLET: 0.05},
    }
    mapper = _mapper(tmp_path, monkeypatch, responses)

    result = mapper.map_terms(_drugs("tablet", "single in bucket", "bucket sum"), key_column="CODE")

    assert result.to_dict("records")[0] == {
        "CODE": "D0",
        "dose_form_concept_id": TABLET,
        "dose_form_concept_name": "Tablet",
        "map_method": "decision_model",
        "probability": pytest.approx(0.97),
    }
    assert result[result["CODE"] == "D1"]["dose_form_concept_id"].tolist() == [CREAM, OINTMENT, PASTE]
    assert set(result[result["CODE"] == "D1"]["map_method"]) == {"bucket"}
    assert result[result["CODE"] == "D2"]["dose_form_concept_id"].tolist() == [CREAM, OINTMENT, PASTE]
    assert result[result["CODE"] == "D2"]["probability"].iloc[0] == pytest.approx(0.95)
    assert len(result) == 7


def test_map_terms_falls_back_to_llm_with_candidates_above_cutoff(tmp_path, monkeypatch):
    responses = {"unsure": {TABLET: 0.5, CAPSULE: 0.44, CREAM: 0.04, OINTMENT: 0.02}}
    mapper = _mapper(tmp_path, monkeypatch, responses)
    llm_calls = []

    def fake_get_llm_response(prompt, system_prompt, json_schema, json_schema_name):
        llm_calls.append({"prompt": prompt, "schema": json_schema})
        return {"content": "", "parsed_json": {"rationale": "x", "concept_id": CAPSULE}, "usage": {"total_cost_usd": 0.01}}

    monkeypatch.setattr(dfm, "get_llm_response", fake_get_llm_response)

    result = mapper.map_terms(_drugs("unsure"), key_column="CODE")

    assert result["dose_form_concept_id"].tolist() == [CAPSULE]
    assert result["map_method"].tolist() == ["llm"]
    assert result["probability"].isna().all()
    # Only dose forms above 5% are candidates, and probabilities are not shown to the LLM
    assert llm_calls[0]["schema"]["properties"]["concept_id"]["enum"] == [str(TABLET), str(CAPSULE)]
    assert "probab" not in llm_calls[0]["prompt"]
    assert mapper.get_total_cost() == pytest.approx(0.01 + 1000 * 0.042 / 1_000_000)


def test_llm_choice_in_bucket_expands_bucket(tmp_path, monkeypatch):
    responses = {"unsure": {OINTMENT: 0.6, TABLET: 0.3, CREAM: 0.1}}
    mapper = _mapper(tmp_path, monkeypatch, responses, threshold=0.99)
    monkeypatch.setattr(
        dfm,
        "get_llm_response",
        lambda **_: {"content": "", "parsed_json": {"rationale": "x", "concept_id": OINTMENT}, "usage": {}},
    )

    result = mapper.map_terms(_drugs("unsure"), key_column="CODE")

    assert result["dose_form_concept_id"].tolist() == [CREAM, OINTMENT, PASTE]
    assert set(result["map_method"]) == {"llm"}


def test_invalid_llm_choice_raises(tmp_path, monkeypatch):
    mapper = _mapper(tmp_path, monkeypatch, {"unsure": {TABLET: 0.5, CAPSULE: 0.5}})
    monkeypatch.setattr(
        dfm,
        "get_llm_response",
        lambda **_: {"content": "", "parsed_json": {"rationale": "x", "concept_id": PASTE}, "usage": {}},
    )

    with pytest.raises(DoseFormMappingError, match="not one of the candidates"):
        mapper.map_terms(_drugs("unsure"), key_column="CODE")


def test_decision_model_failure_raises_and_is_not_cached(tmp_path):
    mapper = DoseFormMapper(_settings(tmp_path))

    def failing_call_api(request_body):
        raise DoseFormMappingError("HTTP 400")

    mapper._call_api = failing_call_api

    with pytest.raises(DoseFormMappingError):
        mapper.map_terms(_drugs("tablet"), key_column="CODE")
    assert not list((tmp_path / "responses").glob("response_*.json"))


def test_responses_are_cached_per_drug_key(tmp_path, monkeypatch):
    mapper = _mapper(tmp_path, monkeypatch, {"tablet": {TABLET: 1.0}})
    mapper.map_terms(_drugs("tablet"), key_column="CODE")
    mapper.map_terms(_drugs("tablet"), key_column="CODE")

    assert len(mapper.api_calls) == 1
    assert (tmp_path / "responses" / "response_D0.json").exists()


def test_dictionary_argument_is_substituted_into_decision_model_and_llm_prompts(tmp_path, monkeypatch):
    mapper = _mapper(tmp_path, monkeypatch, {"unsure": {TABLET: 0.5, CAPSULE: 0.5}})
    system_prompts = []

    def fake_get_llm_response(prompt, system_prompt, json_schema, json_schema_name):
        system_prompts.append(system_prompt)
        return {"content": "", "parsed_json": {"rationale": "x", "concept_id": TABLET}, "usage": {}}

    monkeypatch.setattr(dfm, "get_llm_response", fake_get_llm_response)

    mapper.map_terms(_drugs("unsure"), key_column="CODE", dictionary="- NAME: the drug name\n")

    instructions = mapper.api_calls[0]["questions"]["dose_form"]["instructions"]
    assert instructions == "Pick the dose form. - NAME: the drug name"
    assert system_prompts == ["Choose one. - NAME: the drug name"]


def test_map_terms_without_dictionary_leaves_no_placeholder(tmp_path, monkeypatch):
    mapper = _mapper(tmp_path, monkeypatch, {"tablet": {TABLET: 1.0}})
    mapper.map_terms(_drugs("tablet"), key_column="CODE")

    assert mapper.api_calls[0]["questions"]["dose_form"]["instructions"].strip() == "Pick the dose form."


def test_map_terms_rejects_duplicate_keys(tmp_path, monkeypatch):
    mapper = _mapper(tmp_path, monkeypatch, {"tablet": {TABLET: 1.0}})
    drugs = pd.DataFrame({"CODE": ["D0", "D0"], "NAME": ["tablet", "tablet"]})

    with pytest.raises(ValueError, match="duplicate"):
        mapper.map_terms(drugs, key_column="CODE")


def test_state_skips_empty_values(tmp_path):
    state = DoseFormMapper.build_state(pd.Series({"A": "x", "B": None, "C": " ", "D": float("nan"), "E": 3}))
    assert state == {"A": "x", "E": 3}


def test_evaluate_dose_forms_and_sweep(tmp_path):
    gold_file = tmp_path / "gold.csv"
    pd.DataFrame(
        {
            "drug_code": ["D0", "D1", "D2"],
            "dose_form_concept_id": [TABLET, OINTMENT, CAPSULE],
        }
    ).to_csv(gold_file, index=False)
    mapped = pd.DataFrame(
        {
            "CODE": ["D0", "D1", "D1", "D1", "D2"],
            "dose_form_concept_id": [TABLET, CREAM, OINTMENT, PASTE, TABLET],
            "map_method": ["decision_model", "bucket", "bucket", "bucket", "llm"],
        }
    )

    metrics, per_drug = evaluate_dose_forms(mapped, "CODE", gold_file)

    assert metrics["n_drugs"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["precision"] == pytest.approx(2 / 5)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["fraction_llm"] == pytest.approx(1 / 3)
    assert metrics["by_map_method"]["llm"] == {"n_drugs": 1, "accuracy": 0.0}
    assert per_drug["correct"].tolist() == [True, True, False]

    catalog = DoseFormCatalog.from_csv(str(_write_dose_forms(tmp_path)))
    bucket_gold = tmp_path / "bucket_gold.csv"
    pd.DataFrame({"drug_code": ["D3"], "dose_form_concept_id": [OINTMENT]}).to_csv(bucket_gold, index=False)
    bucket_mapped = pd.DataFrame(
        {"CODE": ["D3"], "dose_form_concept_id": [CREAM], "map_method": ["decision_model"]}
    )
    bucket_metrics, bucket_per_drug = evaluate_dose_forms(
        bucket_mapped, "CODE", bucket_gold, catalog=catalog
    )
    assert bucket_metrics["accuracy"] == 1.0
    assert bucket_per_drug["correct"].tolist() == [True]

    scores = pd.DataFrame(
        [
            {"key": "D0", "concept_id": TABLET, "probability": 0.95},
            {"key": "D0", "concept_id": CAPSULE, "probability": 0.05},
            {"key": "D1", "concept_id": CREAM, "probability": 0.7},
            {"key": "D1", "concept_id": OINTMENT, "probability": 0.2},
            {"key": "D1", "concept_id": TABLET, "probability": 0.1},
            {"key": "D2", "concept_id": TABLET, "probability": 0.8},
            {"key": "D2", "concept_id": CAPSULE, "probability": 0.2},
        ]
    )
    sweep = sweep_dose_form_threshold(scores, catalog, gold_file, thresholds=(0.75, 0.9)).set_index("threshold")

    assert sweep.loc[0.75, "fraction_resolved"] == pytest.approx(1.0)
    assert sweep.loc[0.75, "resolved_accuracy"] == pytest.approx(2 / 3)
    assert sweep.loc[0.75, "mean_dose_forms_resolved"] == pytest.approx(5 / 3)
    assert sweep.loc[0.9, "fraction_resolved"] == pytest.approx(1 / 3)
    assert sweep.loc[0.9, "gold_missing_from_llm_candidates"] == pytest.approx(0.0)


def test_config_drug_mapping_parses_dose_form_mapping(tmp_path):
    config_path = tmp_path / "drug_config.yaml"
    config_path.write_text(
        "dose_form_mapping:\n"
        "  threshold: 0.8\n"
        "  llm_candidate_threshold: 0.1\n"
        "  instructions: pick\n",
        encoding="utf-8",
    )

    config = ConfigDrugMapping(filename=str(config_path))

    assert config.dose_form_mapping.threshold == 0.8
    assert config.dose_form_mapping.llm_candidate_threshold == 0.1
    assert config.to_dict()["dose_form_mapping"]["threshold"] == 0.8
