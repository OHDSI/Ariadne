import pandas as pd
import pytest

from ariadne.evaluation.drug_device_evaluator import evaluate_drug_device_classification
from ariadne.llm_mapping.device_structurer import DeviceStructurer, normalize_devices
from ariadne.llm_mapping.drug_device_classifier import DrugDeviceClassificationError, DrugDeviceClassifier
from ariadne.utils.settings import DeviceStructuringSettings, DrugDeviceClassificationSettings


def _classifier(tmp_path, batch_size=25):
    return DrugDeviceClassifier(
        DrugDeviceClassificationSettings(
            llm_mapper_responses_folder=str(tmp_path), system_prompt="classify prompt", batch_size=batch_size,
            instructions="classify {dictionary}", responses_folder=str(tmp_path / "dm"),
        )
    )


def _scores(drug=0.0, device=0.0, other=0.0):
    return {"drug": drug, "device": device, "other": other}


def _all_uncertain(classifier, monkeypatch):
    monkeypatch.setattr(classifier, "_score_row", lambda code, state, dictionary: _scores(0.5, 0.3, 0.2))


def _source():
    return pd.DataFrame(
        {
            "code": ["C", "A", "B"],
            "name": ["Glucose strip", "Advil tablet", "Mystery item"],
        }
    )


def test_classify_splits_rows_and_keeps_columns(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    _all_uncertain(classifier, monkeypatch)

    def fake_call(stage, records, system_prompt, schema):
        assert stage == "classify"
        assert system_prompt == "classify prompt"
        # Rows are sorted by the first non-code column: Advil, Glucose, Mystery.
        return {
            "results": [
                {"row_number": 0, "category": "drug"},
                {"row_number": 1, "category": "device"},
                {"row_number": 2, "category": "other"},
            ]
        }

    monkeypatch.setattr(classifier, "_call_llm_batch", fake_call)

    split = classifier.classify(_source(), "code")

    assert split.drug_df.to_dict("records") == [{"code": "A", "name": "Advil tablet"}]
    assert split.device_df.to_dict("records") == [{"code": "C", "name": "Glucose strip"}]
    assert split.other_df.to_dict("records") == [{"code": "B", "name": "Mystery item"}]
    assert split.classification_df[["drug_code", "category"]].to_dict("records") == [
        {"drug_code": "A", "category": "drug"},
        {"drug_code": "C", "category": "device"},
        {"drug_code": "B", "category": "other"},
    ]


def test_classify_batches_rows(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path, batch_size=2)
    _all_uncertain(classifier, monkeypatch)
    batch_sizes = []

    def fake_call(stage, records, system_prompt, schema):
        batch_sizes.append(len(records))
        return {"results": [{"row_number": r["row_number"], "category": "drug"} for r in records]}

    monkeypatch.setattr(classifier, "_call_llm_batch", fake_call)

    split = classifier.classify(_source(), "code")

    assert batch_sizes == [2, 1]
    assert len(split.drug_df) == 3


def test_classify_raises_when_batch_is_filtered(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    _all_uncertain(classifier, monkeypatch)
    monkeypatch.setattr(classifier, "_call_llm_batch", lambda **kwargs: None)

    with pytest.raises(DrugDeviceClassificationError, match="no classification"):
        classifier.classify(_source(), "code")


def test_classify_raises_when_rows_are_missing(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    _all_uncertain(classifier, monkeypatch)
    monkeypatch.setattr(
        classifier,
        "_call_llm_batch",
        lambda **kwargs: {"results": [{"row_number": 0, "category": "drug"}]},
    )

    with pytest.raises(DrugDeviceClassificationError, match="did not classify"):
        classifier.classify(_source(), "code")


def test_classify_uses_decision_model_and_routes_uncertain_rows_to_llm(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    scores = {
        "A": _scores(drug=0.95, device=0.03, other=0.02),
        "B": _scores(drug=0.9, device=0.05, other=0.05),  # exactly at the threshold: not confident
        "C": _scores(drug=0.02, device=0.97, other=0.01),
    }
    monkeypatch.setattr(classifier, "_score_row", lambda code, state, dictionary: scores[code])
    llm_rows = []

    def fake_call(stage, records, system_prompt, schema):
        llm_rows.extend(r["name"] for r in records)
        return {"results": [{"row_number": r["row_number"], "category": "other"} for r in records]}

    monkeypatch.setattr(classifier, "_call_llm_batch", fake_call)

    split = classifier.classify(_source(), "code")

    assert llm_rows == ["Mystery item"]
    result = split.classification_df.set_index("drug_code")
    assert result["category"].to_dict() == {"A": "drug", "C": "device", "B": "other"}
    assert result["map_method"].to_dict() == {"A": "decision_model", "C": "decision_model", "B": "llm"}
    assert result.loc["A", "probability"] == pytest.approx(0.95)
    assert pd.isna(result.loc["B", "probability"])


def test_classify_skips_llm_when_all_rows_are_confident(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    monkeypatch.setattr(classifier, "_score_row", lambda code, state, dictionary: _scores(drug=0.99))

    def fail(**kwargs):
        raise AssertionError("LLM must not be called")

    monkeypatch.setattr(classifier, "_call_llm_batch", fail)

    assert len(classifier.classify(_source(), "code").drug_df) == 3


def test_score_row_calls_decision_model_and_caches(tmp_path, monkeypatch):
    classifier = _classifier(tmp_path)
    calls = []

    def fake_response(state, questions, **kwargs):
        calls.append((state, questions))
        return {"answers": {"category": {"probabilities": {"drug": 0.7, "device": 0.2, "other": 0.1}}}}

    monkeypatch.setattr("ariadne.llm_mapping.drug_device_classifier.get_decision_model_response", fake_response)

    state = classifier._build_state(pd.Series({"code": "A", "name": "Advil", "empty": ""}), "code")
    assert state == {"name": "Advil"}
    assert classifier._score_row("A", state, "dict")["drug"] == pytest.approx(0.7)
    assert classifier._score_row("A", state, "dict")["drug"] == pytest.approx(0.7)
    assert len(calls) == 1
    assert calls[0][1]["category"]["instructions"] == "classify dict"


def test_requires_instructions(tmp_path):
    with pytest.raises(ValueError, match="instructions"):
        DrugDeviceClassifier(DrugDeviceClassificationSettings(llm_mapper_responses_folder=str(tmp_path)))


def test_classify_rejects_duplicate_codes(tmp_path):
    df = pd.DataFrame({"code": ["A", "A"], "name": ["x", "y"]})
    with pytest.raises(ValueError, match="duplicate"):
        _classifier(tmp_path).classify(df, "code")


def test_structure_devices_and_normalize(tmp_path, monkeypatch):
    structurer = DeviceStructurer(
        DeviceStructuringSettings(llm_mapper_responses_folder=str(tmp_path), system_prompt="device prompt")
    )

    def fake_call(stage, records, system_prompt, schema):
        assert stage == "device"
        assert system_prompt == "device prompt"
        return {"results": [{"row_number": 0, "full_device_name": "Blood glucose strip"}]}

    monkeypatch.setattr(structurer, "_call_llm_batch", fake_call)

    devices = structurer.structure_devices(pd.DataFrame({"code": ["D1"], "name": ["strip"]}), "code")
    assert devices.to_dict("records") == [{"drug_code": "D1", "full_device_name": "Blood glucose strip"}]

    assert normalize_devices(devices).to_dict("records") == [
        {
            "concept_name": "Blood glucose strip",
            "domain_id": "Device",
            "concept_class_id": "Device",
            "concept_code": "D1",
        }
    ]


def test_normalize_devices_skips_rows_without_name():
    devices = pd.DataFrame({"drug_code": ["D1", "D2"], "full_device_name": [None, "Catheter"]})
    assert normalize_devices(devices)["concept_code"].tolist() == ["D2"]


def test_evaluate_drug_device_classification(tmp_path):
    gold_file = tmp_path / "gold.csv"
    pd.DataFrame(
        {
            "drug_code": ["1", "2", "3", "4"],
            "drug_name": ["a", "b", "c", "d"],
            "domain_id": ["Drug", "Drug", "Device", "Device"],
        }
    ).to_csv(gold_file, index=False)
    classification = pd.DataFrame(
        {"drug_code": ["1", "2", "3", "4"], "category": ["drug", "device", "device", "other"],
         "map_method": ["decision_model", "llm", "decision_model", "llm"]}
    )

    metrics, results = evaluate_drug_device_classification(classification, gold_file)

    assert metrics["n_rows"] == 4
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["drug"]["precision"] == pytest.approx(1.0)
    assert metrics["drug"]["recall"] == pytest.approx(0.5)
    assert metrics["device"]["precision"] == pytest.approx(0.5)
    assert metrics["device"]["recall"] == pytest.approx(0.5)
    assert metrics["confusion_matrix"].loc["device", "other"] == 1
    assert results["correct"].tolist() == [True, False, True, False]
    assert results["escalated_to_llm"].tolist() == [False, True, False, True]
