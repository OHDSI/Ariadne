import json

import pandas as pd
import pytest

from ariadne.evaluation.top_down_hierarchy_evaluator import (
    diagnose_pruning,
    evaluate_top_down,
    gold_path_report,
    sweep_descend_threshold,
)
from ariadne.simple_hierarchy import top_down_hierarchy_mapper as module
from ariadne.simple_hierarchy.top_down_hierarchy_mapper import (
    TopDownHierarchyError,
    TopDownHierarchyMapper,
    results_to_frames,
    select_parents,
)
from ariadne.utils.settings import TopDownHierarchySettings

# Root 1 -> 2, 3 ; 2 -> 4, 5 ; 3 -> 5 (DAG) ; 4 -> 6 ; 9 is the new concept's own node (excluded)
CHILDREN = {1: [2, 3], 2: [4, 5], 3: [5, 9], 4: [6], 5: [], 6: [], 9: []}
NAMES = {1: "Root", 2: "A", 3: "B", 4: "Zeta", 5: "Shared", 6: "Zeta x", 9: "Source"}
PAIRS = {(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 4), (2, 5), (2, 6), (3, 5), (4, 6)}


def _n_descendants(concept_id):
    return sum(1 for a, _ in PAIRS if a == concept_id)


class FakeHierarchy:
    def children(self, parent_ids, concept_filter):
        return {
            p: sorted(
                ((c, NAMES[c], _n_descendants(c)) for c in CHILDREN.get(p, [])), key=lambda x: (-x[2], x[1])
            )
            for p in parent_ids
        }

    def parents(self, ids, concept_filter):
        return {i: sorted(NAMES[p] for p, cs in CHILDREN.items() if i in cs) for i in ids}

    def synonyms(self, ids):
        return {i: [f"syn of {NAMES[i]}"] if i in NAMES else [] for i in ids}

    def descendant_ids(self, concept_id):
        return {concept_id}

    def concept_names(self, ids):
        return {i: NAMES[i] for i in ids if i in NAMES}

    def ancestor_descendant_pairs(self, ids):
        ids = set(ids)
        return {(a, d) for a, d in PAIRS if a in ids and d in ids}

    def ancestors_under_root(self, ids, root_id):
        levels = {(1, 2): 1, (1, 3): 1, (1, 4): 2, (1, 5): 2, (1, 6): 3, (2, 4): 1, (2, 5): 1, (2, 6): 2,
                  (3, 5): 1, (4, 6): 1}
        rows = [(i, i, NAMES[i], 0) for i in ids]
        rows += [(d, a, NAMES[a], levels[(a, d)]) for a, d in PAIRS if d in ids]
        return rows


def _settings(tmp_path, **kwargs):
    return TopDownHierarchySettings(output_folder=str(tmp_path), root_concept_id=1, max_workers=1, **kwargs)


def _fake_api(monkeypatch, yes_ids, calls=None):
    def fake(state, questions, **kwargs):
        if calls is not None:
            calls.append(questions)
        answers = {}
        for key in questions:
            p = 0.9 if int(key[1:]) in yes_ids else 0.1
            answers[key] = {"type": "noul", "noul": p}
        return {"answers": answers, "usage": {"input_tokens": 100, "output_tokens": 0}}

    monkeypatch.setattr(module, "get_decision_model_response", fake)


def test_select_parents_lowest_passing_and_dag():
    edges = [(1, 2), (1, 3), (2, 4), (2, 5), (3, 5)]
    probabilities = {2: 0.9, 3: 0.2, 4: 0.1, 5: 0.9}
    # 5 passes via 2; 3 does not pass, so only 5 is lowest
    assert select_parents(probabilities, edges, 1, 0.5) == [5]
    # nothing passes
    assert select_parents({2: 0.1, 3: 0.2}, edges, 1, 0.5) == []
    # a node whose only parent fails is unreachable
    assert select_parents({2: 0.1, 3: 0.2, 5: 0.9}, edges, 1, 0.5) == []


def test_traversal_stops_when_no_children_pass_and_asks_each_node_once(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, {2, 5}, calls)
    mapper = TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path))
    result = mapper.place_concept(100, "New", exclude_concept_ids={9})

    asked = [int(k[1:]) for q in calls for k in q]
    assert sorted(asked) == [2, 3, 4, 5]  # 5 only once despite two parents, 6 not asked (4 failed), 9 excluded
    assert result["parent_concept_ids"] == [5]
    assert result["n_requests"] == 2 and result["n_cached"] == 0
    assert result["cost"] > 0


def test_chunking(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, set(), calls)
    mapper = TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path, max_children_per_request=1))
    result = mapper.place_concept(100, "New")
    assert [len(q) for q in calls] == [1, 1]
    assert result["parent_concept_ids"] == []


def test_request_matches_jev_question_format(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, set(), calls)
    settings = _settings(tmp_path, max_grandchild_names=5)
    TopDownHierarchyMapper(FakeHierarchy(), settings).place_concept(100, "New", exclude_concept_ids={9})

    # Example subtypes are ordered by descendant count (Zeta has 1, Shared 0), not alphabetically
    assert calls[0]["c2"] == {
        "type": "noul",
        "instructions": "In the SNOMED CT hierarchy, is the source term a direct or indirect IS-A descendant of "
        'SNOMED concept ("A")?\n\n'
        "Use official SNOMED CT taxonomy and modeling conventions rather than everyday clinical phrasing.\n\n"
        "Candidate ancestor: A\n"
        "Synonyms: syn of A\n"
        "Direct parents: Root\n"
        "Example subtypes: Zeta; Shared",
        "criteria": {
            "true": 'Under SNOMED CT modeling conventions, the source term belongs under "A" as a direct or '
            "indirect IS-A descendant (or is equivalent to it).",
            "false": 'Under SNOMED CT modeling conventions, the source term does not belong under "A".',
        },
    }
    assert "Source" not in calls[0]["c3"]["instructions"]  # excluded subtype is hidden
    assert "Example subtypes: Shared" in calls[0]["c3"]["instructions"]
    model_input = json.loads(next((tmp_path / "responses").glob("input_*.json")).read_text(encoding="utf-8"))
    assert model_input["state"] == {"source_term": "New"}


def test_major_subtypes_limit(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, set(), calls)
    TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path, max_grandchild_names=1)).place_concept(100, "New")
    assert calls[0]["c2"]["instructions"].endswith("Example subtypes: Zeta")


def test_vocabulary_children_sorted_by_descendant_count(monkeypatch):
    from ariadne.simple_hierarchy.vocabulary_hierarchy import VocabularyHierarchy
    from ariadne.utils.settings import ConceptFilterSettings

    hierarchy = VocabularyHierarchy.__new__(VocabularyHierarchy)
    rows = [(1, 10, "Alpha", 2), (1, 11, "Beta", 50), (1, 12, "Gamma", 50), (1, 13, "Delta", None)]
    monkeypatch.setattr(hierarchy, "_query", lambda sql, **params: rows, raising=False)
    result = hierarchy.children([1, 2], ConceptFilterSettings(domain_ids=["Condition"]))
    assert [c[0] for c in result[1]] == [11, 12, 10, 13]
    assert result[2] == []


def test_cache_and_threshold_change(tmp_path, monkeypatch):
    calls = []
    _fake_api(monkeypatch, {2, 5}, calls)
    settings = _settings(tmp_path)
    TopDownHierarchyMapper(FakeHierarchy(), settings).place_concept(100, "New", exclude_concept_ids={9})
    n_calls = len(calls)

    again = TopDownHierarchyMapper(FakeHierarchy(), settings).place_concept(100, "New", exclude_concept_ids={9})
    assert len(calls) == n_calls
    assert again["n_requests"] == 0 and again["n_cached"] == 2

    settings.descend_threshold = 0.95
    higher = TopDownHierarchyMapper(FakeHierarchy(), settings).place_concept(100, "New", exclude_concept_ids={9})
    assert len(calls) == n_calls
    assert higher["parent_concept_ids"] == []


def test_cache_files_for_debugging(tmp_path, monkeypatch):
    _fake_api(monkeypatch, {2, 5})
    TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path)).place_concept(100, "New", exclude_concept_ids={9})
    outputs = sorted((tmp_path / "responses").glob("response_*.json"))
    inputs = sorted((tmp_path / "responses").glob("input_*.json"))
    assert len(outputs) == len(inputs) == 2

    first = json.loads(outputs[0].read_text(encoding="utf-8"))
    assert first["source_term"] == "New"
    assert first["parent_concept_id"] == 1 and first["parent_concept_name"] == "Root"
    assert [c["concept_name"] for c in first["candidates"]] == ["A", "B"]  # sorted by probability, highest first
    assert [c["probability"] for c in first["candidates"]] == [0.9, 0.1]
    assert "answers" in first["response"]

    model_input = json.loads(inputs[0].read_text(encoding="utf-8"))
    assert model_input["state"] == {"source_term": "New"}
    assert set(model_input["questions"]) == {"c2", "c3"}


def test_cached_candidates_sorted_by_probability(tmp_path, monkeypatch):
    _fake_api(monkeypatch, {3})
    TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path)).place_concept(100, "New", exclude_concept_ids={9})
    root_file = next(
        f for f in (tmp_path / "responses").glob("response_*.json")
        if json.loads(f.read_text(encoding="utf-8"))["parent_concept_id"] == 1
    )
    cached = json.loads(root_file.read_text(encoding="utf-8"))
    assert [c["concept_name"] for c in cached["candidates"]] == ["B", "A"]
    assert list(cached["response"]["answers"]) == ["c2", "c3"]  # raw response untouched


def test_failure_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "get_decision_model_response", lambda *a, **k: {"answers": {}})
    mapper = TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path))
    with pytest.raises(TopDownHierarchyError):
        mapper.place_concept(100, "New")
    assert not list((tmp_path / "responses").glob("response_*"))
    assert list((tmp_path / "responses").glob("input_*"))  # the input is kept for debugging the failure

    results = mapper.map_terms(pd.DataFrame({"source_concept_id": [100], "source_term": ["New"]}))
    assert "error" in results[0]


def test_evaluation_sweep_and_diagnosis(tmp_path, monkeypatch):
    _fake_api(monkeypatch, {2, 5})
    mapper = TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path))
    results = mapper.map_terms(pd.DataFrame({"source_concept_id": [100], "source_term": ["New"]}))
    parents, nodes = results_to_frames(results)
    assert parents["parent_concept_id"].tolist() == [5]
    assert len(nodes) == 4

    gold = pd.DataFrame({"source_concept_id": [100], "source_term": ["New"], "target_concept_id": [6]})
    per_term, summary = evaluate_top_down(results, gold, FakeHierarchy(), 0.5)
    assert summary["n_terms"] == 1 and summary["mean_api_requests"] == 2
    assert per_term.loc[0, "concepts_asked"] == 4

    sweep = sweep_descend_threshold(results, gold, FakeHierarchy(), [0.3, 0.5, 0.95], run_threshold=0.5)
    assert sweep["descend_threshold"].tolist() == [0.5, 0.95]
    assert sweep["accept_threshold"].tolist() == [0.5, 0.95]

    grid = sweep_descend_threshold(
        results, gold, FakeHierarchy(), [0.5, 0.95], run_threshold=0.5, accept_thresholds=[0.7, 0.8]
    )
    assert list(zip(grid["descend_threshold"], grid["accept_threshold"])) == [(0.5, 0.7), (0.5, 0.8)]

    # gold parent 6 sits below 4, which was rejected at depth 2 (Zeta)
    losses = diagnose_pruning(results, gold, FakeHierarchy(), 0.5)
    assert losses.loc[0, "rejected_concept_id"] == 4 and losses.loc[0, "depth"] == 2


def test_gold_path_report(tmp_path, monkeypatch):
    _fake_api(monkeypatch, {2, 5})
    mapper = TopDownHierarchyMapper(FakeHierarchy(), _settings(tmp_path))
    results = mapper.map_terms(pd.DataFrame({"source_concept_id": [100], "source_term": ["New"]}))
    gold = pd.DataFrame({"source_concept_id": [100, 100], "source_term": ["New", "New"], "target_concept_id": [6, 5]})
    report = gold_path_report(results, gold, FakeHierarchy())

    path_to_6 = report[report["gold_parent_concept_id"] == 6]
    # Top-down: Root -> A -> Zeta -> Zeta x
    assert path_to_6["concept_name"].tolist() == ["Root", "A", "Zeta", "Zeta x"]
    assert path_to_6["status"].tolist() == ["root", "passed", "rejected", "not_reached"]
    assert path_to_6["probability"].isna().tolist() == [True, False, False, True]
    assert (path_to_6["gold_parent_concept_name"] == "Zeta x").all()
    assert (path_to_6["source_term"] == "New").all()

    path_to_5 = report[report["gold_parent_concept_id"] == 5]
    assert set(path_to_5["concept_name"]) == {"Root", "A", "B", "Shared"}  # both DAG branches
    assert path_to_5.loc[path_to_5["concept_id"] == 5, "probability"].item() == 0.9

def test_select_parents_backs_off_to_accepted_ancestor():
    # Root 1 -> 2 -> 4 -> 6 and 1 -> 3 -> 5 ; 2 -> 5
    edges = [(1, 2), (1, 3), (2, 4), (2, 5), (3, 5), (4, 6)]
    probabilities = {2: 0.9, 3: 0.55, 4: 0.6, 5: 0.2, 6: 0.1}
    # Leaf 4 (0.6) is below accept, so back off to 2 ; leaf 3 (0.55) has no accepted ancestor below the root
    assert select_parents(probabilities, edges, 1, 0.5, 0.7) == [2]
    # Without a separate accept threshold, every traversal leaf is a parent
    assert select_parents(probabilities, edges, 1, 0.5) == [3, 4]
    # An accepted leaf makes its backed-off ancestor redundant
    probabilities[5] = 0.95
    assert select_parents(probabilities, edges, 1, 0.5, 0.7) == [5]
    probabilities[4] = 0.8
    assert select_parents(probabilities, edges, 1, 0.5, 0.7) == [4, 5]
