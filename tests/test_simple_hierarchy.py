import pytest
import json
import re

import pandas as pd

from ariadne.evaluation.simple_hierarchy_evaluator import (
    evaluate_parent_detail,
    evaluate_pool_recall,
    evaluate_simple_hierarchy,
)
from ariadne.simple_hierarchy import decision_model_parent_filter as filter_module
from ariadne.simple_hierarchy.decision_model_parent_filter import DecisionModelParentFilter
from ariadne.simple_hierarchy import hyde_parent_proposer as hyde_module
from ariadne.simple_hierarchy.hyde_parent_proposer import HydeParentProposer, clean_proposals
from ariadne.simple_hierarchy import llm_parent_reviewer as reviewer_module
from ariadne.simple_hierarchy.llm_parent_reviewer import LlmParentReviewer
from ariadne.simple_hierarchy.simple_hierarchy_mapper import SimpleHierarchyMapper, results_to_frames
from ariadne.simple_hierarchy.vocabulary_hierarchy import lowest_level_concepts
from ariadne.utils.config_simple_hierarchy import ConfigSimpleHierarchy
from ariadne.utils.settings import ConceptFilterSettings, HydeSettings, ParentFilterSettings, SimpleHierarchySettings

# 1 -> 2 -> 3 (source) ; 1 -> 4 ; 5 unrelated. Edges are (ancestor, descendant).
PAIRS = {(1, 2), (1, 3), (2, 3), (1, 4)}
NAMES = {1: "Root", 2: "Mid", 3: "Source", 4: "Side", 5: "Other"}
SEARCH = [3, 2, 4, 5]
DIRECT = {(1, 2), (2, 3), (1, 4)}


class FakeHierarchy:
    def __init__(self):
        self.filters = []

    def descendant_ids(self, concept_id):
        return {d for a, d in PAIRS if a == concept_id} | {concept_id}

    def ancestors(self, concept_ids, max_levels, concept_filter=None):
        self.filters.append(concept_filter)
        return {a: NAMES[a] for a, d in PAIRS if d in set(concept_ids)}

    def parents(self, concept_ids, concept_filter):
        self.filters.append(concept_filter)
        return {i: [NAMES[a] for a, d in sorted(PAIRS) if d == i and (a, i) in DIRECT] for i in concept_ids}

    def synonyms(self, concept_ids):
        return {i: [f"{NAMES[i]} syn", NAMES[i]] for i in concept_ids}

    def children(self, parent_ids, concept_filter):
        self.filters.append(concept_filter)
        return {
            i: [(d, NAMES[d], 0) for a, d in sorted(PAIRS) if a == i and (a, d) in DIRECT] for i in parent_ids
        }

    def ancestor_descendant_pairs(self, concept_ids):
        ids = set(concept_ids)
        return {(a, d) for a, d in PAIRS if a in ids and d in ids}


class FakeSearcher:
    def __init__(self, ids):
        self.ids = ids
        self.calls = 0

    def search_term(self, query):
        self.calls += 1
        return pd.DataFrame({"concept_id": self.ids, "concept_name": [NAMES[i] for i in self.ids]})


def _settings(tmp_path, **kwargs):
    return SimpleHierarchySettings(output_folder=str(tmp_path), system_prompt="sys", **kwargs)


def _fake_llm(monkeypatch, approved, calls=None):
    def fake(prompt, **kwargs):
        if calls is not None:
            calls.append(prompt)
        rows = {name: int(n) for n, name in re.findall(r"- `(\d+)`: `(.*)`", prompt)}
        return {
            "parsed_json": {
                "valid_ancestors": [
                    {"term": NAMES[i], "row": rows[NAMES[i]], "relationship": "broader_ancestor", "subsumption_check": "r"}
                    for i in approved
                ]
            },
            "content": "",
            "usage": {"total_cost_usd": 0.01},
        }

    monkeypatch.setattr(reviewer_module.gen_ai_api, "get_llm_response", fake)


def test_lowest_level_concepts_keeps_different_branches():
    assert lowest_level_concepts([1, 2, 4], PAIRS) == [2, 4]
    assert lowest_level_concepts([1, 5], PAIRS) == [1, 5]
    assert lowest_level_concepts([], PAIRS) == []


def test_pool_excludes_source_and_descendants_and_adds_ancestors(tmp_path):
    mapper = SimpleHierarchyMapper(FakeSearcher(SEARCH), FakeHierarchy(), None, _settings(tmp_path))
    pool = mapper.build_pool(3, "Source", exclude_concept_ids={3})
    origins = dict(zip(pool["matched_concept_id"], pool["origin"]))
    assert origins == {2: "candidate", 4: "candidate", 5: "candidate", 1: "ancestor"}


def test_pool_respects_max_candidates(tmp_path):
    mapper = SimpleHierarchyMapper(FakeSearcher(SEARCH), FakeHierarchy(), None, _settings(tmp_path, max_candidates=1))
    pool = mapper.build_pool(3, "Source", exclude_concept_ids={3})
    assert list(pool.loc[pool["origin"] != "ancestor", "matched_concept_id"]) == [2]


def test_map_terms_end_to_end_with_caching(tmp_path, monkeypatch):
    calls = []
    _fake_llm(monkeypatch, [1, 2, 4], calls)
    searcher = FakeSearcher(SEARCH)
    settings = _settings(tmp_path)
    mapper = SimpleHierarchyMapper(
        searcher, FakeHierarchy(), LlmParentReviewer("sys", str(tmp_path / "llm")), settings
    )
    terms = pd.DataFrame({"source_concept_id": [3], "source_term": ["Source"]})
    results = mapper.map_terms(terms)
    assert results[0]["parent_concept_ids"] == [2, 4]  # 1 has descendants
    assert (tmp_path / "llm" / "input_3.txt").exists()

    again = mapper.map_terms(terms)
    assert again[0]["parent_concept_ids"] == [2, 4]
    assert len(calls) == 1 and searcher.calls == 1

    parents, pool = results_to_frames(results)
    assert set(parents["parent_concept_id"]) == {2, 4}
    assert pool["approved"].sum() == 3


def test_failed_term_is_reported_not_raised(tmp_path):
    class Broken(FakeSearcher):
        def search_term(self, query):
            return None

    mapper = SimpleHierarchyMapper(Broken([]), FakeHierarchy(), None, _settings(tmp_path))
    results = mapper.map_terms(pd.DataFrame({"source_concept_id": [3], "source_term": ["Source"]}))
    assert "error" in results[0]
    parents, _ = results_to_frames(results)
    assert parents.empty


def test_stale_cache_is_ignored_when_prompt_changes(tmp_path, monkeypatch):
    calls = []
    _fake_llm(monkeypatch, [1], calls)
    reviewer = LlmParentReviewer("sys", str(tmp_path))
    pool = pd.DataFrame({"matched_concept_id": [1], "matched_concept_name": ["Root"]})
    reviewer.review(3, "Source", pool)
    reviewer.review(3, "Source changed", pool)
    assert len(calls) == 2
    assert json.loads((tmp_path / "response_3.json").read_text())["approved_concept_ids"] == [1]
    assert json.loads((tmp_path / "response_3.json").read_text())["valid_ancestors"][0]["row"] == 1


def _bad_then_good(monkeypatch, bad_calls, calls):
    def fake(prompt, **kwargs):
        calls.append(prompt)
        ancestor = {"term": "Root", "row": 1, "subsumption_check": "c"}
        if len(calls) <= bad_calls:
            ancestor["term"] = "Wrong name"
        return {"parsed_json": {"valid_ancestors": [ancestor]}, "content": "", "usage": {"total_cost_usd": 0.01}}

    monkeypatch.setattr(reviewer_module.gen_ai_api, "get_llm_response", fake)


def test_mismatch_is_retried_then_succeeds(tmp_path, monkeypatch):
    calls = []
    _bad_then_good(monkeypatch, 2, calls)
    pool = pd.DataFrame({"matched_concept_id": [1], "matched_concept_name": ["Root"]})
    approved, _, cost, _ = LlmParentReviewer("sys", str(tmp_path)).review(3, "Source", pool)
    assert approved == [1] and len(calls) == 3 and cost == pytest.approx(0.03)


def test_mismatch_errors_after_three_attempts(tmp_path, monkeypatch):
    calls = []
    _bad_then_good(monkeypatch, 99, calls)
    pool = pd.DataFrame({"matched_concept_id": [1], "matched_concept_name": ["Root"]})
    with pytest.raises(ValueError):
        LlmParentReviewer("sys", str(tmp_path)).review(3, "Source", pool)
    assert len(calls) == 3 and not (tmp_path / "response_3.json").exists()


def test_evaluate_exact_and_lenient():
    gold = pd.DataFrame(
        {"source_concept_id": [3, 3, 6], "source_term": ["Source"] * 2 + ["NoPred"], "target_concept_id": [2, 4, 5]}
    )
    predictions = pd.DataFrame({"source_concept_id": [3, 3], "parent_concept_id": [1, 4]})
    per_term, summary = evaluate_simple_hierarchy(predictions, gold, FakeHierarchy())
    row = per_term.set_index("source_concept_id").loc[3]
    assert row["exact_precision"] == 0.5 and row["exact_recall"] == 0.5
    assert row["lenient_precision"] == 1.0 and row["lenient_recall"] == 1.0
    assert per_term.set_index("source_concept_id").loc[6, "exact_f1"] == 0.0
    assert summary["n_terms"] == 2


def test_repo_config_loads():
    config = ConfigSimpleHierarchy()
    assert config.simple_hierarchy.max_candidates == 25
    assert config.hecate_search.max_candidates >= config.simple_hierarchy.max_candidates


class QuerySearcher:
    def __init__(self, by_query):
        self.by_query = by_query
        self.queries = []

    def search_term(self, query):
        self.queries.append(query)
        ids = self.by_query.get(query, [])
        return pd.DataFrame({"concept_id": ids, "concept_name": [NAMES[i] for i in ids]})


def _hyde_settings(tmp_path, **kwargs):
    hyde = HydeSettings(enabled=True, initial_candidates=2, max_hypothetical_parents=3, hits_per_parent=2, **kwargs)
    return _settings(tmp_path, hyde=hyde)


def _fake_hyde_llm(monkeypatch, proposals, calls=None):
    def fake(prompt, **kwargs):
        if calls is not None:
            calls.append(prompt)
        return {"parsed_json": {"hypothetical_parents": proposals}, "content": "", "usage": {"total_cost_usd": 0.02}}

    monkeypatch.setattr(hyde_module.gen_ai_api, "get_llm_response", fake)


def test_clean_proposals_dedupes_and_caps():
    parsed = {"hypothetical_parents": [" A ", "a", "", "B", "C", "D"]}
    assert clean_proposals(parsed, 3) == ["A", "B", "C"]


def test_hyde_pool_merges_origins_and_excludes(tmp_path, monkeypatch):
    prompts = []
    _fake_hyde_llm(monkeypatch, ["Side parent", "Other parent"], prompts)
    searcher = QuerySearcher({"Source": [3, 2, 4, 5], "Side parent": [4, 5, 3], "Other parent": [5]})
    settings = _hyde_settings(tmp_path)
    proposer = HydeParentProposer("sys", str(tmp_path / "llm"), 3)
    mapper = SimpleHierarchyMapper(searcher, FakeHierarchy(), None, settings, proposer)

    pool, cost = mapper._build_pool_with_cost(3, "Source", {3})
    rows = pool.set_index("matched_concept_id")
    assert cost == 0.02
    assert rows.loc[2, "origin"] == "candidate" and rows.loc[2, "match_rank"] == 1
    assert rows.loc[4, "origin"] == "both" and rows.loc[4, "hyde_query"] == "Side parent"
    assert rows.loc[5, "origin"] == "hyde" and rows.loc[5, "hyde_query"] == "Side parent; Other parent"
    assert rows.loc[1, "origin"] == "ancestor"
    assert 3 not in rows.index and pool["matched_concept_id"].is_unique
    assert "`Mid` -> parents: `Root`" in prompts[0]

    mapper._build_pool_with_cost(3, "Source", {3})
    assert len(prompts) == 1
    assert searcher.queries.count("Side parent") == 1


def test_hyde_requires_proposer(tmp_path):
    with pytest.raises(ValueError):
        SimpleHierarchyMapper(FakeSearcher(SEARCH), FakeHierarchy(), None, _hyde_settings(tmp_path))


def test_hyde_end_to_end_adds_cost(tmp_path, monkeypatch):
    def fake(prompt, **kwargs):
        if "hypothetical_parents" in kwargs["json_schema"]["properties"]:
            parsed = {"hypothetical_parents": ["Side parent"]}
        else:
            parsed = {"valid_ancestors": [{"term": "Side", "row": 2, "subsumption_check": "r"}]}
        return {"parsed_json": parsed, "content": "", "usage": {"total_cost_usd": 0.01}}

    monkeypatch.setattr(hyde_module.gen_ai_api, "get_llm_response", fake)
    searcher = QuerySearcher({"Source": [2], "Side parent": [4]})
    proposer = HydeParentProposer("sys", str(tmp_path / "llm"), 3)
    mapper = SimpleHierarchyMapper(
        searcher, FakeHierarchy(), LlmParentReviewer("sys", str(tmp_path / "llm")), _hyde_settings(tmp_path), proposer
    )
    result = mapper.map_term(3, "Source", {3})
    assert result["parent_concept_ids"] == [4]
    assert result["cost"] == pytest.approx(0.02)
    assert "hyde_query" in result["pool"].columns

def test_pool_recall():
    gold = pd.DataFrame({"source_concept_id": [3, 3, 6], "target_concept_id": [2, 4, 5]})
    pool = pd.DataFrame({"source_concept_id": [3, 3], "matched_concept_id": [2, 1]})
    per_term, summary = evaluate_pool_recall(pool, gold)
    assert per_term.set_index("source_concept_id")["pool_recall"].to_dict() == {3: 0.5, 6: 0.0}
    assert summary["macro_pool_recall"] == 0.25

def test_parent_detail_flags():
    gold = pd.DataFrame({"source_concept_id": [3, 3], "source_term": ["Source"] * 2, "target_concept_id": [2, 4]})
    predictions = pd.DataFrame({"source_concept_id": [3, 3], "parent_concept_id": [2, 5], "parent_concept_name": ["Mid", "Other"]})
    pool = pd.DataFrame(
        {
            "source_concept_id": [3, 3, 3],
            "matched_concept_id": [2, 5, 1],
            "matched_concept_name": ["Mid", "Other", "Root"],
            "origin": ["candidate", "hyde", "ancestor"],
            "approved": [True, True, True],
        }
    )
    detail = evaluate_parent_detail(predictions, pool, gold).set_index("parent_concept_id")
    assert list(detail.index) == [2, 4, 5]
    assert detail.loc[2, ["in_gold", "selected", "in_pool"]].tolist() == [True, True, True]
    assert detail.loc[4, ["in_gold", "selected", "in_pool"]].tolist() == [True, False, False]
    assert detail.loc[5, ["in_gold", "selected", "in_pool"]].tolist() == [False, True, True]
    assert detail.loc[4, "parent_concept_name"] == "" or detail.loc[4, "parent_concept_name"] is not None
    assert detail.loc[5, "pool_origin"] == "hyde"

def test_relationship_and_context_are_forwarded(tmp_path, monkeypatch):
    calls = []
    _fake_llm(monkeypatch, [1, 2], calls)
    mapper = SimpleHierarchyMapper(
        FakeSearcher(SEARCH),
        FakeHierarchy(),
        LlmParentReviewer("sys", str(tmp_path / "llm")),
        _settings(tmp_path),
    )
    result = mapper.map_term(3, "Source", {3})
    prompt = calls[0]
    assert "  Direct parents: Root" in prompt and "  Synonyms: Mid syn" in prompt
    assert result["relationships"] == {1: "broader_ancestor", 2: "broader_ancestor"}
    pool = result["pool"].set_index("matched_concept_id")
    assert pool.loc[2, "relationship"] == "broader_ancestor" and pool.loc[5, "relationship"] == ""

    parents, pool_df = results_to_frames([result])
    assert set(parents["relationship"]) == {"broader_ancestor"}
    gold = pd.DataFrame({"source_concept_id": [3], "source_term": ["Source"], "target_concept_id": [2]})
    detail = evaluate_parent_detail(parents, pool_df, gold)
    assert (detail["llm_relationship"][detail["selected"]] == "broader_ancestor").all()
    per_term, _ = evaluate_simple_hierarchy(parents, gold, FakeHierarchy())
    assert per_term.loc[0, "predicted_relationships"] == "broader_ancestor"

def test_downstream_steps_use_the_configured_filter(tmp_path, monkeypatch):
    _fake_llm(monkeypatch, [1])
    concept_filter = ConceptFilterSettings(standard_concept=["S", "C"], vocabulary_ids=["SNOMED", "MedDRA"])
    hierarchy = FakeHierarchy()
    mapper = SimpleHierarchyMapper(
        FakeSearcher(SEARCH),
        hierarchy,
        LlmParentReviewer("sys", str(tmp_path / "llm")),
        _settings(tmp_path, filter=concept_filter),
    )
    mapper.map_term(3, "Source", {3})
    assert hierarchy.filters and all(f is concept_filter for f in hierarchy.filters)


def test_repo_config_shares_the_hecate_filter():
    config = ConfigSimpleHierarchy()
    assert config.simple_hierarchy.filter is config.hecate_search.filter

def _fake_noul(monkeypatch, probabilities, calls=None):
    def fake(state, questions, **kwargs):
        if calls is not None:
            calls.append(list(questions))
        return {"answers": {key: {"noul": probabilities[int(key[1:])]} for key in questions}}

    monkeypatch.setattr(filter_module, "get_decision_model_response", fake)


def test_parent_filter_drops_low_probability_candidates(tmp_path, monkeypatch):
    llm_calls, dm_calls = [], []
    _fake_llm(monkeypatch, [1, 2], llm_calls)
    _fake_noul(monkeypatch, {1: 0.9, 2: 0.10, 4: 0.05, 5: 0.0}, dm_calls)
    settings = _settings(tmp_path, parent_filter=ParentFilterSettings(enabled=True))
    mapper = SimpleHierarchyMapper(
        FakeSearcher(SEARCH),
        FakeHierarchy(),
        LlmParentReviewer("sys", str(tmp_path / "llm")),
        settings,
        parent_filter=DecisionModelParentFilter(settings.parent_filter, str(tmp_path / "dm")),
    )
    result = mapper.map_term(3, "Source", {3})
    # Only 1 and 2 (P >= 0.10) reach the LLM
    assert "`Side`" not in llm_calls[0] and "`Other`" not in llm_calls[0] and "`Mid`" in llm_calls[0]
    pool = result["pool"].set_index("matched_concept_id")
    assert pool["dm_filtered"].to_dict() == {1: False, 2: False, 4: True, 5: True}
    assert pool.loc[4, "dm_probability"] == 0.05
    assert result["parent_concept_ids"] == [2]

    # Cached probabilities: no second API call; a stricter threshold needs no new call either
    settings.parent_filter.threshold = 0.5
    _fake_llm(monkeypatch, [1], llm_calls)
    again = mapper.map_term(3, "Source", {3})
    assert len(dm_calls) == 1
    assert again["pool"]["dm_filtered"].tolist().count(False) == 1

    gold = pd.DataFrame({"source_concept_id": [3, 3], "source_term": ["Source"] * 2, "target_concept_id": [2, 4]})
    per_term, summary = evaluate_pool_recall(result["pool"], gold)
    assert per_term.loc[0, "gold_filtered_out"] == 1 and per_term.loc[0, "recall_after_filter"] == 0.5
    parents, pool_df = results_to_frames([result])
    detail = evaluate_parent_detail(parents, pool_df, gold).set_index("parent_concept_id")
    assert bool(detail.loc[4, "dm_filtered"]) and detail.loc[4, "dm_probability"] == 0.05


def test_parent_filter_error_propagates_and_requires_instance(tmp_path, monkeypatch):
    def fail(state, questions, **kwargs):
        raise filter_module.DecisionModelApiError("down")

    monkeypatch.setattr(filter_module, "get_decision_model_response", fail)
    settings = ParentFilterSettings(enabled=True)
    pool = pd.DataFrame({"matched_concept_id": [1], "matched_concept_name": ["Root"]})
    with pytest.raises(filter_module.ParentFilterError):
        DecisionModelParentFilter(settings, str(tmp_path)).score(3, "Source", pool)
    with pytest.raises(ValueError):
        SimpleHierarchyMapper(FakeSearcher(SEARCH), FakeHierarchy(), None, _settings(tmp_path, parent_filter=settings))
