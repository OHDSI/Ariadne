import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ariadne.evaluation import stated_parent_evaluator as evaluator
from ariadne.hierarchy import llm_parent_selector as lps
from ariadne.hierarchy.llm_parent_selector import (
    CandidateConcept,
    CandidateVocabulary,
    build_candidate_pool,
    format_parent_prompt,
    parse_parent_response,
    reduce_parents,
)
from ariadne.hierarchy.parent_selector import Neighbour, PrimitiveConcept
from ariadne.utils.settings import HierarchySettings, LlmParentSelectionConfig, build_dataclass

# Toy vocabulary below the root (1 Clinical finding); P = primitive, D = fully defined:
#
#   2 Disease (P)
#   ├── 3 Disorder of larynx (P)
#   │   └── 10 Laryngitis (D)
#   │       ├── 101 Acute laryngitis (D)      neighbour
#   │       └── 102 Chronic laryngitis (D)    neighbour
#   └── 4 Neoplastic disease (P)
#       └── 103 Laryngeal tumour (D)          neighbour
ROOT, DISEASE, LARYNX, NEOPLASM, LARYNGITIS = 1, 2, 3, 4, 10


def concept(cid: int, name: str, depth: int, primitive: bool) -> CandidateConcept:
    return CandidateConcept(cid, f"sct{cid}", name, depth, primitive)


CONCEPTS = {
    DISEASE: concept(DISEASE, "Disease", 1, True),
    LARYNX: concept(LARYNX, "Disorder of larynx", 2, True),
    NEOPLASM: concept(NEOPLASM, "Neoplastic disease", 2, True),
    LARYNGITIS: concept(LARYNGITIS, "Laryngitis", 3, False),
    101: concept(101, "Acute laryngitis", 4, False),
    102: concept(102, "Chronic laryngitis", 4, False),
    103: concept(103, "Laryngeal tumour", 3, False),
}
ANCESTORS = {
    DISEASE: {},
    LARYNX: {DISEASE: 1},
    NEOPLASM: {DISEASE: 1},
    LARYNGITIS: {LARYNX: 1, DISEASE: 2},
    101: {LARYNGITIS: 1, LARYNX: 2, DISEASE: 3},
    102: {LARYNGITIS: 1, LARYNX: 2, DISEASE: 3},
    103: {NEOPLASM: 1, DISEASE: 2},
}


@pytest.fixture
def vocab() -> CandidateVocabulary:
    return CandidateVocabulary(dict(CONCEPTS), {k: dict(v) for k, v in ANCESTORS.items()})


def nb(cid: int, similarity: float = 0.9) -> Neighbour:
    return Neighbour(cid, f"c{cid}", similarity)


def make_settings(**overrides) -> LlmParentSelectionConfig:
    values = {
        "num_neighbours": 3,
        "candidate_pool_size": 10,
        "neighbour_cache_file": "",
        "responses_folder": "",
        "system_prompt": "pick parents",
        "max_workers": 1,
    }
    values.update(overrides)
    return LlmParentSelectionConfig(**values)


def ids(concepts) -> list[int]:
    return [c.concept_id for c in concepts]


# ── candidate pool ──────────────────────────────────────────────────────────


def test_pool_any_scope_respects_levels_and_orders_nearest_first(vocab):
    pool = build_candidate_pool([nb(101, 0.9), nb(103, 0.8)], vocab, make_settings(parent_scope="any", ancestor_levels=2))
    # Level 0 (neighbours by similarity), then level 1, then level 2. DISEASE is 3 levels above 101.
    assert ids(pool) == [101, 103, LARYNGITIS, NEOPLASM, LARYNX, DISEASE]


def test_pool_ancestor_levels_zero_keeps_only_neighbours(vocab):
    pool = build_candidate_pool([nb(101), nb(103)], vocab, make_settings(parent_scope="any", ancestor_levels=0))
    assert set(ids(pool)) == {101, 103}


def test_pool_primitive_scope_drops_fully_defined(vocab):
    pool = build_candidate_pool([nb(101, 0.9), nb(103, 0.8)], vocab, make_settings(parent_scope="primitive", ancestor_levels=2))
    assert ids(pool) == [NEOPLASM, LARYNX, DISEASE]


def test_pool_cap_and_unknown_neighbours(vocab):
    settings = make_settings(parent_scope="any", ancestor_levels=3, max_candidates=2)
    assert ids(build_candidate_pool([nb(999), nb(101, 0.7), nb(102, 0.8)], vocab, settings)) == [102, 101]
    assert build_candidate_pool([nb(999)], vocab, settings) == []


# ── prompt, parsing, reduction ──────────────────────────────────────────────


def test_prompt_lists_most_specific_broader_candidates(vocab):
    candidates = [CONCEPTS[c] for c in (101, LARYNGITIS, DISEASE)]
    payload = json.loads(format_parent_prompt("Viral laryngitis", candidates, vocab))
    assert payload["source_term"] == "Viral laryngitis"
    broader = {c["concept_id"]: c["broader_candidates"] for c in payload["candidates"]}
    assert broader == {101: [LARYNGITIS], LARYNGITIS: [DISEASE], DISEASE: []}

    plain = json.loads(format_parent_prompt("x", candidates, vocab, include_pool_parents=False))
    assert "broader_candidates" not in plain["candidates"][0]


def test_parse_response_drops_non_candidates_and_handles_fences():
    content = '```json\n{"parents": [{"concept_id": "3", "rationale": "site"}, {"concept_id": 77}, {"x": 1}, 2]}\n```'
    assert parse_parent_response(content, {2, 3}) == {3: "site", 2: ""}
    assert parse_parent_response('{"parents": []}', {2}) == {}
    with pytest.raises(ValueError):
        parse_parent_response("not json", {2})
    with pytest.raises(ValueError):
        parse_parent_response('{"parents": 3}', {2})


def test_reduce_parents_drops_ancestors_of_other_picks(vocab):
    assert ids(reduce_parents({DISEASE, LARYNX, LARYNGITIS, NEOPLASM}, vocab)) == [LARYNGITIS, NEOPLASM]
    assert ids(reduce_parents({DISEASE, LARYNX, LARYNGITIS, NEOPLASM}, vocab, max_parents=1)) == [LARYNGITIS]
    assert reduce_parents(set(), vocab) == []


# ── LLM call, cache and full map ────────────────────────────────────────────


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []
    answer = {"content": json.dumps({"parents": [{"concept_id": LARYNGITIS, "rationale": "is laryngitis"},
                                                  {"concept_id": DISEASE, "rationale": "is a disease"}]})}

    def fake(prompt, system_prompt=None, **kwargs):
        calls.append((prompt, system_prompt))
        return {**answer, "usage": {"total_cost_usd": 0.01}}

    monkeypatch.setattr(lps, "get_llm_response", fake)
    return calls


def test_query_llm_caches_until_prompt_changes(fake_llm, tmp_path: Path):
    settings = make_settings(responses_folder=str(tmp_path))
    assert lps.query_llm("ICD10:J04", "prompt", settings)[1] == pytest.approx(0.01)
    assert lps.query_llm("ICD10:J04", "prompt", settings)[1] == 0.0
    assert len(fake_llm) == 1
    assert (tmp_path / "response_ICD10_J04.json").exists()

    lps.query_llm("ICD10:J04", "other prompt", settings)
    assert len(fake_llm) == 2


def test_query_llm_raises_on_empty_content(monkeypatch):
    monkeypatch.setattr(lps, "get_llm_response", lambda *a, **k: {"content": None, "usage": {}})
    with pytest.raises(ValueError):
        lps.query_llm(1, "p", make_settings())


@pytest.fixture
def patched_vocab(monkeypatch, vocab):
    calls = {}

    def fake_filter(entries, neighbours, conn, schema, settings):
        return {key: neighbours.get(term, []) for key, term in entries}

    def fake_vocabulary(neighbour_ids, conn, schema, settings):
        calls["neighbour_ids"] = set(neighbour_ids)
        return vocab

    monkeypatch.setattr(lps, "filter_neighbours", fake_filter)
    monkeypatch.setattr(lps, "fetch_candidate_vocabulary", fake_vocabulary)
    monkeypatch.setattr(
        lps, "fetch_root_concept", lambda conn, schema, settings: PrimitiveConcept(ROOT, "404684003", "Clinical finding", 0)
    )
    return calls


def test_build_map_selects_most_specific_and_falls_back(fake_llm, patched_vocab):
    raw_results = [
        {"source_concept_id": 500, "source_term": "Viral laryngitis"},
        {"source_concept_id": None, "source_key": "ICD10:X1", "source_term": "orphan"},
    ]
    neighbours = {"Viral laryngitis": [nb(101), nb(102)], "orphan": []}

    stated, details = lps.build_llm_parents_map(
        raw_results, None, "vocab", make_settings(parent_scope="any", ancestor_levels=3), neighbours=neighbours
    )

    assert stated == {500: ["sct10"], "ICD10:X1": ["404684003"]}
    assert len(fake_llm) == 1  # no LLM call without candidates
    rows = details.set_index("source_concept_id")
    assert rows.loc[500, "llm_rationale"] == "is laryngitis"
    assert rows.loc[500, "num_llm_selected"] == 2
    assert not rows.loc[500, "is_fallback"]
    assert rows.loc["ICD10:X1", "is_fallback"]


def test_build_map_malformed_response_falls_back(monkeypatch, patched_vocab):
    monkeypatch.setattr(lps, "get_llm_response", lambda *a, **k: {"content": "nope", "usage": {}})
    stated, details = lps.build_llm_parents_map(
        [{"source_concept_id": 500, "source_term": "t"}], None, "vocab", make_settings(parent_scope="any"),
        neighbours={"t": [nb(101)]},
    )
    assert stated == {500: ["404684003"]}
    assert details.loc[0, "error"]


def test_build_map_requires_system_prompt(patched_vocab):
    with pytest.raises(ValueError):
        lps.build_llm_parents_map([], None, "vocab", make_settings(system_prompt=""), neighbours={})


# ── evaluation with direct parents ──────────────────────────────────────────


def test_evaluate_direct_reference_by_default_for_any_scope(monkeypatch, vocab):
    def fake_direct(concept_ids, conn, schema, settings):
        return vocab, {101: [CONCEPTS[LARYNGITIS]], 103: [CONCEPTS[NEOPLASM]]}

    monkeypatch.setattr(evaluator, "fetch_direct_parents", fake_direct)
    details = pd.DataFrame(
        [
            {"source_concept_id": 101, "source_term": "a", "parent_concept_id": LARYNGITIS, "parent_concept_name": "L"},
            {"source_concept_id": 103, "source_term": "b", "parent_concept_id": LARYNX, "parent_concept_name": "X"},
        ]
    )

    result = evaluator.evaluate_stated_parents(details, None, "vocab", make_settings(parent_scope="any"))

    assert result.set_index("source_concept_id")["outcome"].to_dict() == {101: "exact", 103: "wrong"}
    with pytest.raises(ValueError):
        evaluator.evaluate_stated_parents(details, None, "vocab", make_settings(), reference="bogus")


# ── settings ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_neighbours": 0},
        {"num_neighbours": 20, "candidate_pool_size": 10},
        {"ancestor_levels": -1},
        {"parent_scope": "all"},
        {"max_candidates": 0},
        {"max_parents": 0},
    ],
)
def test_llm_parent_selection_config_validation(overrides):
    with pytest.raises(ValueError):
        make_settings(**overrides)


def test_repo_config_llm_parent_selection_block_loads():
    config_path = Path(__file__).resolve().parents[1] / "config_condition_mapping.yaml"
    hierarchy = build_dataclass(HierarchySettings, yaml.safe_load(config_path.read_text())["hierarchy"])

    settings = hierarchy.llm_parent_selection
    assert settings.parent_scope == "primitive"
    assert settings.ancestor_levels == 2
    assert settings.max_parents is None
    assert "parents" in settings.system_prompt
    assert Path(settings.responses_folder).is_absolute()
    # Shares the neighbour cache with the consensus selector.
    assert settings.neighbour_cache_file == hierarchy.parent_selection.neighbour_cache_file
    assert settings.candidate_pool_size == hierarchy.parent_selection.candidate_pool_size
