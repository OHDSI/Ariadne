from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import BY_SITE, CF, DISEASE, LARYNX, NEOPLASM, make_parent_ancestry

from ariadne.evaluation import stated_parent_evaluator as evaluator
from ariadne.hierarchy import parent_selector as ps
from ariadne.hierarchy.parent_selector import (
    Neighbour,
    PrimitiveAncestry,
    PrimitiveConcept,
    proximal_primitive_parents,
    rank_parent_candidates,
)
from ariadne.hierarchy.semantic_tagger import ConceptInfo
from ariadne.utils.settings import HierarchySettings, ParentSelectionConfig, build_dataclass


@pytest.fixture
def ancestry() -> PrimitiveAncestry:
    return make_parent_ancestry()


def nb(concept_id: int, similarity: float = 0.9) -> Neighbour:
    return Neighbour(concept_id, f"c{concept_id}", similarity)


def make_settings(**overrides) -> ParentSelectionConfig:
    values = {"num_neighbours": 3, "candidate_pool_size": 10, "neighbour_cache_file": "", "llm_response_folder": "",
              "semantic_tag_response_folder": ""}
    values.update(overrides)
    return ParentSelectionConfig(**values)


# ── candidates ──────────────────────────────────────────────────────────────


def test_proximal_primitive_parents(ancestry):
    assert [c.concept_id for c in proximal_primitive_parents(101, ancestry)] == [LARYNX]
    assert proximal_primitive_parents(CF, ancestry) == []


def test_candidates_are_proximal_parents_ranked_by_supporters_then_depth(ancestry):
    neighbours = [nb(104, 0.95), nb(103, 0.9), nb(102, 0.8), nb(101, 0.7)]

    rows = rank_parent_candidates(neighbours, ancestry)

    assert [r["candidate_concept_id"] for r in rows] == [LARYNX, NEOPLASM, BY_SITE]
    assert [r["support_rank"] for r in rows] == [1, 2, 3]
    larynx = rows[0]
    assert larynx["n_supporting_neighbours"] == 2
    assert larynx["supporting_neighbours"] == ["c101", "c102"]
    assert larynx["support"] == pytest.approx(1.5 / 3.35)


def test_primitive_neighbour_proposes_its_parent_not_itself(ancestry):
    assert [r["candidate_concept_id"] for r in rank_parent_candidates([nb(LARYNX)], ancestry)] == [DISEASE]


def test_neighbours_outside_the_allowed_set_give_no_candidates(ancestry):
    assert rank_parent_candidates([], ancestry) == []
    assert rank_parent_candidates([nb(999)], ancestry) == []


# ── usable neighbours ───────────────────────────────────────────────────────


def test_usable_neighbours_drop_source_and_descendants_and_keep_top_n(monkeypatch):
    calls = {}

    def fake_descendants(ancestor_ids, candidate_ids, conn, schema):
        calls["descendants"] = (sorted(ancestor_ids), sorted(candidate_ids))
        return {500: {500, 501}}

    monkeypatch.setattr(ps, "fetch_descendants", fake_descendants)
    entries = [(500, "larynx thing"), (600, "orphan"), ("ICD10:X1", "new term")]
    neighbours = {
        # Self (500) and a descendant (501) would leak the answer.
        "larynx thing": [nb(500, 1.0), nb(501, 0.95), nb(101), nb(102, 0.3), nb(103)],
        "new term": [nb(500), nb(104)],
    }

    usable = ps.usable_neighbours(entries, neighbours, None, "vocab", make_settings(num_neighbours=2))

    assert [n.concept_id for n in usable[500]] == [101, 102]
    assert usable[600] == []
    # Only integer keys are OMOP concepts that can leak.
    assert [n.concept_id for n in usable["ICD10:X1"]] == [500, 104]
    assert calls["descendants"] == ([500, 600], [101, 102, 103, 104, 500, 501])


def test_usable_neighbours_without_leakage_guard_keep_source(monkeypatch):
    monkeypatch.setattr(ps, "fetch_descendants", lambda *args: pytest.fail("no exclusion expected"))

    usable = ps.usable_neighbours(
        [(101, "t")], {"t": [nb(101), nb(102)]}, None, "vocab", make_settings(exclude_source_descendants=False)
    )

    assert [n.concept_id for n in usable[101]] == [101, 102]


# ── neighbour retrieval and cache ───────────────────────────────────────────


class FakeSearcher:
    calls: list[str] = []

    def __init__(self, settings):
        self.settings = settings

    def search_term(self, term):
        FakeSearcher.calls.append(term)
        return pd.DataFrame({"concept_id": [101], "concept_name": ["c101"], "score": [0.25]})

    def get_total_cost(self):
        return 0.0

    def close(self):
        pass


def test_retrieve_neighbours_uses_cache(monkeypatch, tmp_path: Path):
    FakeSearcher.calls = []
    monkeypatch.setattr(ps, "PgvectorConceptSearcher", FakeSearcher)
    settings = make_settings(neighbour_cache_file=str(tmp_path / "cache.json"), max_workers=2)

    first = ps.retrieve_neighbours(["a", "b", "a"], settings)
    second = ps.retrieve_neighbours(["a", "b"], settings)

    assert sorted(FakeSearcher.calls) == ["a", "b"]
    assert first["a"] == second["a"] == [Neighbour(101, "c101", 0.75)]


def test_neighbour_cache_ignored_when_pool_size_changes(monkeypatch, tmp_path: Path):
    FakeSearcher.calls = []
    monkeypatch.setattr(ps, "PgvectorConceptSearcher", FakeSearcher)
    cache_file = str(tmp_path / "cache.json")

    ps.retrieve_neighbours(["a"], make_settings(neighbour_cache_file=cache_file, candidate_pool_size=10))
    ps.retrieve_neighbours(["a"], make_settings(neighbour_cache_file=cache_file, candidate_pool_size=20))

    assert FakeSearcher.calls == ["a", "a"]


# ── evaluation ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "predicted, expected, outcome",
    [
        ({LARYNX}, {LARYNX}, "exact"),
        ({LARYNX, DISEASE}, {LARYNX}, "partial"),
        ({DISEASE}, {LARYNX}, "too_general"),
        ({CF}, {LARYNX}, "too_general"),
        ({NEOPLASM}, {LARYNX}, "wrong"),
        ({LARYNX, BY_SITE}, {LARYNX}, "wrong"),
        ({CF}, set(), "no_reference"),
    ],
)
def test_classify_parents(ancestry, predicted, expected, outcome):
    assert evaluator.classify_parents(predicted, expected, ancestry) == outcome


def test_evaluate_stated_parents(monkeypatch, ancestry):
    situation = 9
    situation_ancestry = PrimitiveAncestry(
        concepts={situation: PrimitiveConcept(situation, "243796009", "Situation with explicit context", 0)},
        ancestors={900: {situation}, situation: set()},
    )
    monkeypatch.setattr(
        evaluator,
        "fetch_primitive_ancestry",
        lambda ids_, conn, schema, settings: situation_ancestry if settings.root_concept_id == situation else ancestry,
    )
    monkeypatch.setattr(evaluator, "fetch_concept_info", lambda ids_, conn, schema: {
        101: ConceptInfo(101, "c101", "a", "disorder"),
        900: ConceptInfo(900, "c900", "e", "situation"),
    })
    selections = pd.DataFrame(
        [
            {"source_concept_id": 101, "source_term": "a", "selected_parent_concept_ids": f"{LARYNX}",
             "selected_parent_concept_names": "L", "semantic_tag": "disorder"},
            {"source_concept_id": 103, "source_term": "b", "selected_parent_concept_ids": f"{CF}",
             "selected_parent_concept_names": "CF", "semantic_tag": "finding"},
            {"source_concept_id": 104, "source_term": "c", "selected_parent_concept_ids": "",
             "selected_parent_concept_names": "", "semantic_tag": ""},
            {"source_concept_id": None, "source_term": "d", "selected_parent_concept_ids": f"{LARYNX}",
             "selected_parent_concept_names": "L", "semantic_tag": "disorder"},
            {"source_concept_id": 900, "source_term": "e", "selected_parent_concept_ids": f"{situation}",
             "selected_parent_concept_names": "Situation with explicit context", "semantic_tag": "situation"},
        ]
    ).astype({"source_concept_id": "Int64"})

    result = evaluator.evaluate_stated_parents(selections, None, "vocab", make_settings(situation_root_concept_id=situation))

    assert result["outcome"].tolist() == ["exact", "too_general", "no_selection", "no_reference", "exact"]
    assert result.loc[1, "reference_parents"] == "Neoplastic disease"
    assert result.loc[1, "reference_parent_ids"] == str(NEOPLASM)
    assert result.loc[4, "reference_parents"] == "Situation with explicit context"
    assert result["reference_semantic_tag"].tolist() == ["disorder", "", "", "", "situation"]
    assert result["semantic_tag"].tolist() == ["disorder", "finding", "", "disorder", "situation"]


# ── settings ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_neighbours": 0},
        {"num_neighbours": 20, "candidate_pool_size": 10},
        {"max_parents": 0},
    ],
)
def test_parent_selection_config_validation(overrides):
    with pytest.raises(ValueError):
        make_settings(**overrides)


def test_repo_config_parent_selection_block_loads():
    config_path = Path(__file__).resolve().parents[1] / "config_condition_mapping.yaml"
    hierarchy = build_dataclass(HierarchySettings, yaml.safe_load(config_path.read_text())["hierarchy"])

    settings = hierarchy.parent_selection
    assert settings.num_neighbours == 25
    assert settings.root_concept_id == 441840
    assert settings.primitive_status_concept_id == 40642538
    assert Path(settings.neighbour_cache_file).is_absolute()
    assert Path(settings.llm_response_folder).is_absolute()
    assert Path(settings.semantic_tag_response_folder).is_absolute()
    assert (settings.disease_concept_id, settings.situation_root_concept_id) == (4274025, 4086921)
    assert "selected_parent_concept_ids" in hierarchy.prompts.parent_selection
    assert '"semantic_tag"' in hierarchy.prompts.semantic_tag
