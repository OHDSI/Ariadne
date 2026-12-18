import json
from dataclasses import replace

import pytest

from conftest import BY_SITE, CF, DISEASE, LARYNX, NEOPLASM, make_parent_ancestry

from ariadne.hierarchy import llm_parent_selector as lps
from ariadne.hierarchy.parent_selector import Neighbour
from ariadne.hierarchy.semantic_tagger import ConceptInfo
from ariadne.utils.settings import HierarchySettings, ParentSelectionConfig, PromptsConfig

SITUATION = 9
CONTEXT = {"finding_context": [{"concept_id": "410515003", "concept_name": "Known present"}]}
RESULTS = [
    {"source_concept_id": 500, "source_term": "larynx thing", "source_concept_code": "S500"},
    {"source_concept_id": 500, "source_term": "larynx thing", "source_concept_code": "S500"},
    {"source_concept_id": 600, "source_term": "orphan", "source_concept_code": "S600"},
    {"source_concept_id": None, "source_key": "ICD10:X1", "source_term": "new term", "source_concept_code": "X1"},
]
NEIGHBOURS = {
    "larynx thing": [Neighbour(101, "c101", 0.9), Neighbour(102, "c102", 0.8), Neighbour(103, "c103", 0.7)],
    "orphan": [],
    "new term": [Neighbour(104, "c104", 0.9)],
    # A primitive neighbour proposes its parent, the root: candidates are Clinical finding and Finding by site.
    "site thing": [Neighbour(BY_SITE, "c5", 0.9), Neighbour(104, "c104", 0.8)],
}
USAGE = {"input_tokens": 10, "output_tokens": 5, "reasoning_tokens": 0, "total_cost_usd": 0.5, "model_used": "m"}


def answer(*ids) -> str:
    return "```json\n" + json.dumps({"selected_parent_concept_ids": list(ids), "reasoning": "r"}) + "\n```"


@pytest.fixture
def settings(tmp_path) -> HierarchySettings:
    return HierarchySettings(
        parent_selection=ParentSelectionConfig(
            num_neighbours=3,
            candidate_pool_size=10,
            max_workers=1,
            root_concept_id=CF,
            neighbour_cache_file="",
            llm_response_folder=str(tmp_path / "responses"),
            semantic_tag_response_folder=str(tmp_path / "tags"),
            disease_concept_id=DISEASE,
            situation_root_concept_id=SITUATION,
        ),
        prompts=PromptsConfig(parent_selection="system prompt", semantic_tag="tag prompt"),
    )


@pytest.fixture
def vocab(monkeypatch) -> dict:
    """Patch the vocabulary lookups; returns ``{source_key: semantic_tag}`` used by the fake tagger."""
    tags: dict = {}
    monkeypatch.setattr(lps, "retrieve_neighbours", lambda terms, settings: {t: NEIGHBOURS[t] for t in terms})
    monkeypatch.setattr(lps, "usable_neighbours", lambda entries, neighbours, conn, schema, settings: {
        key: list(neighbours[term]) for key, term in entries
    })
    monkeypatch.setattr(lps, "fetch_primitive_ancestry", lambda ids, conn, schema, settings: make_parent_ancestry())
    monkeypatch.setattr(lps, "tag_terms", lambda entries, neighbours, conn, schema, hierarchy_settings: {
        key: {"semantic_tag": tags.get(key, ""), "semantic_tag_reason": "why", "cached": False} for key, _ in entries
    })
    monkeypatch.setattr(lps, "fetch_concept_info", lambda ids, conn, schema: {
        DISEASE: ConceptInfo(DISEASE, "64572001", "Disease", "disorder"),
        SITUATION: ConceptInfo(SITUATION, "243796009", "Situation with explicit context", "situation"),
    })
    return tags


def fake_llm(monkeypatch, replies: dict):
    """Patch get_llm_response; *replies* maps a source term to a reply string or an exception."""
    calls = []

    def respond(user_prompt, system_prompt=None):
        term = user_prompt.splitlines()[0].removeprefix("Source term: ")
        calls.append((term, system_prompt))
        reply = replies[term]
        if isinstance(reply, Exception):
            raise reply
        return {"content": reply, "usage": dict(USAGE)}

    monkeypatch.setattr(lps, "get_llm_response", respond)
    return calls


def test_selects_parents_and_records_why_others_have_none(monkeypatch, vocab, settings):
    calls = fake_llm(monkeypatch, {"larynx thing": answer(LARYNX), "new term": answer(999)})

    stated, selections = lps.select_stated_parents_llm(RESULTS, None, "vocab", settings)

    assert stated == {500: ["1003"]}
    rows = selections.set_index("source_key")
    assert rows["error_type"].to_dict() == {500: "", 600: "no_candidates", "ICD10:X1": "no_valid_ids"}
    assert rows.loc[500, "selected_parent_concept_names"] == "Disorder of larynx"
    assert rows.loc[500, "selection_reasoning"] == "r"
    assert rows.loc[500, "llm_total_cost_usd"] == 0.5
    assert rows.loc["ICD10:X1", "selected_parent_raw"] == "999"
    assert sorted(calls) == [("larynx thing", "system prompt"), ("new term", "system prompt")]


def test_user_prompt_lists_candidates_and_top_consensus(monkeypatch, vocab, settings):
    prompts = []
    monkeypatch.setattr(
        lps, "get_llm_response", lambda user_prompt, system_prompt=None: prompts.append(user_prompt) or
        {"content": answer(LARYNX), "usage": USAGE}
    )

    lps.select_stated_parents_llm(RESULTS[:1], None, "vocab", settings)

    assert prompts == [
        "Source term: larynx thing\n"
        "Source concept code: S500\n"
        f"Top-consensus candidate IDs by neighbour count: {LARYNX}\n"
        "Candidate primitive parents:\n"
        f"- {LARYNX} | 1003 | Disorder of larynx | depth=2 | supporting_neighbours=2 | example_supporters=c101, c102\n"
        f"- {NEOPLASM} | 1004 | Neoplastic disease | depth=2 | supporting_neighbours=1 | example_supporters=c103\n\n"
        "Select 1 or 2 candidate IDs in selected_parent_concept_ids. Reasoning must be concise and evidence-based."
    ]


def test_cached_responses_are_reused_with_their_cost(monkeypatch, vocab, settings):
    fake_llm(monkeypatch, {"larynx thing": answer(LARYNX), "new term": answer(BY_SITE)})
    first_stated, _ = lps.select_stated_parents_llm(RESULTS, None, "vocab", settings)

    calls = fake_llm(monkeypatch, {})
    stated, selections = lps.select_stated_parents_llm(RESULTS, None, "vocab", settings)

    assert calls == []
    assert stated == first_stated == {500: ["1003"], "ICD10:X1": ["1005"]}
    cached = selections[selections["candidate_count"] > 0]
    assert cached["llm_cached"].all()
    assert cached["llm_total_cost_usd"].tolist() == [0.5, 0.5]


def test_failed_calls_and_unparseable_answers_are_retried_next_run(monkeypatch, vocab, settings):
    fake_llm(monkeypatch, {"larynx thing": RuntimeError("HTTP 500"), "new term": "not json"})
    _, selections = lps.select_stated_parents_llm(RESULTS, None, "vocab", settings)

    assert selections.set_index("source_key").loc[[500, "ICD10:X1"], "error_type"].tolist() == [
        "llm_call_error",
        "llm_parse_error",
    ]

    calls = fake_llm(monkeypatch, {"larynx thing": answer(LARYNX), "new term": answer(BY_SITE)})
    stated, _ = lps.select_stated_parents_llm(RESULTS, None, "vocab", settings)

    assert sorted(term for term, _ in calls) == ["larynx thing", "new term"]
    assert stated == {500: ["1003"], "ICD10:X1": ["1005"]}


@pytest.mark.parametrize(
    "parsed, max_selected, expected_ids, expected_methods",
    [
        ({"selected_parent_concept_ids": [LARYNX, "4"]}, 2, [LARYNX, NEOPLASM], ["concept_id", "concept_id"]),
        ({"selected_parent_concept_ids": ["1003"]}, 2, [LARYNX], ["concept_code_from_parent_field"]),
        ({"selected_parent_concept_codes": ["1004"]}, 2, [NEOPLASM], ["concept_code"]),
        ({"parent_concept_id": LARYNX}, 2, [LARYNX], ["concept_id"]),
        ({"selected_parent_concept_ids": [999, None]}, 2, [], []),
        ({"selected_parent_concept_ids": [LARYNX, NEOPLASM, LARYNX]}, 1, [LARYNX], ["concept_id"]),
    ],
)
def test_resolve_selected_parents(parsed, max_selected, expected_ids, expected_methods):
    candidates = [
        {"candidate_concept_id": LARYNX, "candidate_concept_code": "1003"},
        {"candidate_concept_id": NEOPLASM, "candidate_concept_code": "1004"},
    ]

    ids, methods, _ = lps.resolve_selected_parents(parsed, candidates, max_selected)

    assert ids == expected_ids
    assert methods == expected_methods


# ── semantic tag rules ──────────────────────────────────────────────────────


def test_disorder_without_disease_branch_parent_gets_disease_beyond_the_cap(monkeypatch, vocab, settings):
    vocab.update({500: "disorder", "ICD10:X1": "disorder"})
    fake_llm(monkeypatch, {"larynx thing": answer(LARYNX), "new term": answer(BY_SITE)})
    capped = replace(settings, parent_selection=replace(settings.parent_selection, max_parents=1))

    stated, selections = lps.select_stated_parents_llm(RESULTS, None, "vocab", capped)

    # Disorder of larynx is already below Disease; Finding by site is not.
    assert stated == {500: ["1003"], "ICD10:X1": ["1005", "64572001"]}
    rows = selections.set_index("source_key")
    assert rows["disease_added"].to_dict() == {500: False, 600: False, "ICD10:X1": True}
    assert rows.loc["ICD10:X1", "selected_parent_concept_names"] == "Finding by site; Disease"
    assert rows.loc["ICD10:X1", "selection_valid"]


def test_disease_replaces_a_selected_ancestor_and_findings_are_left_alone(monkeypatch, vocab, settings):
    results = [
        {"source_concept_id": 700, "source_term": "site thing", "source_concept_code": "S700"},
        {"source_concept_id": None, "source_key": "ICD10:X1", "source_term": "new term", "source_concept_code": "X1"},
    ]
    vocab.update({700: "disorder", "ICD10:X1": "finding"})
    fake_llm(monkeypatch, {"site thing": answer(CF, BY_SITE), "new term": answer(BY_SITE)})

    stated, _ = lps.select_stated_parents_llm(results, None, "vocab", settings)

    assert stated == {700: ["1005", "64572001"], "ICD10:X1": ["1005"]}


def test_situation_with_context_attributes_gets_the_situation_root_without_a_parent_call(monkeypatch, vocab, settings):
    results = [
        {"source_concept_id": 800, "source_term": "new term", "source_concept_code": "S800", "attributes": CONTEXT},
        {"source_concept_id": 600, "source_term": "orphan", "source_concept_code": "S600", "attributes": CONTEXT},
    ]
    vocab.update({800: "situation", 600: "situation"})
    calls = fake_llm(monkeypatch, {})

    stated, selections = lps.select_stated_parents_llm(results, None, "vocab", settings)

    assert calls == []
    assert stated == {800: ["243796009"], 600: ["243796009"]}
    rows = selections.set_index("source_key")
    assert rows["situation_parent"].all()
    assert (rows["error_type"] == "").all()
    assert not rows["semantic_tag_conflict"].any()


def test_situation_signals_that_disagree_keep_the_llm_parents_and_are_flagged(monkeypatch, vocab, settings):
    results = [
        {"source_concept_id": 500, "source_term": "larynx thing", "source_concept_code": "S500"},
        {"source_concept_id": 800, "source_term": "new term", "source_concept_code": "S800", "attributes": CONTEXT},
    ]
    vocab.update({500: "situation", 800: "disorder"})
    fake_llm(monkeypatch, {"larynx thing": answer(LARYNX), "new term": answer(BY_SITE)})

    stated, selections = lps.select_stated_parents_llm(results, None, "vocab", settings)

    assert stated == {500: ["1003"], 800: ["1005", "64572001"]}
    rows = selections.set_index("source_key")
    assert rows["semantic_tag_conflict"].all()
    assert not rows["situation_parent"].any()
