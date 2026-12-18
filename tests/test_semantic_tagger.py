import json

import pytest

from ariadne.hierarchy import semantic_tagger as st
from ariadne.hierarchy.parent_selector import Neighbour
from ariadne.utils.settings import HierarchySettings, ParentSelectionConfig, PromptsConfig

INFO = {
    1: st.ConceptInfo(1, "1001", "Diabetes mellitus", "disorder"),
    2: st.ConceptInfo(2, "1002", "Family history of diabetes mellitus", "situation"),
}


def test_tag_prompt_lists_the_five_nearest_neighbours_with_their_tags():
    neighbours = [Neighbour(2, "Family history of diabetes mellitus", 0.91234), Neighbour(1, "Diabetes mellitus", 0.8),
                  Neighbour(3, "Unknown", 0.7)] + [Neighbour(9, "extra", 0.1)] * 3

    prompt = st.build_tag_prompt("FH: diabetes", neighbours, INFO)

    assert prompt == (
        "Term: FH: diabetes\n\n"
        "Most similar existing SNOMED CT concepts (semantic tag, similarity). Use them as evidence only: "
        "a similar concept can have a different tag, and context words in the term decide 'situation'.\n"
        "- Family history of diabetes mellitus (situation, 0.912)\n"
        "- Diabetes mellitus (disorder, 0.8)\n"
        "- Unknown (other, 0.7)\n"
        "- extra (other, 0.1)\n"
        "- extra (other, 0.1)"
    )
    assert st.build_tag_prompt("Headache", [], INFO) == "Term: Headache"


@pytest.mark.parametrize(
    "content, expected",
    [
        ('```json\n{"semantic_tag": "Situation", "reason": "family history"}\n```', ("situation", "family history")),
        ('{"semantic_tag": "procedure", "reason": "x"}', ("", "x")),
    ],
)
def test_parse_tag_response(content, expected):
    assert st.parse_tag_response(content) == expected


def test_valid_tags_are_cached_and_failures_retried(monkeypatch, tmp_path):
    settings = HierarchySettings(
        parent_selection=ParentSelectionConfig(
            num_neighbours=3, candidate_pool_size=10, max_workers=1, neighbour_cache_file="", llm_response_folder="",
            semantic_tag_response_folder=str(tmp_path / "tags"),
        ),
        prompts=PromptsConfig(semantic_tag="tag prompt"),
    )
    monkeypatch.setattr(st, "fetch_concept_info", lambda ids, conn, schema: INFO)
    replies = {"a": '{"semantic_tag": "disorder", "reason": "r"}', "b": '{"semantic_tag": "maybe"}', "c": RuntimeError("HTTP 500")}
    calls = []

    def respond(prompt, system_prompt=None, force_json_object=False):
        term = prompt.splitlines()[0].removeprefix("Term: ")
        calls.append((term, system_prompt, force_json_object))
        if isinstance(replies[term], Exception):
            raise replies[term]
        return {"content": replies[term], "usage": {"input_tokens": 1}}

    monkeypatch.setattr(st, "get_llm_response", respond)
    entries = [(1, "a"), ("ICD10:B", "b"), (3, "c")]
    neighbours = {1: [Neighbour(1, "Diabetes mellitus", 0.9)]}

    first = st.tag_terms(entries, neighbours, None, "vocab", settings)
    second = st.tag_terms(entries, neighbours, None, "vocab", settings)

    assert {k: v["semantic_tag"] for k, v in first.items()} == {1: "disorder", "ICD10:B": "", 3: ""}
    assert second[1] == {"semantic_tag": "disorder", "semantic_tag_reason": "r", "cached": True}
    assert sorted(term for term, _, _ in calls) == ["a", "b", "b", "c", "c"]
    assert all(system == "tag prompt" and forced for _, system, forced in calls)
    assert json.loads((tmp_path / "tags" / "1.json").read_text())["content"] == replies["a"]
