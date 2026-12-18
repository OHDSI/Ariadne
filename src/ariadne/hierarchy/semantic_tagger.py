"""Semantic tag (disorder / finding / situation) of new terms, predicted by an LLM.

The tag a SNOMED CT concept would get decides its axis: a disorder needs a parent at or below
Disease (disorder); a situation (explicit context such as family history, history of, absent or
suspected) belongs under Situation with explicit context, never under its finding.

The LLM gets the term and its 5 nearest SNOMED neighbours with their tags (the neighbours used for
parent selection). Answers are cached per source term in ``parent_selection.semantic_tag_response_folder``;
delete the folder after changing ``hierarchy.prompts.semantic_tag``. Failed calls and answers that are
not one of the three tags are not cached, so they are retried on the next run.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import psycopg
from psycopg import sql

from ariadne.hierarchy.llm_attribute_extractor import parse_json_response
from ariadne.hierarchy.parent_selector import Neighbour
from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.gen_ai_api import get_llm_response
from ariadne.utils.settings import HierarchySettings

logger = logging.getLogger(__name__)

SEMANTIC_TAGS = ("disorder", "finding", "situation")
# OMOP concept_class_id of SNOMED concepts -> semantic tag.
CLASS_TAG = {"Disorder": "disorder", "Clinical Finding": "finding", "Context-dependent": "situation"}
NUM_PROMPT_NEIGHBOURS = 5
_NEIGHBOUR_NOTE = (
    "\n\nMost similar existing SNOMED CT concepts (semantic tag, similarity). Use them as evidence only: "
    "a similar concept can have a different tag, and context words in the term decide 'situation'.\n"
)


@dataclass(frozen=True)
class ConceptInfo:
    concept_id: int
    concept_code: str
    concept_name: str
    # Semantic tag for Disorder / Clinical Finding / Context-dependent, else the lower-cased concept class.
    semantic_tag: str


def fetch_concept_info(concept_ids: Iterable[int], conn: psycopg.Connection, schema: str) -> dict[int, ConceptInfo]:
    """Code, name and semantic tag of OMOP concepts."""
    ids = sorted({int(c) for c in concept_ids})
    if not ids:
        return {}
    query = sql.SQL(
        "SELECT concept_id, concept_code, concept_name, concept_class_id FROM {schema}.concept WHERE concept_id = ANY(%s)"
    ).format(schema=sql.Identifier(schema))
    with conn.cursor() as cur:
        cur.execute(query, (ids,))
        return {
            cid: ConceptInfo(cid, str(code), name, CLASS_TAG.get(cls, (cls or "other").lower()))
            for cid, code, name, cls in cur.fetchall()
        }


def build_tag_prompt(term: str, neighbours: Sequence[Neighbour], info: Mapping[int, ConceptInfo]) -> str:
    """User prompt: the term and its nearest neighbours with their semantic tags."""
    text = f"Term: {term}"
    if neighbours:
        lines = [
            f"- {n.concept_name} ({info[n.concept_id].semantic_tag if n.concept_id in info else 'other'}, "
            f"{round(n.similarity, 3)})"
            for n in neighbours[:NUM_PROMPT_NEIGHBOURS]
        ]
        text += _NEIGHBOUR_NOTE + "\n".join(lines)
    return text


def parse_tag_response(content: str | None) -> tuple[str, str]:
    """``(semantic_tag, reason)`` from an LLM answer; the tag is empty when it is not one of the three."""
    parsed = parse_json_response(content or "")
    tag = str(parsed.get("semantic_tag", "")).strip().lower()
    return (tag if tag in SEMANTIC_TAGS else ""), str(parsed.get("reason") or "").strip()


def _cache_path(folder: str | Path, source_key: int | str) -> Path:
    return Path(folder) / (re.sub(r"[^A-Za-z0-9._-]", "_", str(source_key)) + ".json")


def tag_terms(
    entries: Sequence[tuple[int | str, str]],
    neighbours: Mapping[int | str, Sequence[Neighbour]],
    conn: psycopg.Connection,
    schema: str,
    hierarchy_settings: HierarchySettings,
) -> dict[int | str, dict[str, Any]]:
    """Predict the semantic tag of every source term.

    Args:
        entries: ``(source_key, source_term)`` pairs.
        neighbours: ``{source_key: [Neighbour, ...]}`` ordered by similarity (``usable_neighbours``).
        conn: Open psycopg connection to the vocabulary database.
        schema: OHDSI Vocabularies schema name.
        hierarchy_settings: ``config.hierarchy`` (``prompts.semantic_tag`` and ``parent_selection``).

    Returns:
        ``{source_key: {"semantic_tag", "semantic_tag_reason", "cached"}}``; the tag is empty when the
        call failed or the answer was not one of the three tags.
    """
    settings = hierarchy_settings.parent_selection
    system_prompt = hierarchy_settings.prompts.semantic_tag
    if not system_prompt:
        raise ValueError("hierarchy.prompts.semantic_tag is empty.")
    info = fetch_concept_info(
        {n.concept_id for hits in neighbours.values() for n in hits[:NUM_PROMPT_NEIGHBOURS]}, conn, schema
    )

    def ask(entry: tuple[int | str, str]) -> dict[str, Any]:
        key, term = entry
        path = _cache_path(settings.semantic_tag_response_folder, key)
        if path.exists():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                tag, reason = parse_tag_response(cached.get("content"))
                if tag:
                    return {"semantic_tag": tag, "semantic_tag_reason": reason, "cached": True}
            except (ValueError, OSError, AttributeError) as exc:
                logger.warning("Ignoring unreadable cached semantic tag %s: %s", path, exc)
        try:
            llm = get_llm_response(
                build_tag_prompt(term, neighbours.get(key, []), info), system_prompt=system_prompt, force_json_object=True
            )
            tag, reason = parse_tag_response(llm.get("content"))
        except Exception as exc:
            logger.warning("Semantic tag for %s failed (%s); not caching so it retries next run.", key, exc)
            return {"semantic_tag": "", "semantic_tag_reason": "", "cached": False}
        if not tag:
            logger.warning("Semantic tag for %s is not one of %s; not caching.", key, SEMANTIC_TAGS)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"content": llm.get("content"), "usage": llm.get("usage")}, indent=2), encoding="utf-8")
        return {"semantic_tag": tag, "semantic_tag_reason": reason, "cached": False}

    tags: dict[int | str, dict[str, Any]] = {}
    for idx, answer in run_concurrently(list(entries), ask, settings.max_workers):
        tags[entries[idx][0]] = answer
    logger.info(
        "Semantic tags: %s; %d cached, %d failed.",
        {t: sum(a["semantic_tag"] == t for a in tags.values()) for t in SEMANTIC_TAGS},
        sum(a["cached"] for a in tags.values()),
        sum(not a["semantic_tag"] for a in tags.values()),
    )
    return tags
