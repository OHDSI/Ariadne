"""LLM-based parent selection for new SNOMED CT clinical concepts.

Alternative to the neighbour-consensus voting in :mod:`ariadne.hierarchy.parent_selector`: the LLM
decides which concepts near the source term are its supertypes.

Algorithm, per source term
--------------------------
1. Neighbours: the ``num_neighbours`` most similar standard SNOMED concepts (embedding search, shared
   cache with ``parent_selector``), filtered by ``min_similarity`` and, with
   ``exclude_source_descendants``, without the source concept and its descendants.
2. Candidate pool: the neighbours plus their ancestors up to ``ancestor_levels`` levels up, restricted
   to strict descendants of ``root_concept_id``. With ``parent_scope: primitive`` only primitive
   concepts are kept (stated parents for the RF2 export and classifier); with ``parent_scope: any`` the
   result is the final parent set. The pool is capped at ``max_candidates``, neighbours first (by
   similarity), then nearer ancestors.
3. LLM selection: the LLM returns every candidate that is a valid supertype of the source term.
   Responses are cached per source key in ``responses_folder`` and reused while the prompt is unchanged.
4. Reduction: selected candidates that are ancestors of other selected candidates are dropped, deepest
   first, optionally capped at ``max_parents``. Without a selection the root is the fallback.

Usage::

    with psycopg.connect(conn_str) as conn:
        stated_parents, details = build_llm_parents_map(
            raw_results, conn, schema, config.hierarchy.llm_parent_selection
        )
    # stated_parents: {source_concept_id (or source_key): [parent_sctid, ...]}
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import pandas as pd
import psycopg
from psycopg import sql

from ariadne.hierarchy.llm_attribute_extractor import parse_json_response
from ariadne.hierarchy.parent_selector import (
    Neighbour,
    _source_key,
    _source_term,
    fetch_root_concept,
    filter_neighbours,
    most_specific,
    retrieve_neighbours,
)
from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.gen_ai_api import get_llm_response
from ariadne.utils.settings import LlmParentSelectionConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateConcept:
    concept_id: int
    concept_code: str
    concept_name: str
    # min_levels_of_separation from the root concept.
    depth: int
    is_primitive: bool


@dataclass
class CandidateVocabulary:
    """Concepts below the root and their strict ancestors among these concepts."""

    concepts: dict[int, CandidateConcept] = field(default_factory=dict)
    # {concept_id: {ancestor_id: min_levels_of_separation}}
    ancestors: dict[int, dict[int, int]] = field(default_factory=dict)

    def is_ancestor(self, ancestor_id: int, concept_id: int) -> bool:
        return ancestor_id in self.ancestors.get(concept_id, {})


@dataclass
class TermSelection:
    parents: list[CandidateConcept]
    rationales: dict[int, str]
    num_candidates: int
    num_selected: int
    cost: float = 0.0
    error: str | None = None


# ---------------------------------------------------------------------------
# Vocabulary queries
# ---------------------------------------------------------------------------


def fetch_ancestors(
    concept_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
    max_levels: int | None = None,
) -> dict[int, dict[int, int]]:
    """Return ``{concept_id: {ancestor_id: min_levels_of_separation}}`` of strict ancestors."""
    concept_ids = sorted({int(c) for c in concept_ids})
    result: dict[int, dict[int, int]] = {cid: {} for cid in concept_ids}
    if not concept_ids:
        return result
    query = sql.SQL(
        """
        SELECT descendant_concept_id, ancestor_concept_id, min_levels_of_separation
        FROM {schema}.concept_ancestor
        WHERE descendant_concept_id = ANY(%s)
          AND min_levels_of_separation >= 1
          AND min_levels_of_separation <= %s
        """
    ).format(schema=sql.Identifier(schema))
    with conn.cursor() as cur:
        cur.execute(query, (concept_ids, max_levels if max_levels is not None else 2**31 - 1))
        for descendant_id, ancestor_id, levels in cur.fetchall():
            result[int(descendant_id)][int(ancestor_id)] = int(levels)
    return result


def fetch_candidate_concepts(
    concept_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
    settings: LlmParentSelectionConfig,
    *,
    include_root: bool = False,
) -> dict[int, CandidateConcept]:
    """Fetch the SNOMED concepts among *concept_ids* that descend from ``root_concept_id``."""
    concept_ids = sorted({int(c) for c in concept_ids})
    if not concept_ids:
        return {}
    query = sql.SQL(
        """
        SELECT c.concept_id,
               c.concept_code,
               c.concept_name,
               root.min_levels_of_separation,
               EXISTS (
                   SELECT 1
                   FROM {schema}.concept_relationship cr
                   WHERE cr.concept_id_1 = c.concept_id
                     AND cr.concept_id_2 = %s
                     AND cr.relationship_id = 'Has status'
                     AND cr.invalid_reason IS NULL
               ) AS is_primitive
        FROM {schema}.concept c
        JOIN {schema}.concept_ancestor root
          ON root.descendant_concept_id = c.concept_id
         AND root.ancestor_concept_id = %s
         AND root.min_levels_of_separation >= %s
        WHERE c.concept_id = ANY(%s)
          AND c.vocabulary_id = 'SNOMED'
        """
    ).format(schema=sql.Identifier(schema))
    with conn.cursor() as cur:
        cur.execute(
            query,
            (
                settings.primitive_status_concept_id,
                settings.root_concept_id,
                0 if include_root else 1,
                concept_ids,
            ),
        )
        return {
            int(cid): CandidateConcept(int(cid), str(code), name, int(depth), bool(primitive))
            for cid, code, name, depth, primitive in cur.fetchall()
        }


def fetch_candidate_vocabulary(
    neighbour_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
    settings: LlmParentSelectionConfig,
) -> CandidateVocabulary:
    """Fetch the neighbours, their ancestors up to ``ancestor_levels`` and the ancestry among them."""
    neighbour_ids = {int(n) for n in neighbour_ids}
    candidate_ids = set(neighbour_ids)
    if settings.ancestor_levels > 0:
        for ancestors in fetch_ancestors(neighbour_ids, conn, schema, settings.ancestor_levels).values():
            candidate_ids.update(ancestors)
    concepts = fetch_candidate_concepts(candidate_ids, conn, schema, settings)
    ancestors = {
        cid: {aid: levels for aid, levels in anc.items() if aid in concepts}
        for cid, anc in fetch_ancestors(concepts, conn, schema).items()
    }
    return CandidateVocabulary(concepts, ancestors)


def fetch_direct_parents(
    concept_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
    settings: LlmParentSelectionConfig,
) -> tuple[CandidateVocabulary, dict[int, list[CandidateConcept]]]:
    """Direct parents (within the root, root included) of existing concepts, deepest first.

    Returns the ancestry of these parents (for :func:`classify_parents`) and ``{concept_id: parents}``.
    """
    direct = fetch_ancestors(concept_ids, conn, schema, max_levels=1)
    concepts = fetch_candidate_concepts(
        {p for parents in direct.values() for p in parents}, conn, schema, settings, include_root=True
    )
    vocab = CandidateVocabulary(concepts, fetch_ancestors(concepts, conn, schema))
    parents = {
        cid: sorted((concepts[p] for p in anc if p in concepts), key=lambda c: (-c.depth, c.concept_id))
        for cid, anc in direct.items()
    }
    return vocab, parents


# ---------------------------------------------------------------------------
# Candidate pool, prompt and reduction (pure)
# ---------------------------------------------------------------------------


def build_candidate_pool(
    neighbours: Sequence[Neighbour],
    vocab: CandidateVocabulary,
    settings: LlmParentSelectionConfig,
) -> list[CandidateConcept]:
    """Neighbours and their ancestors up to ``ancestor_levels``, nearest and most similar first."""
    best: dict[int, tuple[int, float]] = {}

    def offer(concept_id: int, level: int, similarity: float) -> None:
        concept = vocab.concepts.get(concept_id)
        if concept is None or (settings.parent_scope == "primitive" and not concept.is_primitive):
            return
        current = best.get(concept_id)
        if current is None or (level, -similarity) < (current[0], -current[1]):
            best[concept_id] = (level, similarity)

    for neighbour in neighbours:
        offer(neighbour.concept_id, 0, neighbour.similarity)
        for ancestor_id, level in vocab.ancestors.get(neighbour.concept_id, {}).items():
            if level <= settings.ancestor_levels:
                offer(ancestor_id, level, neighbour.similarity)

    ranked = sorted(best, key=lambda cid: (best[cid][0], -best[cid][1], cid))
    return [vocab.concepts[cid] for cid in ranked[: settings.max_candidates]]


def format_parent_prompt(
    source_term: str,
    candidates: Sequence[CandidateConcept],
    vocab: CandidateVocabulary,
    include_pool_parents: bool = True,
) -> str:
    """User prompt: JSON with the source term and the candidates (optionally with their broader candidates)."""
    pool_ids = {c.concept_id for c in candidates}
    items = []
    for candidate in candidates:
        item: dict = {"concept_id": candidate.concept_id, "concept_name": candidate.concept_name}
        if include_pool_parents:
            in_pool = set(vocab.ancestors.get(candidate.concept_id, {})) & pool_ids
            item["broader_candidates"] = sorted(most_specific(in_pool, vocab))
        items.append(item)
    return json.dumps({"source_term": source_term, "candidates": items}, indent=2)


def parse_parent_response(content: str, pool_ids: set[int]) -> dict[int, str]:
    """Parse ``{"parents": [{"concept_id", "rationale"}]}`` into ``{concept_id: rationale}``.

    IDs outside the candidate pool are dropped. Raises ``ValueError`` for malformed responses.
    """
    data = parse_json_response(content)
    items = data.get("parents", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError(f"Expected a list of parents, got: {items!r}")
    selected: dict[int, str] = {}
    for item in items:
        concept_id, rationale = (item.get("concept_id"), item.get("rationale")) if isinstance(item, dict) else (item, "")
        try:
            concept_id = int(concept_id)
        except (TypeError, ValueError):
            logger.warning("Ignoring parent without a valid concept_id: %r", item)
            continue
        if concept_id not in pool_ids:
            logger.warning("Ignoring parent %s that is not a candidate.", concept_id)
            continue
        selected.setdefault(concept_id, str(rationale or ""))
    return selected


def reduce_parents(
    selected: Iterable[int], vocab: CandidateVocabulary, max_parents: int | None = None
) -> list[CandidateConcept]:
    """Drop selections that are ancestors of other selections; deepest first, capped at *max_parents*."""
    ranked = sorted(most_specific(selected, vocab), key=lambda cid: (-vocab.concepts[cid].depth, cid))
    if max_parents is not None:
        ranked = ranked[:max_parents]
    return [vocab.concepts[cid] for cid in ranked]


# ---------------------------------------------------------------------------
# LLM call with cache
# ---------------------------------------------------------------------------


def _cache_path(settings: LlmParentSelectionConfig, source_key: int | str) -> str:
    safe_key = re.sub(r"[^A-Za-z0-9._-]", "_", str(source_key))
    return os.path.join(settings.responses_folder, f"response_{safe_key}.json")


def _prompt_hash(system_prompt: str, user_prompt: str) -> str:
    return hashlib.sha256(f"{system_prompt}\n\n{user_prompt}".encode("utf-8")).hexdigest()


def query_llm(
    source_key: int | str, user_prompt: str, settings: LlmParentSelectionConfig
) -> tuple[str, float]:
    """Return ``(content, cost)``; reuses the cached response when the prompt is unchanged (cost 0)."""
    prompt_hash = _prompt_hash(settings.system_prompt, user_prompt)
    path = _cache_path(settings, source_key) if settings.responses_folder else None
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            cached = json.load(fh)
        if cached.get("prompt_hash") == prompt_hash:
            return cached["content"], 0.0

    response = get_llm_response(user_prompt, system_prompt=settings.system_prompt)
    content = response["content"]
    if content is None:
        raise ValueError("LLM returned no content (content filter?).")
    cost = float(response.get("usage", {}).get("total_cost_usd", 0.0) or 0.0)
    if path:
        os.makedirs(settings.responses_folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"prompt_hash": prompt_hash, "content": content, "cost": cost}, fh, indent=2)
    return content, cost


def select_parents_llm(
    source_key: int | str,
    source_term: str,
    neighbours: Sequence[Neighbour],
    vocab: CandidateVocabulary,
    settings: LlmParentSelectionConfig,
) -> TermSelection:
    """Run steps 2-4 for one source term. Malformed or empty LLM responses yield no parents."""
    candidates = build_candidate_pool(neighbours, vocab, settings)
    if not candidates:
        return TermSelection([], {}, 0, 0)
    user_prompt = format_parent_prompt(source_term, candidates, vocab, settings.include_pool_parents)
    content, cost = query_llm(source_key, user_prompt, settings)
    try:
        selected = parse_parent_response(content, {c.concept_id for c in candidates})
    except ValueError as exc:
        logger.warning("Parent selection for %r failed: %s", source_term, exc)
        return TermSelection([], {}, len(candidates), 0, cost, str(exc))
    parents = reduce_parents(selected, vocab, settings.max_parents)
    return TermSelection(parents, selected, len(candidates), len(selected), cost)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_llm_parents_map(
    raw_results: list[dict],
    conn: psycopg.Connection,
    schema: str,
    settings: LlmParentSelectionConfig,
    *,
    neighbours: dict[str, list[Neighbour]] | None = None,
) -> tuple[dict[int | str, list[str]], pd.DataFrame]:
    """Select parents with the LLM for every entry of the hierarchy pipeline results.

    Args:
        raw_results: Dicts with ``source_concept_id`` (or ``source_key``) and ``source_term``, e.g. the
            results of ``process_hierarchy``.
        conn: Open psycopg connection to the vocabulary database.
        schema: OHDSI Vocabularies schema name.
        settings: ``config.hierarchy.llm_parent_selection``.
        neighbours: Pre-computed ``{source_term: [Neighbour, ...]}``; searched (and cached) when omitted.

    Returns:
        ``(stated_parents, details)``, as ``build_stated_parents_map``: *stated_parents* maps each source
        key to parent SCTIDs for ``export_to_rf2(stated_parent=...)``; *details* has one row per parent.
    """
    if not settings.system_prompt:
        raise ValueError("llm_parent_selection.system_prompt is empty.")
    entries = [(key, _source_term(e)) for e in raw_results if (key := _source_key(e)) is not None]
    if neighbours is None:
        neighbours = retrieve_neighbours([term for _, term in entries], settings)

    usable = filter_neighbours(entries, neighbours, conn, schema, settings)
    vocab = fetch_candidate_vocabulary({n.concept_id for hits in usable.values() for n in hits}, conn, schema, settings)
    root_concept = fetch_root_concept(conn, schema, settings)
    root = CandidateConcept(root_concept.concept_id, root_concept.concept_code, root_concept.concept_name, 0, True)

    def worker(entry: tuple[int | str, str]) -> TermSelection:
        key, term = entry
        return select_parents_llm(key, term, usable[key], vocab, settings)

    selections: dict[int | str, TermSelection] = {}
    for done, (idx, selection) in enumerate(run_concurrently(entries, worker, settings.max_workers), start=1):
        selections[entries[idx][0]] = selection
        if done % 50 == 0:
            logger.info("  %d / %d terms processed", done, len(entries))

    stated_parents: dict[int | str, list[str]] = {}
    rows = []
    for key, term in entries:
        selection = selections[key]
        parents = selection.parents or [root]
        is_fallback = not selection.parents
        stated_parents[key] = [p.concept_code for p in parents]
        for rank, parent in enumerate(parents, start=1):
            rows.append(
                {
                    "source_concept_id": key,
                    "source_term": term,
                    "parent_rank": rank,
                    "parent_concept_id": parent.concept_id,
                    "parent_concept_code": parent.concept_code,
                    "parent_concept_name": parent.concept_name,
                    "parent_depth": parent.depth,
                    "is_primitive": parent.is_primitive,
                    "llm_rationale": selection.rationales.get(parent.concept_id, ""),
                    "num_neighbours": len(usable[key]),
                    "num_candidates": selection.num_candidates,
                    "num_llm_selected": selection.num_selected,
                    "is_fallback": is_fallback,
                    "error": selection.error,
                }
            )

    details = pd.DataFrame(rows)
    fallback_count = sum(1 for s in selections.values() if not s.parents)
    logger.info(
        "LLM parents (%s scope): %d terms with a parent below the root, %d fell back to %s. LLM cost: $%.4f",
        settings.parent_scope,
        len(stated_parents) - fallback_count,
        fallback_count,
        root.concept_name,
        sum(s.cost for s in selections.values()),
    )
    return stated_parents, details
