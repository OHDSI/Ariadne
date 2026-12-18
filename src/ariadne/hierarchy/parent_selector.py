"""Candidate stated parents for new SNOMED CT clinical concepts.

The RF2 exporter writes new concepts as sufficiently defined, so the classifier can infer fully
defined supertypes from the attributes but never primitive ones. The stated parent therefore has to
be a primitive concept, ideally the proximal primitive parent.

This module proposes candidate parents; :mod:`ariadne.hierarchy.llm_parent_selector` lets an LLM
choose among them. Allowed parents are the primitive SNOMED descendants of ``root_concept_id``
(Clinical finding).

Per source term
---------------
1. Neighbours: the ``num_neighbours`` most similar standard SNOMED concepts (embedding search,
   cached in ``neighbour_cache_file``). With ``exclude_source_descendants`` the source concept and
   its descendants are dropped first, because they would not exist for a genuinely new concept.
2. Candidates: the proximal primitive parents of each neighbour.
3. Ranking: by number of supporting neighbours, then depth, then similarity-weighted support.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import psycopg
from psycopg import sql

from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.settings import ConceptFilterSettings, ParentSelectionConfig, PgvectorSearchSettings
from ariadne.vector_search.pgvector_concept_searcher import PgvectorConceptSearcher

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Neighbour:
    concept_id: int
    concept_name: str
    similarity: float


@dataclass(frozen=True)
class PrimitiveConcept:
    concept_id: int
    concept_code: str
    concept_name: str
    # min_levels_of_separation from the root concept.
    depth: int


@dataclass
class PrimitiveAncestry:
    """Strict primitive ancestors per concept, restricted to the allowed parent set."""

    concepts: dict[int, PrimitiveConcept] = field(default_factory=dict)
    ancestors: dict[int, set[int]] = field(default_factory=dict)

    def is_ancestor(self, ancestor_id: int, concept_id: int) -> bool:
        return ancestor_id in self.ancestors.get(concept_id, ())


# ---------------------------------------------------------------------------
# Candidates (pure)
# ---------------------------------------------------------------------------


def most_specific(concept_ids: Iterable[int], ancestry: PrimitiveAncestry) -> set[int]:
    """Drop every concept that is an ancestor of another concept in the set."""
    ids = set(concept_ids)
    return {a for a in ids if not any(ancestry.is_ancestor(a, b) for b in ids if b != a)}


def proximal_primitive_parents(concept_id: int, ancestry: PrimitiveAncestry) -> list[PrimitiveConcept]:
    """Proximal primitive parents of an existing concept, deepest first."""
    parent_ids = most_specific(ancestry.ancestors.get(concept_id, ()), ancestry)
    return sorted((ancestry.concepts[pid] for pid in parent_ids), key=lambda c: (-c.depth, c.concept_id))


def rank_parent_candidates(neighbours: Sequence[Neighbour], ancestry: PrimitiveAncestry) -> list[dict[str, Any]]:
    """Rank the proximal primitive parents of *neighbours* as candidate stated parents.

    Returns:
        One row per candidate, ordered by supporting-neighbour count, depth and similarity-weighted
        support (``support_rank`` 1 = best). ``support`` is the share of the neighbours' total
        similarity that sits directly below the candidate.
    """
    total_similarity = sum(n.similarity for n in neighbours)
    weight: dict[int, float] = defaultdict(float)
    supporters: dict[int, set[int]] = defaultdict(set)
    concept_name: dict[int, str] = {}
    for neighbour in neighbours:
        for parent in proximal_primitive_parents(neighbour.concept_id, ancestry):
            weight[parent.concept_id] += neighbour.similarity
            supporters[parent.concept_id].add(neighbour.concept_id)
            concept_name[neighbour.concept_id] = neighbour.concept_name

    rows = []
    for parent_id, w in weight.items():
        concept = ancestry.concepts[parent_id]
        support = (w / total_similarity) if total_similarity > 0 else 0.0
        support_names = [concept_name[nid] for nid in sorted(supporters[parent_id], key=lambda nid: concept_name[nid])]
        rows.append(
            {
                "candidate_concept_id": parent_id,
                "candidate_concept_code": concept.concept_code,
                "candidate_concept_name": concept.concept_name,
                "candidate_depth": concept.depth,
                "support": support,
                "weight": w,
                "n_supporting_neighbours": len(supporters[parent_id]),
                "supporting_neighbours": support_names,
            }
        )
    rows.sort(
        key=lambda r: (
            -r["n_supporting_neighbours"],
            -r["candidate_depth"],
            -r["support"],
            r["candidate_concept_id"],
        )
    )
    for i, row in enumerate(rows, start=1):
        row["support_rank"] = i
    return rows


# ---------------------------------------------------------------------------
# Vocabulary queries
# ---------------------------------------------------------------------------


def fetch_primitive_ancestry(
    concept_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
    settings: ParentSelectionConfig,
) -> PrimitiveAncestry:
    """Fetch the strict primitive ancestors of *concept_ids* and, recursively, of those ancestors.

    The ancestors of the ancestors are needed to tell which candidate parents subsume each other.
    """
    query = sql.SQL(
        """
        WITH primitive_concept AS (
            SELECT c.concept_id,
                   c.concept_code,
                   c.concept_name,
                   root.min_levels_of_separation AS depth
            FROM {schema}.concept c
            JOIN {schema}.concept_ancestor root
              ON root.descendant_concept_id = c.concept_id
             AND root.ancestor_concept_id = %s
            JOIN {schema}.concept_relationship cr
              ON cr.concept_id_1 = c.concept_id
             AND cr.concept_id_2 = %s
             AND cr.relationship_id = 'Has status'
             AND cr.invalid_reason IS NULL
            WHERE c.vocabulary_id = 'SNOMED'
        )
        SELECT ca.descendant_concept_id,
               p.concept_id,
               p.concept_code,
               p.concept_name,
               p.depth
        FROM {schema}.concept_ancestor ca
        JOIN primitive_concept p
          ON p.concept_id = ca.ancestor_concept_id
        WHERE ca.descendant_concept_id = ANY(%s)
          AND ca.min_levels_of_separation >= 1
        """
    ).format(schema=sql.Identifier(schema))

    ancestry = PrimitiveAncestry()
    pending = {int(cid) for cid in concept_ids}
    with conn.cursor() as cur:
        while pending:
            cur.execute(
                query,
                (settings.root_concept_id, settings.primitive_status_concept_id, sorted(pending)),
            )
            for cid in pending:
                ancestry.ancestors.setdefault(cid, set())
            for descendant_id, parent_id, code, name, depth in cur.fetchall():
                ancestry.ancestors[descendant_id].add(parent_id)
                ancestry.concepts[parent_id] = PrimitiveConcept(parent_id, str(code), name, int(depth))
            pending = set(ancestry.concepts) - set(ancestry.ancestors)
    return ancestry


def fetch_descendants(
    ancestor_ids: Iterable[int],
    candidate_ids: Iterable[int],
    conn: psycopg.Connection,
    schema: str,
) -> dict[int, set[int]]:
    """Return ``{ancestor_id: {candidate_id, ...}}`` for candidates that descend from (or equal) each ancestor."""
    ancestor_ids = sorted({int(a) for a in ancestor_ids})
    candidate_ids = sorted({int(c) for c in candidate_ids})
    result: dict[int, set[int]] = defaultdict(set)
    if not ancestor_ids or not candidate_ids:
        return result
    query = sql.SQL(
        """
        SELECT ancestor_concept_id, descendant_concept_id
        FROM {schema}.concept_ancestor
        WHERE ancestor_concept_id = ANY(%s)
          AND descendant_concept_id = ANY(%s)
        """
    ).format(schema=sql.Identifier(schema))
    with conn.cursor() as cur:
        cur.execute(query, (ancestor_ids, candidate_ids))
        for ancestor_id, descendant_id in cur.fetchall():
            result[ancestor_id].add(descendant_id)
    return result


# ---------------------------------------------------------------------------
# Neighbour retrieval
# ---------------------------------------------------------------------------


def _load_neighbour_cache(settings: ParentSelectionConfig) -> dict[str, list[Neighbour]]:
    path = settings.neighbour_cache_file
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    # A smaller cached pool could be exhausted by exclusions, so it is not reused.
    if payload.get("candidate_pool_size") != settings.candidate_pool_size:
        return {}
    return {
        term: [Neighbour(int(cid), name, float(sim)) for cid, name, sim in hits]
        for term, hits in payload.get("neighbours", {}).items()
    }


def _save_neighbour_cache(cache: dict[str, list[Neighbour]], settings: ParentSelectionConfig) -> None:
    path = settings.neighbour_cache_file
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "candidate_pool_size": settings.candidate_pool_size,
        "neighbours": {
            term: [[n.concept_id, n.concept_name, n.similarity] for n in hits] for term, hits in cache.items()
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def retrieve_neighbours(terms: Sequence[str], settings: ParentSelectionConfig) -> dict[str, list[Neighbour]]:
    """Return the ``candidate_pool_size`` most similar standard SNOMED concepts per term.

    Results are cached in ``settings.neighbour_cache_file``; only uncached terms are searched.
    """
    cache = _load_neighbour_cache(settings)
    missing = [term for term in dict.fromkeys(terms) if term not in cache]
    if not missing:
        return {term: cache[term] for term in terms}

    logger.info("Searching neighbours for %d terms (%d cached)…", len(missing), len(cache))
    search_settings = PgvectorSearchSettings(
        max_candidates=settings.candidate_pool_size,
        filter=ConceptFilterSettings(standard_concept=["S"], vocabulary_ids=["SNOMED"]),
        include_synonyms=False,
        include_mapped_terms=True,
    )
    local = threading.local()
    searchers: list[PgvectorConceptSearcher] = []
    searchers_lock = threading.Lock()

    def search(term: str) -> list[Neighbour]:
        if not hasattr(local, "searcher"):
            local.searcher = PgvectorConceptSearcher(settings=search_settings)
            with searchers_lock:
                searchers.append(local.searcher)
        result_df = local.searcher.search_term(term)
        if result_df is None:
            return []
        # PgvectorConceptSearcher returns cosine distance; convert to similarity.
        return [
            Neighbour(int(row.concept_id), str(row.concept_name), 1.0 - float(row.score))
            for row in result_df.itertuples(index=False)
        ]

    try:
        for done, (idx, hits) in enumerate(run_concurrently(missing, search, settings.max_workers), start=1):
            cache[missing[idx]] = hits
            if done % 50 == 0:
                logger.info("  %d / %d terms searched", done, len(missing))
    finally:
        cost = sum(s.get_total_cost() for s in searchers)
        for searcher in searchers:
            searcher.close()
        _save_neighbour_cache(cache, settings)
        logger.info("Neighbour search embedding cost: $%.6f", cost)

    return {term: cache[term] for term in terms}


def usable_neighbours(
    entries: Sequence[tuple[int | str, str]],
    neighbours: Mapping[str, Sequence[Neighbour]],
    conn: psycopg.Connection,
    schema: str,
    settings: ParentSelectionConfig,
) -> dict[int | str, list[Neighbour]]:
    """Keep the ``num_neighbours`` best neighbours per source.

    Args:
        entries: ``(source_key, source_term)`` pairs; integer keys are OMOP concept_ids.
        neighbours: ``{source_term: [Neighbour, ...]}`` ordered by similarity (``retrieve_neighbours``).
        conn: Open psycopg connection to the vocabulary database.
        schema: OHDSI Vocabularies schema name.
        settings: ``config.hierarchy.parent_selection``.

    Returns:
        ``{source_key: [Neighbour, ...]}``. With ``exclude_source_descendants`` the source concept and
        its descendants are skipped for integer keys.
    """
    excluded: dict[int, set[int]] = defaultdict(set)
    if settings.exclude_source_descendants:
        source_ids = [key for key, _ in entries if isinstance(key, int)]
        pool_ids = {n.concept_id for _, term in entries for n in neighbours.get(term, [])}
        excluded = fetch_descendants(source_ids, pool_ids, conn, schema)
        for sid in source_ids:
            excluded.setdefault(sid, set()).add(sid)

    usable: dict[int | str, list[Neighbour]] = {}
    for key, term in entries:
        skip = excluded.get(key, set()) if isinstance(key, int) else set()
        usable[key] = [n for n in neighbours.get(term, []) if n.concept_id not in skip][: settings.num_neighbours]
    return usable
