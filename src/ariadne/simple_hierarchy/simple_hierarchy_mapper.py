import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from ariadne.simple_hierarchy.decision_model_parent_filter import DecisionModelParentFilter
from ariadne.simple_hierarchy.hyde_parent_proposer import HydeParentProposer
from ariadne.simple_hierarchy.llm_parent_reviewer import LlmParentReviewer
from ariadne.simple_hierarchy.vocabulary_hierarchy import lowest_level_concepts
from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.settings import ConceptFilterSettings, SimpleHierarchySettings

POOL_COLUMNS = [
    "source_concept_id",
    "matched_concept_id",
    "matched_concept_name",
    "match_rank",
    "origin",
    "hyde_query",
    "dm_probability",
    "dm_filtered",
    "approved",
    "relationship",
]


class SimpleHierarchyMapper:
    """Places source terms in the hierarchy: search -> add ancestors -> LLM review -> lowest-level parents.

    Args:
        searcher: Concept searcher with ``search_term(query) -> DataFrame`` (``concept_id``, ``concept_name``).
        hierarchy: Provides ``descendant_ids``, ``ancestors``, ``ancestor_descendant_pairs``, ``parents``,
            ``synonyms`` and ``children``. Ancestors, parents and children are restricted to ``settings.filter``.
        reviewer: The LLM review step.
        settings: Workflow settings.
        proposer: HyDE parent proposer; required when ``settings.hyde.enabled``. The hierarchy must then also
            provide ``parents``.
    """

    def __init__(
        self,
        searcher,
        hierarchy,
        reviewer: LlmParentReviewer,
        settings: SimpleHierarchySettings,
        proposer: Optional[HydeParentProposer] = None,
        parent_filter: Optional[DecisionModelParentFilter] = None,
    ):
        self.searcher = searcher
        self.hierarchy = hierarchy
        self.reviewer = reviewer
        self.settings = settings
        self.concept_filter = settings.filter or ConceptFilterSettings()
        if settings.hyde.enabled and proposer is None:
            raise ValueError("simple_hierarchy.hyde.enabled requires a HydeParentProposer")
        self.proposer = proposer
        if settings.parent_filter.enabled and parent_filter is None:
            raise ValueError("simple_hierarchy.parent_filter.enabled requires a DecisionModelParentFilter")
        self.parent_filter = parent_filter if settings.parent_filter.enabled else None
        self.search_cache_folder = Path(settings.output_folder) / "search_cache"
        self.search_cache_folder.mkdir(parents=True, exist_ok=True)

    def _search(self, source_id: Any, query: str, cache_key: Optional[str] = None) -> List[Dict[str, Any]]:
        cache_file = self.search_cache_folder / f"search_{source_id}{'_' + cache_key if cache_key else ''}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        hits = self.searcher.search_term(query)
        if hits is None:
            raise RuntimeError(f"Vector search failed for '{query}'")
        records = [] if hits.empty else hits[["concept_id", "concept_name"]].to_dict("records")
        cache_file.write_text(json.dumps(records, default=int), encoding="utf-8")
        return records

    def build_pool(
        self, source_id: Any, source_term: str, exclude_concept_ids: Optional[Iterable[int]] = None
    ) -> pd.DataFrame:
        """Top similar concepts (minus exclusions) plus their ancestors up to ``max_ancestor_levels`` levels.

        In HyDE mode the pool also holds the hits of the LLM's hypothetical parents.
        """
        return self._build_pool_with_cost(source_id, source_term, exclude_concept_ids)[0]

    def _top_hits(
        self, hits: List[Dict[str, Any]], limit: int, excluded: set, skip: Optional[set] = None
    ) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        seen = set(skip or ())
        for hit in hits:
            concept_id = int(hit["concept_id"])
            if concept_id in excluded or concept_id in seen:
                continue
            if len(selected) >= limit:
                break
            seen.add(concept_id)
            selected.append(hit)
        return selected

    def _hyde_hits(
        self, source_id: Any, source_term: str, rows: Dict[int, Dict[str, Any]], excluded: set
    ) -> float:
        """Adds the hits of the hypothetical parents to ``rows``; returns the LLM cost."""
        hyde = self.settings.hyde
        example_ids = list(rows)
        parents = self.hierarchy.parents(example_ids, self.concept_filter)
        examples = [(rows[i]["matched_concept_name"], parents.get(i, [])) for i in example_ids]
        proposals, cost = self.proposer.propose(source_id, source_term, examples)
        for proposal in proposals:
            key = "hyde_" + hashlib.sha256(proposal.lower().encode("utf-8")).hexdigest()[:16]
            for hit in self._top_hits(self._search(source_id, proposal, key), hyde.hits_per_parent, excluded):
                concept_id = int(hit["concept_id"])
                row = rows.get(concept_id)
                if row is None:
                    rows[concept_id] = {
                        "matched_concept_id": concept_id,
                        "matched_concept_name": hit["concept_name"],
                        "match_rank": None,
                        "origin": "hyde",
                        "hyde_query": proposal,
                    }
                else:
                    if row["origin"] == "candidate":
                        row["origin"] = "both"
                    queries = row["hyde_query"].split("; ") if row["hyde_query"] else []
                    if proposal not in queries:
                        row["hyde_query"] = "; ".join(queries + [proposal])
        return cost

    def _build_pool_with_cost(
        self, source_id: Any, source_term: str, exclude_concept_ids: Optional[Iterable[int]] = None
    ) -> Tuple[pd.DataFrame, float]:
        excluded = {int(i) for i in (exclude_concept_ids or [])}
        hyde_enabled = self.settings.hyde.enabled
        limit = self.settings.hyde.initial_candidates if hyde_enabled else self.settings.max_candidates
        rows: Dict[int, Dict[str, Any]] = {}
        for hit in self._top_hits(self._search(source_id, source_term), limit, excluded):
            concept_id = int(hit["concept_id"])
            rows[concept_id] = {
                "matched_concept_id": concept_id,
                "matched_concept_name": hit["concept_name"],
                "match_rank": len(rows) + 1,
                "origin": "candidate",
                "hyde_query": "",
            }
        cost = self._hyde_hits(source_id, source_term, rows, excluded) if hyde_enabled else 0.0
        ancestors = self.hierarchy.ancestors(list(rows), self.settings.max_ancestor_levels, self.concept_filter)
        for concept_id, name in sorted(ancestors.items(), key=lambda item: (item[1], item[0])):
            if concept_id in excluded:
                continue
            if concept_id in rows:
                rows[concept_id]["origin"] = "both"
            else:
                rows[concept_id] = {
                    "matched_concept_id": concept_id,
                    "matched_concept_name": name,
                    "match_rank": None,
                    "origin": "ancestor",
                    "hyde_query": "",
                }
        columns = ["matched_concept_id", "matched_concept_name", "match_rank", "origin"]
        if hyde_enabled:
            columns.append("hyde_query")
        pool = pd.DataFrame([{c: r[c] for c in columns} for r in rows.values()], columns=columns)
        pool.insert(0, "source_concept_id", source_id)
        logging.info("Source %s: pool of %d concepts", source_id, len(pool))
        return pool, cost

    def _candidate_context(self, pool: pd.DataFrame, excluded: set) -> Dict[int, str]:
        """Direct parents, synonyms and the most prominent children (most descendants) per pooled concept."""
        ids = [int(i) for i in pool["matched_concept_id"]]
        parents = self.hierarchy.parents(ids, self.concept_filter)
        synonyms = self.hierarchy.synonyms(ids)
        children = self.hierarchy.children(ids, self.concept_filter)
        context: Dict[int, str] = {}
        for concept_id, name in zip(ids, pool["matched_concept_name"]):
            lines = []
            if parents.get(concept_id):
                lines.append("Direct parents: " + "; ".join(parents[concept_id]))
            own = [s for s in synonyms.get(concept_id, []) if s.lower() != str(name).lower()]
            if own[: self.settings.max_synonyms]:
                lines.append("Synonyms: " + "; ".join(own[: self.settings.max_synonyms]))
            kids = [n for c, n, _ in children.get(concept_id, []) if c not in excluded]
            if kids[: self.settings.max_children]:
                lines.append("Prominent children: " + "; ".join(kids[: self.settings.max_children]))
            context[concept_id] = "\n".join(lines)
        return context

    def map_term(
        self, source_id: Any, source_term: str, exclude_concept_ids: Optional[Iterable[int]] = None
    ) -> Dict[str, Any]:
        excluded = {int(i) for i in (exclude_concept_ids or [])}
        pool, hyde_cost = self._build_pool_with_cost(source_id, source_term, excluded)
        context = self._candidate_context(pool, excluded)
        if self.parent_filter is not None:
            probabilities = self.parent_filter.score(source_id, source_term, pool, context)
            kept = set(self.parent_filter.keep(probabilities))
            pool["dm_probability"] = pool["matched_concept_id"].map(probabilities)
            pool["dm_filtered"] = ~pool["matched_concept_id"].isin(kept)
            review_pool = pool[~pool["dm_filtered"]].reset_index(drop=True)
        else:
            review_pool = pool
        if review_pool.empty:
            approved, rationale, cost, relationships = [], "", 0.0, {}
        else:
            approved, rationale, cost, relationships = self.reviewer.review(
                source_id, source_term, review_pool, context
            )
        pairs = self.hierarchy.ancestor_descendant_pairs(approved)
        parents = lowest_level_concepts(approved, pairs)
        pool["approved"] = pool["matched_concept_id"].isin(approved)
        pool["relationship"] = pool["matched_concept_id"].map(relationships).fillna("")
        return {
            "source_concept_id": source_id,
            "source_term": source_term,
            "pool": pool,
            "approved_concept_ids": approved,
            "parent_concept_ids": parents,
            "rationale": rationale,
            "relationships": relationships,
            "cost": cost + hyde_cost,
        }

    def map_terms(
        self,
        terms: pd.DataFrame,
        source_id_column: str = "source_concept_id",
        source_term_column: str = "source_term",
    ) -> List[Dict[str, Any]]:
        """Maps every term; terms that fail get ``error`` set and are skipped on output (not cached)."""
        items = list(zip(terms[source_id_column], terms[source_term_column]))

        def worker(item):
            source_id, source_term = item
            try:
                exclude = (
                    self.hierarchy.descendant_ids(source_id) if self.settings.exclude_source_and_descendants else set()
                )
                return self.map_term(source_id, source_term, exclude)
            except Exception as error:
                logging.warning("Failed to map '%s': %s", source_term, error)
                return {"source_concept_id": source_id, "source_term": source_term, "error": str(error)}

        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        for done, (index, result) in enumerate(run_concurrently(items, worker, self.settings.max_workers), start=1):
            results[index] = result
            if done % 25 == 0 or done == len(items):
                logging.info("Processed %d / %d terms", done, len(items))
        return [r for r in results if r is not None]


def results_to_frames(results: List[Dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the final parents frame (one row per source/parent) and the pool debug frame."""
    parent_rows = []
    pools = []
    for result in results:
        if "error" in result:
            continue
        pool = result["pool"]
        pools.append(pool)
        parent_names = dict(zip(pool["matched_concept_id"], pool["matched_concept_name"]))
        for parent_id in result["parent_concept_ids"]:
            parent_rows.append(
                {
                    "source_concept_id": result["source_concept_id"],
                    "source_term": result["source_term"],
                    "parent_concept_id": parent_id,
                    "parent_concept_name": parent_names.get(parent_id, ""),
                    "relationship": result["relationships"].get(parent_id, ""),
                    "rationale": result["rationale"],
                }
            )
    parents = pd.DataFrame(
        parent_rows,
        columns=[
            "source_concept_id",
            "source_term",
            "parent_concept_id",
            "parent_concept_name",
            "relationship",
            "rationale",
        ],
    )
    pool_df = pd.concat(pools, ignore_index=True) if pools else pd.DataFrame(columns=POOL_COLUMNS)
    return parents, pool_df
