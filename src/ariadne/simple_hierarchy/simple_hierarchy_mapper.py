import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from ariadne.simple_hierarchy.llm_parent_reviewer import LlmParentReviewer
from ariadne.simple_hierarchy.vocabulary_hierarchy import lowest_level_concepts
from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.settings import SimpleHierarchySettings

POOL_COLUMNS = ["source_concept_id", "matched_concept_id", "matched_concept_name", "match_rank", "origin", "approved"]


class SimpleHierarchyMapper:
    """Places source terms in the hierarchy: search -> add ancestors -> LLM review -> lowest-level parents.

    Args:
        searcher: Concept searcher with ``search_term(query) -> DataFrame`` (``concept_id``, ``concept_name``).
        hierarchy: Provides ``descendant_ids``, ``ancestors`` and ``ancestor_descendant_pairs``.
        reviewer: The LLM review step.
        settings: Workflow settings.
    """

    def __init__(self, searcher, hierarchy, reviewer: LlmParentReviewer, settings: SimpleHierarchySettings):
        self.searcher = searcher
        self.hierarchy = hierarchy
        self.reviewer = reviewer
        self.settings = settings
        self.search_cache_folder = Path(settings.output_folder) / "search_cache"
        self.search_cache_folder.mkdir(parents=True, exist_ok=True)

    def _search(self, source_id: Any, source_term: str) -> List[Dict[str, Any]]:
        cache_file = self.search_cache_folder / f"search_{source_id}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        hits = self.searcher.search_term(source_term)
        if hits is None:
            raise RuntimeError(f"Vector search failed for '{source_term}'")
        records = [] if hits.empty else hits[["concept_id", "concept_name"]].to_dict("records")
        cache_file.write_text(json.dumps(records, default=int), encoding="utf-8")
        return records

    def build_pool(
        self, source_id: Any, source_term: str, exclude_concept_ids: Optional[Iterable[int]] = None
    ) -> pd.DataFrame:
        """Top similar concepts (minus exclusions) plus their ancestors up to ``max_ancestor_levels`` levels."""
        excluded = {int(i) for i in (exclude_concept_ids or [])}
        rows: Dict[int, Dict[str, Any]] = {}
        for hit in self._search(source_id, source_term):
            concept_id = int(hit["concept_id"])
            if concept_id in excluded or concept_id in rows:
                continue
            if len(rows) >= self.settings.max_candidates:
                break
            rows[concept_id] = {
                "matched_concept_id": concept_id,
                "matched_concept_name": hit["concept_name"],
                "match_rank": len(rows) + 1,
                "origin": "candidate",
            }
        ancestors = self.hierarchy.ancestors(list(rows), self.settings.max_ancestor_levels)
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
                }
        pool = pd.DataFrame(
            list(rows.values()),
            columns=["matched_concept_id", "matched_concept_name", "match_rank", "origin"],
        )
        pool.insert(0, "source_concept_id", source_id)
        return pool

    def map_term(
        self, source_id: Any, source_term: str, exclude_concept_ids: Optional[Iterable[int]] = None
    ) -> Dict[str, Any]:
        pool = self.build_pool(source_id, source_term, exclude_concept_ids)
        approved, rationale, cost = self.reviewer.review(source_id, source_term, pool)
        pairs = self.hierarchy.ancestor_descendant_pairs(approved)
        parents = lowest_level_concepts(approved, pairs)
        pool["approved"] = pool["matched_concept_id"].isin(approved)
        return {
            "source_concept_id": source_id,
            "source_term": source_term,
            "pool": pool,
            "approved_concept_ids": approved,
            "parent_concept_ids": parents,
            "rationale": rationale,
            "cost": cost,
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
                    "rationale": result["rationale"],
                }
            )
    parents = pd.DataFrame(
        parent_rows,
        columns=["source_concept_id", "source_term", "parent_concept_id", "parent_concept_name", "rationale"],
    )
    pool_df = pd.concat(pools, ignore_index=True) if pools else pd.DataFrame(columns=POOL_COLUMNS)
    return parents, pool_df
