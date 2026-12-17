"""
Top-down hierarchy placement with a decision model only.

Starting below a root concept (e.g. SNOMED "Clinical finding"), every child is asked whether it subsumes the new
concept. Passing children (P > ``descend_threshold``) are expanded in turn; the traversal stops where no children
pass. A passing concept without a passing child becomes a parent if P > ``accept_threshold``; otherwise the
nearest ancestor on its path with P > ``accept_threshold`` is used instead.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.gen_ai_api import DecisionModelApiError, get_decision_model_response
from ariadne.utils.settings import TopDownHierarchySettings

logger = logging.getLogger(__name__)

PARENT_COLUMNS = ["source_concept_id", "source_term", "parent_concept_id", "parent_concept_name", "rationale"]
NODE_COLUMNS = [
    "source_concept_id",
    "concept_id",
    "concept_name",
    "parent_concept_id",
    "depth",
    "probability",
    "passed",
]


class TopDownHierarchyError(Exception):
    """Raised when the decision model call fails or returns an unusable answer."""


def select_parents(
    probabilities: Mapping[int, float],
    edges: Iterable[Tuple[int, int]],
    root_id: int,
    descend_threshold: float,
    accept_threshold: Optional[float] = None,
) -> List[int]:
    """Parents given the scored nodes. The traversal reaches nodes from the root through nodes with
    P > ``descend_threshold``. Each reached node without a reached child (a leaf of the traversal) is a parent if
    P > ``accept_threshold``; otherwise, walking up through reached nodes, the nearest ancestor on each path with
    P > ``accept_threshold`` is used. Selected concepts that are ancestors of other selected concepts are dropped.

    ``edges`` are all ``(parent, child)`` links seen, also to children that were only asked about under another
    parent. Unscored nodes never pass. ``accept_threshold`` defaults to ``descend_threshold``."""
    if accept_threshold is None:
        accept_threshold = descend_threshold
    children: Dict[int, List[int]] = {}
    for parent, child in edges:
        children.setdefault(parent, []).append(child)
    passed: List[int] = []
    seen: Set[int] = {root_id}
    queue = [root_id]
    while queue:
        node = queue.pop(0)
        for child in children.get(node, []):
            if child not in seen and probabilities.get(child, 0.0) > descend_threshold:
                seen.add(child)
                passed.append(child)
                queue.append(child)
    passed_set = set(passed)
    reached_parents: Dict[int, List[int]] = {}
    for parent, child in edges:
        if child in passed_set and (parent in passed_set or parent == root_id):
            reached_parents.setdefault(child, []).append(parent)

    def ancestors(node: int) -> Set[int]:
        found: Set[int] = set()
        stack = list(reached_parents.get(node, []))
        while stack:
            current = stack.pop()
            if current not in found and current != root_id:
                found.add(current)
                stack.extend(reached_parents.get(current, []))
        return found

    selected: Set[int] = set()
    for leaf in (c for c in passed if not any(g in passed_set for g in children.get(c, []))):
        stack, visited = [leaf], set()
        while stack:
            node = stack.pop()
            if node in visited or node == root_id:
                continue
            visited.add(node)
            if probabilities.get(node, 0.0) > accept_threshold:
                selected.add(node)
            else:
                stack.extend(reached_parents.get(node, []))
    redundant = set().union(*(ancestors(s) for s in selected)) if selected else set()
    return sorted(selected - redundant)


class TopDownHierarchyMapper:
    """Places new concepts in the hierarchy top-down using a decision model.

    Args:
        hierarchy: Provides ``children(parent_ids, filter)``, ``parents(ids, filter)``, ``synonyms(ids)``,
            ``concept_names(ids)`` and ``descendant_ids(id)``.
        settings: Workflow settings (the decision model itself comes from the ``DECISION_MODEL*`` env vars).
    """

    def __init__(self, hierarchy, settings: TopDownHierarchySettings):
        self.hierarchy = hierarchy
        self.settings = settings
        self.responses_folder = Path(settings.output_folder) / "responses"
        self.responses_folder.mkdir(parents=True, exist_ok=True)
        self._children_cache: Dict[int, List[Tuple[int, str, int]]] = {}
        self._parents_cache: Dict[int, List[str]] = {}
        self._synonyms_cache: Dict[int, List[str]] = {}
        self._root_name: Optional[str] = None

    def _children(self, ids: Iterable[int]) -> Dict[int, List[Tuple[int, str, int]]]:
        missing = sorted({int(i) for i in ids} - self._children_cache.keys())
        if missing:
            self._children_cache.update(self.hierarchy.children(missing, self.settings.filter))
        return self._children_cache

    def _parents(self, ids: Iterable[int]) -> Dict[int, List[str]]:
        missing = sorted({int(i) for i in ids} - self._parents_cache.keys())
        if missing:
            self._parents_cache.update(self.hierarchy.parents(missing, self.settings.filter))
        return self._parents_cache

    def _synonyms(self, ids: Iterable[int]) -> Dict[int, List[str]]:
        missing = sorted({int(i) for i in ids} - self._synonyms_cache.keys())
        if missing:
            self._synonyms_cache.update(self.hierarchy.synonyms(missing))
        return self._synonyms_cache

    def _synonym_list(self, concept_id: int, name: str) -> List[str]:
        synonyms = [s for s in self._synonyms_cache.get(concept_id, []) if s.lower() != name.lower()]
        return synonyms[: self.settings.max_synonyms]

    @staticmethod
    def _fill(template: str, name: str) -> str:
        return template.replace("{name}", name)

    def _candidate_description(self, concept_id: int, name: str, excluded: Set[int]) -> str:
        parts = [f"Candidate ancestor: {name}"]
        synonyms = self._synonym_list(concept_id, name)
        if synonyms:
            parts.append("Synonyms: " + "; ".join(synonyms))
        parents = self._parents_cache.get(concept_id, [])
        if parents:
            parts.append("Direct parents: " + "; ".join(parents))
        if self.settings.max_grandchild_names:
            # Children are sorted by descendant count, so these are the largest subtrees
            subtypes = [n for c, n, _ in self._children_cache.get(concept_id, []) if c not in excluded]
            if subtypes:
                parts.append("Example subtypes: " + "; ".join(subtypes[: self.settings.max_grandchild_names]))
        return "\n".join(parts)

    def _instructions(self, concept_id: int, name: str, excluded: Set[int]) -> str:
        sections = [
            self._fill(self.settings.question, name),
            self._fill(self.settings.guidance, name),
            self._candidate_description(concept_id, name, excluded),
        ]
        return "\n\n".join(section.strip() for section in sections if section and section.strip())

    def build_request(self, source_term: str, candidates: Sequence[Tuple[int, str, str]]) -> Dict[str, Any]:
        """The System One request body: one independent Noul question per candidate parent.

        Args:
            source_term: The term to place.
            candidates: ``(concept_id, concept_name, instructions)`` per candidate parent.
        """
        questions = {
            f"c{concept_id}": {
                "type": "noul",
                "instructions": instructions,
                "criteria": {
                    "true": self._fill(self.settings.criteria_true, name).strip(),
                    "false": self._fill(self.settings.criteria_false, name).strip(),
                },
            }
            for concept_id, name, instructions in candidates
        }
        return {"state": {"source_term": source_term}, "questions": questions}

    @staticmethod
    def parse_response(response: Mapping[str, Any], concept_ids: Sequence[int]) -> Dict[int, float]:
        """``{concept_id: P(subsumes)}`` from a System One response with one Noul answer per concept."""
        probabilities: Dict[int, float] = {}
        for concept_id in concept_ids:
            try:
                probability = float(response["answers"][f"c{concept_id}"]["noul"])
            except (KeyError, TypeError, ValueError) as e:
                raise TopDownHierarchyError(f"Unexpected decision model response for {concept_id}: {e}") from e
            if not 0.0 <= probability <= 1.0:
                raise TopDownHierarchyError(f"Noul value out of range for {concept_id}: {probability}")
            probabilities[concept_id] = probability
        return probabilities

    def _cache_file(self, source_id: Any, parent_id: int, request: Mapping[str, Any]) -> Path:
        # Keyed on the full request, so changing the prompt templates or context invalidates the cache
        digest = hashlib.md5(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        return self.responses_folder / f"response_{source_id}_{parent_id}_{digest}.json"

    @staticmethod
    def _input_file(cache_file: Path) -> Path:
        return cache_file.with_name("input_" + cache_file.name.removeprefix("response_"))

    def _fetch(self, cache_file: Path, request: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            # Older cache files hold the raw response without the debugging wrapper
            return (cached["response"] if "response" in cached else cached), True
        # Written before the call, so the input of failed calls can be inspected too
        self._input_file(cache_file).write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            response = get_decision_model_response(
                request["state"],
                request["questions"],
                timeout_seconds=self.settings.timeout_seconds,
                max_retries=self.settings.max_retries,
                long_context=self.settings.long_context,
            )
        except DecisionModelApiError as e:
            raise TopDownHierarchyError(str(e)) from e
        return response, False

    @staticmethod
    def _to_json_id(value: Any) -> Any:
        return value.item() if hasattr(value, "item") else value

    def place_concept(
        self,
        source_id: Any,
        source_term: str,
        exclude_concept_ids: Optional[Iterable[int]] = None,
    ) -> Dict[str, Any]:
        """Places one concept. Raises :class:`TopDownHierarchyError` if the decision model fails."""
        settings = self.settings
        root_id = int(settings.root_concept_id)
        excluded = {int(i) for i in (exclude_concept_ids or [])}
        visited: Set[int] = {root_id}
        if self._root_name is None:
            self._root_name = self.hierarchy.concept_names([root_id]).get(root_id, "")
        names: Dict[int, str] = {root_id: self._root_name}
        nodes: List[Dict[str, Any]] = []
        edges: List[Tuple[int, int]] = []
        stats = {"n_requests": 0, "n_cached": 0, "input_tokens": 0, "output_tokens": 0}
        frontier = [root_id]
        depth = 1

        while frontier:
            children = self._children(frontier)
            tasks: List[Tuple[int, List[Tuple[int, str]]]] = []
            for parent_id in frontier:
                fresh = []
                for child_id, child_name, _ in children.get(parent_id, []):
                    if child_id in excluded:
                        continue
                    edges.append((parent_id, child_id))
                    if child_id not in visited:
                        visited.add(child_id)
                        names[child_id] = child_name
                        fresh.append((child_id, child_name))
                size = settings.max_children_per_request
                tasks.extend((parent_id, fresh[i : i + size]) for i in range(0, len(fresh), size))
            if not tasks:
                break

            asked = sorted({child_id for _, chunk in tasks for child_id, _ in chunk})
            self._children(asked)
            self._parents(asked)
            self._synonyms(asked)
            requests = [
                self.build_request(source_term, [(c, n, self._instructions(c, n, excluded)) for c, n in chunk])
                for _, chunk in tasks
            ]
            cache_files = [
                self._cache_file(source_id, parent_id, request) for (parent_id, _), request in zip(tasks, requests)
            ]

            def worker(index: int):
                return self._fetch(cache_files[index], requests[index])

            responses: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
            for index, (response, from_cache) in run_concurrently(
                list(range(len(tasks))), worker, settings.max_workers
            ):
                responses[index] = response
                if from_cache:
                    stats["n_cached"] += 1
                    continue
                stats["n_requests"] += 1
                usage = response.get("usage") or {}
                stats["input_tokens"] += int(usage.get("input_tokens") or 0)
                stats["output_tokens"] += int(usage.get("output_tokens") or 0)

            next_frontier: List[int] = []
            for index, (parent_id, chunk) in enumerate(tasks):
                probabilities = self.parse_response(responses[index], [c for c, _ in chunk])
                # Written only after a successful parse, so malformed answers are never cached
                if not cache_files[index].exists():
                    cached = {
                        "source_concept_id": self._to_json_id(source_id),
                        "source_term": source_term,
                        "parent_concept_id": parent_id,
                        "parent_concept_name": names.get(parent_id),
                        "candidates": sorted(
                            (
                                {"concept_id": c, "concept_name": n, "probability": probabilities[c]}
                                for c, n in chunk
                            ),
                            key=lambda candidate: -candidate["probability"],
                        ),
                        "response": responses[index],
                    }
                    cache_files[index].write_text(json.dumps(cached, indent=2, ensure_ascii=False), encoding="utf-8")
                for child_id, child_name in chunk:
                    probability = probabilities[child_id]
                    passed = probability > settings.descend_threshold
                    nodes.append(
                        {
                            "concept_id": child_id,
                            "concept_name": child_name,
                            "parent_concept_id": parent_id,
                            "depth": depth,
                            "probability": probability,
                            "passed": passed,
                        }
                    )
                    if passed:
                        next_frontier.append(child_id)
            logger.info("%s depth %d: asked %d concepts, %d passed", source_term, depth, len(asked), len(next_frontier))
            frontier = next_frontier
            depth += 1

        probabilities = {n["concept_id"]: n["probability"] for n in nodes}
        parents = select_parents(
            probabilities, edges, root_id, settings.descend_threshold, settings.accept_threshold
        )
        cost = (
            stats["input_tokens"] * settings.input_cost_per_million
            + stats["output_tokens"] * settings.output_cost_per_million
        ) / 1_000_000
        return {
            "source_concept_id": source_id,
            "source_term": source_term,
            "parent_concept_ids": parents,
            "parent_concept_names": {p: names[p] for p in parents},
            "nodes": nodes,
            "edges": edges,
            "root_concept_id": root_id,
            "n_requests": stats["n_requests"],
            "n_cached": stats["n_cached"],
            "rationale": (
                f"Top-down decision model, descend threshold {settings.descend_threshold}, "
                f"accept threshold {settings.accept_threshold}"
            ),
            "cost": cost,
        }

    def map_terms(
        self,
        terms: pd.DataFrame,
        source_id_column: str = "source_concept_id",
        source_term_column: str = "source_term",
    ) -> List[Dict[str, Any]]:
        """Places every term sequentially (requests within a tree level run concurrently). Terms that fail get
        ``error`` set and are skipped on output; their completed requests stay cached."""
        results = []
        items = list(zip(terms[source_id_column], terms[source_term_column]))
        for done, (source_id, source_term) in enumerate(items, start=1):
            try:
                exclude = (
                    self.hierarchy.descendant_ids(source_id) if self.settings.exclude_source_and_descendants else set()
                )
                results.append(self.place_concept(source_id, source_term, exclude))
            except Exception as error:
                logger.warning("Failed to place '%s': %s", source_term, error)
                results.append({"source_concept_id": source_id, "source_term": source_term, "error": str(error)})
            if done % 10 == 0 or done == len(items):
                logger.info("Processed %d / %d terms", done, len(items))
        return results


def results_to_frames(results: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the parents frame (one row per source/parent) and the nodes frame (every asked concept)."""
    parent_rows = []
    node_rows = []
    for result in results:
        if "error" in result:
            continue
        for parent_id in result["parent_concept_ids"]:
            parent_rows.append(
                {
                    "source_concept_id": result["source_concept_id"],
                    "source_term": result["source_term"],
                    "parent_concept_id": parent_id,
                    "parent_concept_name": result["parent_concept_names"][parent_id],
                    "rationale": result["rationale"],
                }
            )
        node_rows.extend({"source_concept_id": result["source_concept_id"], **node} for node in result["nodes"])
    return pd.DataFrame(parent_rows, columns=PARENT_COLUMNS), pd.DataFrame(node_rows, columns=NODE_COLUMNS)
