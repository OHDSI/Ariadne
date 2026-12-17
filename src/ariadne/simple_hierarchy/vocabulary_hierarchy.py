from typing import Any, Dict, Iterable, List, Set, Tuple

from sqlalchemy import bindparam, create_engine, text

from ariadne.utils.settings import ConceptFilterSettings
from ariadne.utils.utils import get_environment_variable

ENGLISH_LANGUAGE_CONCEPT_ID = 4180186
_IN_CLAUSE_CHUNK = 500


class VocabularyHierarchy:
    """Read-only access to ``concept_ancestor`` / ``concept`` in the OMOP vocabulary database."""

    def __init__(self) -> None:
        self._engine = create_engine(get_environment_variable("VOCAB_CONNECTION_STRING"))
        self._schema = get_environment_variable("VOCAB_SCHEMA")

    def _query(self, sql: str, **params):
        statement = text(sql.format(schema=self._schema))
        expanding = [bindparam(name, expanding=True) for name, value in params.items() if isinstance(value, list)]
        if expanding:
            statement = statement.bindparams(*expanding)
        with self._engine.connect() as connection:
            return connection.execute(statement, params).fetchall()

    def descendant_ids(self, concept_id: int) -> Set[int]:
        """The concept itself and all of its descendants."""
        rows = self._query(
            "SELECT descendant_concept_id FROM {schema}.concept_ancestor WHERE ancestor_concept_id = :concept_id",
            concept_id=int(concept_id),
        )
        return {int(r[0]) for r in rows} | {int(concept_id)}

    def ancestors(self, concept_ids: Iterable[int], max_levels: int) -> Dict[int, str]:
        """Standard, valid ancestors (1..max_levels up) of any of the concepts, as ``{ancestor_id: name}``."""
        ids = sorted({int(i) for i in concept_ids})
        if not ids or max_levels < 1:
            return {}
        rows = self._query(
            "SELECT DISTINCT c.concept_id, c.concept_name "
            "FROM {schema}.concept_ancestor ca JOIN {schema}.concept c ON c.concept_id = ca.ancestor_concept_id "
            "WHERE ca.descendant_concept_id IN :ids AND ca.min_levels_of_separation BETWEEN 1 AND :max_levels "
            "AND c.standard_concept = 'S' AND c.invalid_reason IS NULL",
            ids=ids,
            max_levels=int(max_levels),
        )
        return {int(r[0]): r[1] for r in rows}

    def ancestor_descendant_pairs(self, concept_ids: Iterable[int]) -> Set[Tuple[int, int]]:
        """All ``(ancestor_id, descendant_id)`` pairs, at any level, where both are in ``concept_ids``."""
        ids = sorted({int(i) for i in concept_ids})
        if len(ids) < 2:
            return set()
        rows = self._query(
            "SELECT ancestor_concept_id, descendant_concept_id FROM {schema}.concept_ancestor "
            "WHERE ancestor_concept_id IN :ids AND descendant_concept_id IN :ids "
            "AND ancestor_concept_id <> descendant_concept_id",
            ids=ids,
        )
        return {(int(r[0]), int(r[1])) for r in rows}

    @staticmethod
    def _filter_clauses(concept_filter: ConceptFilterSettings, params: Dict[str, Any]) -> str:
        """SQL conditions (on alias ``c``, each prefixed with AND) implementing a :class:`ConceptFilterSettings`."""
        sql = " AND c.invalid_reason IS NULL"
        explicit = [v for v in concept_filter.standard_concept if v != "None"]
        include_null = "None" in concept_filter.standard_concept
        if explicit and include_null:
            sql += " AND (c.standard_concept IN :standard_concept OR c.standard_concept IS NULL)"
        elif explicit:
            sql += " AND c.standard_concept IN :standard_concept"
        else:
            sql += " AND c.standard_concept IS NULL"
        if explicit:
            params["standard_concept"] = explicit
        for column, name, values, negate in (
            ("domain_id", "domain_ids", concept_filter.domain_ids, False),
            ("vocabulary_id", "vocabulary_ids", concept_filter.vocabulary_ids, False),
            ("concept_class_id", "concept_class_ids", concept_filter.concept_class_ids, False),
            ("concept_class_id", "exclude_concept_class_ids", concept_filter.exclude_concept_class_ids, True),
            ("vocabulary_id", "exclude_vocabulary_ids", concept_filter.exclude_vocabulary_ids, True),
        ):
            if values:
                sql += f" AND c.{column} {'NOT IN' if negate else 'IN'} :{name}"
                params[name] = list(values)
        return sql

    def children(
        self, parent_ids: Iterable[int], concept_filter: ConceptFilterSettings
    ) -> Dict[int, List[Tuple[int, str, int]]]:
        """Direct children (``min_levels_of_separation = 1``) passing the filter, as
        ``{parent_id: [(id, name, descendant_count)]}``, sorted by descendant count (highest first), then name.
        Descendants are counted over the full hierarchy, unfiltered. Every requested parent has an entry."""
        ids = sorted({int(i) for i in parent_ids})
        result: Dict[int, List[Tuple[int, str, int]]] = {i: [] for i in ids}
        for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
            params: Dict[str, Any] = {"parent_ids": ids[start : start + _IN_CLAUSE_CHUNK]}
            filter_sql = self._filter_clauses(concept_filter, params)
            rows = self._query(
                "SELECT ca.ancestor_concept_id, c.concept_id, c.concept_name, "
                "(SELECT COUNT(*) FROM {schema}.concept_ancestor d "
                "WHERE d.ancestor_concept_id = c.concept_id AND d.descendant_concept_id <> c.concept_id) "
                "FROM {schema}.concept_ancestor ca JOIN {schema}.concept c ON c.concept_id = ca.descendant_concept_id "
                "WHERE ca.ancestor_concept_id IN :parent_ids AND ca.min_levels_of_separation = 1" + filter_sql,
                **params,
            )
            for parent_id, child_id, child_name, n_descendants in rows:
                result[int(parent_id)].append((int(child_id), child_name, int(n_descendants or 0)))
        for children in result.values():
            children.sort(key=lambda child: (-child[2], child[1], child[0]))
        return result

    def parents(self, concept_ids: Iterable[int], concept_filter: ConceptFilterSettings) -> Dict[int, List[str]]:
        """Names of the direct parents passing the filter, as ``{concept_id: [name, ...]}`` sorted by name."""
        ids = sorted({int(i) for i in concept_ids})
        result: Dict[int, List[str]] = {i: [] for i in ids}
        for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
            params: Dict[str, Any] = {"child_ids": ids[start : start + _IN_CLAUSE_CHUNK]}
            filter_sql = self._filter_clauses(concept_filter, params)
            rows = self._query(
                "SELECT ca.descendant_concept_id, c.concept_name "
                "FROM {schema}.concept_ancestor ca JOIN {schema}.concept c ON c.concept_id = ca.ancestor_concept_id "
                "WHERE ca.descendant_concept_id IN :child_ids AND ca.min_levels_of_separation = 1" + filter_sql,
                **params,
            )
            for child_id, parent_name in rows:
                result[int(child_id)].append(parent_name)
        for names in result.values():
            names.sort()
        return result

    def direct_parents(self, concept_ids: Iterable[int]) -> Dict[int, List[str]]:
        """Names of the standard, valid direct parents as ``{concept_id: [name, ...]}`` sorted by name."""
        ids = sorted({int(i) for i in concept_ids})
        result: Dict[int, List[str]] = {i: [] for i in ids}
        if not ids:
            return result
        rows = self._query(
            "SELECT ca.descendant_concept_id, c.concept_name "
            "FROM {schema}.concept_ancestor ca JOIN {schema}.concept c ON c.concept_id = ca.ancestor_concept_id "
            "WHERE ca.descendant_concept_id IN :ids AND ca.min_levels_of_separation = 1 "
            "AND c.standard_concept = 'S' AND c.invalid_reason IS NULL",
            ids=ids,
        )
        for child_id, parent_name in rows:
            result[int(child_id)].append(parent_name)
        for names in result.values():
            names.sort()
        return result

    def synonyms(self, concept_ids: Iterable[int]) -> Dict[int, List[str]]:
        """English synonyms per concept (``{concept_id: [synonym, ...]}``, sorted)."""
        ids = sorted({int(i) for i in concept_ids})
        result: Dict[int, List[str]] = {i: [] for i in ids}
        for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
            rows = self._query(
                "SELECT concept_id, concept_synonym_name FROM {schema}.concept_synonym "
                "WHERE concept_id IN :ids AND language_concept_id = " + str(ENGLISH_LANGUAGE_CONCEPT_ID),
                ids=ids[start : start + _IN_CLAUSE_CHUNK],
            )
            for concept_id, synonym in rows:
                result[int(concept_id)].append(synonym)
        for synonyms in result.values():
            synonyms.sort()
        return result

    def concept_names(self, concept_ids: Iterable[int]) -> Dict[int, str]:
        """``{concept_id: concept_name}`` for the given concepts."""
        ids = sorted({int(i) for i in concept_ids})
        if not ids:
            return {}
        rows = self._query(
            "SELECT concept_id, concept_name FROM {schema}.concept WHERE concept_id IN :ids", ids=ids
        )
        return {int(r[0]): r[1] for r in rows}

    def ancestors_under_root(self, concept_ids: Iterable[int], root_id: int) -> List[Tuple[int, int, str, int]]:
        """Every concept's ancestors that lie within the root's subtree (including the concept itself and the root),
        as ``(concept_id, ancestor_id, ancestor_name, min_levels_of_separation)``."""
        ids = sorted({int(i) for i in concept_ids})
        result: List[Tuple[int, int, str, int]] = []
        for start in range(0, len(ids), _IN_CLAUSE_CHUNK):
            rows = self._query(
                "SELECT ca.descendant_concept_id, ca.ancestor_concept_id, c.concept_name, ca.min_levels_of_separation "
                "FROM {schema}.concept_ancestor ca "
                "JOIN {schema}.concept c ON c.concept_id = ca.ancestor_concept_id "
                "JOIN {schema}.concept_ancestor r "
                "ON r.descendant_concept_id = ca.ancestor_concept_id AND r.ancestor_concept_id = :root_id "
                "WHERE ca.descendant_concept_id IN :ids",
                ids=ids[start : start + _IN_CLAUSE_CHUNK],
                root_id=int(root_id),
            )
            result.extend((int(r[0]), int(r[1]), r[2], int(r[3])) for r in rows)
        return result


def lowest_level_concepts(concept_ids: Iterable[int], pairs: Set[Tuple[int, int]]) -> List[int]:
    """Drops every concept that has a descendant among ``concept_ids`` (``pairs`` are ancestor/descendant)."""
    ids = list(dict.fromkeys(int(i) for i in concept_ids))
    members = set(ids)
    has_descendant = {ancestor for ancestor, descendant in pairs if ancestor in members and descendant in members}
    return [i for i in ids if i not in has_descendant]
