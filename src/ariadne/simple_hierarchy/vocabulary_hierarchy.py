from typing import Dict, Iterable, List, Set, Tuple

from sqlalchemy import bindparam, create_engine, text

from ariadne.utils.utils import get_environment_variable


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


def lowest_level_concepts(concept_ids: Iterable[int], pairs: Set[Tuple[int, int]]) -> List[int]:
    """Drops every concept that has a descendant among ``concept_ids`` (``pairs`` are ancestor/descendant)."""
    ids = list(dict.fromkeys(int(i) for i in concept_ids))
    members = set(ids)
    has_descendant = {ancestor for ancestor, descendant in pairs if ancestor in members and descendant in members}
    return [i for i in ids if i not in has_descendant]
