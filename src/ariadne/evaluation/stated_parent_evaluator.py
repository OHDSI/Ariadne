"""Evaluate selected stated parents against the proximal primitive parents of held-out SNOMED concepts.

For a held-out concept the reference is its proximal primitive parent set: the most specific
primitive ancestors (within the allowed parent set) in the inferred hierarchy. The allowed set is
the primitive descendants of ``root_concept_id`` (Clinical finding) or, for sources without any,
of ``situation_root_concept_id`` (Situation with explicit context). Outcomes:

- ``exact``: the selected parents equal the reference set.
- ``partial``: at least one reference parent selected; every other selected parent is an ancestor
  of a reference parent.
- ``too_general``: every selected parent is a proper ancestor of a reference parent. The classifier
  places the concept too high but not in the wrong branch.
- ``wrong``: at least one selected parent is not an ancestor-or-self of any reference parent, so the
  classifier can place the concept in the wrong branch.
- ``no_reference``: the source has no primitive ancestor in either allowed set or no OMOP concept_id.
- ``no_selection``: no parent was selected (see ``error_type`` in the selections).

``reference_semantic_tag`` is the source concept's own tag (disorder / finding / situation), to compare
with the predicted ``semantic_tag``.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import psycopg

from ariadne.hierarchy.parent_selector import (
    PrimitiveAncestry,
    fetch_primitive_ancestry,
    proximal_primitive_parents,
)
from ariadne.hierarchy.semantic_tagger import fetch_concept_info
from ariadne.utils.settings import ParentSelectionConfig

OUTCOMES = ["exact", "partial", "too_general", "wrong", "no_reference", "no_selection"]


def _concept_id(value) -> int | None:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isnan(value) and float(value).is_integer():
        return int(value)
    return None


def _parent_ids(value) -> set[int]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {int(float(v)) for v in str(value).split(";") if v.strip()}


def classify_parents(predicted: set[int], expected: set[int], ancestry: PrimitiveAncestry) -> str:
    """Classify a selected parent set against the reference proximal primitive parents."""
    if not expected:
        return "no_reference"
    if predicted == expected:
        return "exact"

    def covers(parent_id: int) -> bool:
        return any(parent_id == e or ancestry.is_ancestor(parent_id, e) for e in expected)

    if not all(covers(p) for p in predicted):
        return "wrong"
    return "partial" if predicted & expected else "too_general"


def evaluate_stated_parents(
    selections: pd.DataFrame,
    conn: psycopg.Connection,
    schema: str,
    settings: ParentSelectionConfig,
) -> pd.DataFrame:
    """Compare ``select_stated_parents_llm`` selections with the held-out concepts' proximal primitive parents.

    Args:
        selections: One row per source with ``source_concept_id``, ``source_term``,
            ``selected_parent_concept_ids`` (``;``-separated), ``selected_parent_concept_names`` and,
            optionally, ``semantic_tag``.
        conn: Open psycopg connection to the vocabulary database.
        schema: OHDSI Vocabularies schema name.
        settings: ``config.hierarchy.parent_selection``.

    Returns:
        One row per source with the predicted and reference semantic tag, selected and reference
        parents and the outcome.
    """
    source_ids = [cid for value in selections["source_concept_id"] if (cid := _concept_id(value)) is not None]
    ancestry = fetch_primitive_ancestry(source_ids, conn, schema, settings)
    without_reference = [cid for cid in source_ids if not proximal_primitive_parents(cid, ancestry)]
    situation_ancestry = None
    if without_reference and settings.situation_root_concept_id:
        situation_settings = replace(settings, root_concept_id=settings.situation_root_concept_id)
        situation_ancestry = fetch_primitive_ancestry(without_reference, conn, schema, situation_settings)
    info = fetch_concept_info(source_ids, conn, schema)

    rows = []
    for row in selections.itertuples(index=False):
        cid = _concept_id(row.source_concept_id)
        used = ancestry
        expected = proximal_primitive_parents(cid, ancestry) if cid is not None else []
        if not expected and cid is not None and situation_ancestry is not None:
            used = situation_ancestry
            expected = proximal_primitive_parents(cid, situation_ancestry)
        expected_ids = {c.concept_id for c in expected}
        selected = _parent_ids(row.selected_parent_concept_ids)
        if not expected_ids:
            outcome = "no_reference"
        elif not selected:
            outcome = "no_selection"
        else:
            outcome = classify_parents(selected, expected_ids, used)
        rows.append(
            {
                "source_concept_id": row.source_concept_id,
                "source_term": row.source_term,
                "semantic_tag": getattr(row, "semantic_tag", ""),
                "reference_semantic_tag": info[cid].semantic_tag if cid in info else "",
                "selected_parents": row.selected_parent_concept_names,
                "reference_parent_ids": ";".join(str(c.concept_id) for c in expected),
                "reference_parents": "; ".join(c.concept_name for c in expected),
                "outcome": outcome,
            }
        )
    return pd.DataFrame(rows)
