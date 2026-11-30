"""Evaluate selected parents against the parents of held-out SNOMED concepts.

Two references are supported:

- ``proximal_primitive``: the most specific primitive ancestors (within the allowed parent set) in the
  inferred hierarchy. Used for stated parents that feed the RF2 export and classifier.
- ``direct``: the direct (inferred) parents within the allowed parent set. Used for
  ``llm_parent_selection`` with ``parent_scope: any``, where the selected parents are final.

Outcomes:

- ``exact``: the selected parents equal the reference set.
- ``partial``: at least one reference parent selected; every other selected parent is an ancestor
  of a reference parent.
- ``too_general``: every selected parent is a proper ancestor of a reference parent. The classifier
  places the concept too high but not in the wrong branch.
- ``wrong``: at least one selected parent is not an ancestor-or-self of any reference parent, so the
  classifier can place the concept in the wrong branch.
- ``no_reference``: the source has no primitive ancestor in the allowed set (e.g. a situation) or
  no OMOP concept_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import psycopg

from ariadne.hierarchy.llm_parent_selector import CandidateVocabulary, fetch_direct_parents
from ariadne.hierarchy.parent_selector import (
    PrimitiveAncestry,
    fetch_primitive_ancestry,
    proximal_primitive_parents,
)
from ariadne.utils.settings import LlmParentSelectionConfig, ParentSelectionConfig

OUTCOMES = ["exact", "partial", "too_general", "wrong", "no_reference"]
REFERENCES = ("proximal_primitive", "direct")


def _concept_id(key) -> int | None:
    return int(key) if isinstance(key, (int, np.integer)) else None


def classify_parents(
    predicted: set[int], expected: set[int], ancestry: PrimitiveAncestry | CandidateVocabulary
) -> str:
    """Classify a selected parent set against the reference parents."""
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
    details: pd.DataFrame,
    conn: psycopg.Connection,
    schema: str,
    settings: ParentSelectionConfig | LlmParentSelectionConfig,
    reference: str | None = None,
) -> pd.DataFrame:
    """Compare selected parents with the held-out concepts' reference parents.

    Args:
        details: Details from ``build_stated_parents_map`` or ``build_llm_parents_map``.
        reference: ``"proximal_primitive"`` or ``"direct"``. Defaults to ``"direct"`` when
            ``settings.parent_scope == "any"``, else ``"proximal_primitive"``.

    Returns:
        One row per source with selected and reference parents and the outcome.
    """
    selected = details.groupby("source_concept_id", sort=False).agg(
        source_term=("source_term", "first"),
        parent_ids=("parent_concept_id", lambda s: set(int(v) for v in s)),
        parent_names=("parent_concept_name", lambda s: "; ".join(s)),
    )
    source_ids = [cid for key in selected.index if (cid := _concept_id(key)) is not None]
    if reference is None:
        reference = "direct" if getattr(settings, "parent_scope", "primitive") == "any" else "proximal_primitive"
    if reference == "direct":
        ancestry, reference_parents = fetch_direct_parents(source_ids, conn, schema, settings)
    elif reference == "proximal_primitive":
        ancestry = fetch_primitive_ancestry(source_ids, conn, schema, settings)
        reference_parents = {cid: proximal_primitive_parents(cid, ancestry) for cid in source_ids}
    else:
        raise ValueError(f"reference must be one of {REFERENCES}, got {reference!r}.")

    rows = []
    for key, row in selected.iterrows():
        cid = _concept_id(key)
        expected = reference_parents.get(cid, []) if cid is not None else []
        rows.append(
            {
                "source_concept_id": key,
                "source_term": row["source_term"],
                "selected_parents": row["parent_names"],
                "reference_parents": "; ".join(c.concept_name for c in expected),
                "outcome": classify_parents(row["parent_ids"], {c.concept_id for c in expected}, ancestry),
            }
        )
    return pd.DataFrame(rows)
