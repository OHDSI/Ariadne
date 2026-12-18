"""Evaluate where classification placed re-created held-out SNOMED concepts.

Each held-out concept is re-created from its selected primitive parents and predicted attributes,
classified against a release that still contains the original, and labelled by where the
generated concept landed relative to the original:

- ``equivalent``: the original is in the generated concept's equivalence group.
- ``broad``: the generated concept is broader; the original sits below it (definition too general).
- ``narrow``: the generated concept is narrower; it sits below the original (definition too specific).
- ``unrelated``: neither is an ancestor of the other.
- ``not_classified``: no generated concept (nothing was exported for the source).
- ``no_reference``: the original is not an active concept in the release.

``distance`` counts hierarchy levels between the two (0 for ``equivalent``, 1 for a direct
parent/child). ``success`` means ``equivalent`` for fully defined originals. Primitive originals can
never be equivalent to a sufficiently defined concept, so their best result is ``broad`` at distance
1 with the original's parents.

All comparisons navigate merged equivalence nodes (see
:class:`~ariadne.hierarchy.classifier.ClassifiedHierarchy`), never raw *Is a* rows.
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd

from ariadne.hierarchy.classifier import ClassifiedHierarchy

LABELS = ["equivalent", "broad", "narrow", "unrelated", "not_classified", "no_reference"]


def _norm_id(value) -> str:
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return text[:-2] if text.endswith(".0") else text


def place_concept(hierarchy: ClassifiedHierarchy, generated_id: str, original_code: str) -> tuple[str, int | None]:
    """Label where *generated_id* landed relative to *original_code*.

    Returns:
        ``(label, distance)``; distance is ``None`` for ``unrelated``.
    """
    node = hierarchy.node(generated_id)
    if original_code in node:
        return "equivalent", 0
    levels = hierarchy.levels_up(node, original_code)
    if levels is not None:
        return "narrow", levels
    levels = hierarchy.levels_down(node, original_code)
    if levels is not None:
        return "broad", levels
    return "unrelated", None


def evaluate_classification(
    gold_standard: pd.DataFrame,
    id_map: pd.DataFrame,
    hierarchy: ClassifiedHierarchy,
    names: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Label every held-out concept by where its generated concept was classified.

    Args:
        gold_standard: Held-out concepts with ``source_concept_id``, ``source_concept_code``
            (the original SCTID) and ``source_term``; extra rows per source are ignored.
        id_map: ``export_to_rf2`` ID mapping (``omop_concept_id``, ``synthetic_sctid``).
        hierarchy: The classified hierarchy, built on the same release that contains the originals.
        names: SCTID -> display name.

    Returns:
        One row per held-out concept with the label, distance, success flag, the generated
        concept's SNOMED parents and equivalents (other generated concepts are left out; see
        ``classified_relationships`` for those), and the original's parents in the release.
    """
    names = names or {}
    release = hierarchy.release
    generated = dict(zip(id_map["omop_concept_id"].map(_norm_id), id_map["synthetic_sctid"].map(_norm_id)))
    generated_ids = set(generated.values())

    def joined(codes) -> tuple[str, str]:
        codes = sorted(codes)
        return ";".join(codes), ";".join(names.get(c, c) for c in codes)

    sources = gold_standard.assign(source_concept_id=gold_standard["source_concept_id"].map(_norm_id))
    sources = sources.drop_duplicates("source_concept_id")

    rows = []
    for source in sources.itertuples(index=False):
        source_id, original = source.source_concept_id, _norm_id(source.source_concept_code)
        status = release.definition_status.get(original)
        synth = generated.get(source_id)
        original_parents = release.parents(original) if status else set()

        generated_parents: set[str] = set()
        equivalents: set[str] = set()
        child_count = 0
        if synth is None:
            label, distance = "not_classified", None
        else:
            node = hierarchy.node(synth)
            generated_parents = {m for parent in hierarchy.parents(node) for m in parent if m not in generated_ids}
            equivalents = {m for m in node if m not in generated_ids}
            child_count = len(hierarchy.children(node))
            label, distance = place_concept(hierarchy, synth, original) if status else ("no_reference", None)

        if status == "fully_defined":
            success = label == "equivalent"
        elif status == "primitive":
            success = label == "broad" and distance == 1 and generated_parents == original_parents
        else:
            success = False

        parent_codes, parent_names = joined(generated_parents)
        original_parent_codes, original_parent_names = joined(original_parents)
        equivalent_codes, equivalent_names = joined(equivalents)
        rows.append({
            "source_concept_id": source_id,
            "source_term": source.source_term,
            "source_concept_code": original,
            "original_definition_status": status or "",
            "label": label,
            "distance": distance,
            "success": success,
            "generated_parent_codes": parent_codes,
            "generated_parent_names": parent_names,
            "original_parent_codes": original_parent_codes,
            "original_parent_names": original_parent_names,
            "matched_parent_codes": ";".join(sorted(generated_parents & original_parents)),
            "equivalent_codes": equivalent_codes,
            "equivalent_names": equivalent_names,
            "child_count": child_count,
        })

    result = pd.DataFrame(rows)
    result["distance"] = result["distance"].astype("Int64")
    return result
