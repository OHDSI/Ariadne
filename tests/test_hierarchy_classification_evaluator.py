import pandas as pd
import pytest

from ariadne.evaluation.hierarchy_classification_evaluator import evaluate_classification, place_concept
from ariadne.hierarchy.classifier import ClassifiedHierarchy, ReleaseHierarchy, classified_relationships

# Release: 1 <- 10 <- 20 <- 30,  1 <- 11,  10 <- 40 (primitive)
BASE_IS_A = [("r1", "10", "1"), ("r2", "11", "1"), ("r3", "20", "10"), ("r4", "30", "20"), ("r5", "40", "10")]
STATUS = {"1": "primitive", "10": "primitive", "11": "primitive", "20": "fully_defined",
          "30": "fully_defined", "40": "primitive"}


def make_hierarchy(new=(), removed=(), groups=()):
    release = ReleaseHierarchy(
        is_a=pd.DataFrame(BASE_IS_A, columns=["id", "sourceId", "destinationId"]),
        definition_status=STATUS,
    )
    equiv = pd.DataFrame(
        [(member, f"group-{i}") for i, group in enumerate(groups) for member in group],
        columns=["referencedComponentId", "mapTarget"],
    )
    return ClassifiedHierarchy(
        release,
        pd.DataFrame(list(new), columns=["sourceId", "destinationId"]),
        pd.DataFrame({"id": list(removed)}),
        equiv,
    )


@pytest.mark.parametrize(
    "new, removed",
    [
        # toolkit wrote: generated Is a original
        ([("G", "20")], []),
        # toolkit wrote: original Is a generated, and rerouted the original's edges through it
        ([("20", "G"), ("G", "10"), ("30", "G")], ["r3", "r4"]),
    ],
    ids=["generated_under_original", "original_under_generated"],
)
def test_equivalence_edge_direction_does_not_matter(new, removed):
    hierarchy = make_hierarchy(new=new, removed=removed, groups=[{"G", "20"}])
    id_map = pd.DataFrame({"omop_concept_id": ["500"], "synthetic_sctid": ["G"], "concept_name": ["term"]})

    rels = classified_relationships(hierarchy, id_map)

    assert place_concept(hierarchy, "G", "20") == ("equivalent", 0)
    assert rels.groupby("relationship_id")["target_concept_code"].apply(list).to_dict() == {
        "Is a": ["10"], "Subsumes": ["30"], "Maps to": ["20"],
    }


def test_ancestor_rerouted_through_an_equivalent_generated_concept_is_found():
    # Y is equivalent to 10: the toolkit puts 10 under Y and moves 20 from 10 to Y.
    hierarchy = make_hierarchy(
        new=[("10", "Y"), ("Y", "1"), ("20", "Y"), ("X", "20")],
        removed=["r1", "r3"],
        groups=[{"Y", "10"}],
    )

    assert place_concept(hierarchy, "X", "10") == ("narrow", 2)


@pytest.mark.parametrize(
    "generated, original, expected",
    [
        ("B1", "20", ("broad", 1)),
        ("B1", "30", ("broad", 2)),
        ("N1", "20", ("narrow", 1)),
        ("N2", "20", ("narrow", 2)),
        ("U1", "20", ("unrelated", None)),
    ],
)
def test_broad_narrow_unrelated_with_distance(generated, original, expected):
    hierarchy = make_hierarchy(
        new=[("20", "B1"), ("B1", "10"), ("N1", "20"), ("N2", "30"), ("U1", "11")],
        removed=["r3"],
    )

    assert place_concept(hierarchy, generated, original) == expected


def test_evaluate_classification_labels_and_success():
    hierarchy = make_hierarchy(
        new=[("G", "20"), ("40", "P"), ("P", "10"), ("N", "30"), ("M", "11")],
        removed=["r5"],
        groups=[{"G", "20"}],
    )
    id_map = pd.DataFrame({
        "omop_concept_id": [1, 2, 3, 4],
        "synthetic_sctid": ["G", "P", "N", "M"],
        "concept_name": ["eq", "prim", "narrow", "missing"],
    })
    gold_standard = pd.DataFrame({
        "source_concept_id": ["1", "1", "2", "3", "4", "5"],
        "source_concept_code": ["20", "20", "40", "30", "99", "11"],
        "source_term": ["eq", "eq", "prim", "narrow", "missing", "not exported"],
    })

    result = evaluate_classification(gold_standard, id_map, hierarchy).set_index("source_concept_id")

    assert result["label"].to_dict() == {
        "1": "equivalent", "2": "broad", "3": "narrow", "4": "no_reference", "5": "not_classified",
    }
    assert result["distance"].tolist() == [0, 1, 1, pd.NA, pd.NA]
    # fully defined: only equivalent counts; primitive: direct broad with the original's parents
    assert result["success"].to_dict() == {"1": True, "2": True, "3": False, "4": False, "5": False}
