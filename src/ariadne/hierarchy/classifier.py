"""SNOMED CT classification via snomed-owl-toolkit (ELK reasoner).

Given an RF2 delta ZIP (produced by :mod:`ariadne.hierarchy.rf2_exporter`)
and a base SNOMED CT International Edition snapshot, this module runs the
ELK OWL EL++ classifier to infer *Is a* (parent) relationships for the
new extension concepts.

Prerequisites
-------------
1. **Java 17+** installed and on ``PATH``.
2. **snomed-owl-toolkit executable JAR** — download from
   https://github.com/IHTSDO/snomed-owl-toolkit/releases and place at the
   path specified by ``SNOMED_OWL_TOOLKIT_JAR`` (env var) or pass explicitly.
3. **SNOMED CT International Edition RF2 snapshot** — obtain from
   https://mlds.ihtsdotools.org/ (free registration, SNOMED Affiliate License).
   Set ``SNOMED_BASE_RELEASE_ZIP`` env var or pass explicitly.

Usage::

    from ariadne.hierarchy.classifier import classify_delta, parse_classification_results

    results_zip = classify_delta("data/rf2_output/snomed_delta_20260404.zip")
    new_is_a, removed, equiv_df = parse_classification_results(results_zip)

    # Full hierarchy after classification, with equivalent concepts merged
    release = load_release_hierarchy("SnomedCT_InternationalRF2_...zip")
    hierarchy = ClassifiedHierarchy.from_results(release, results_zip)
"""
from __future__ import annotations

import csv
import glob
import logging
import os
import subprocess
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Mapping

import pandas as pd

from ariadne.hierarchy.mrcm import IS_A_TYPE_ID
from ariadne.utils.settings import HierarchySettings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def _toolkit_jar(explicit: str | None = None) -> str:
    """Resolve the path to the snomed-owl-toolkit executable JAR."""
    path = (
        explicit
        or os.environ.get("SNOMED_OWL_TOOLKIT_JAR")
        or "tools/snomed-owl-toolkit.jar"
    )
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"snomed-owl-toolkit JAR not found at '{path}'.  "
            "Download it from https://github.com/IHTSDO/snomed-owl-toolkit/releases "
            "and set SNOMED_OWL_TOOLKIT_JAR or pass toolkit_jar= explicitly."
        )
    return path


def _base_release(explicit: str | None = None) -> str:
    """Resolve the path to the SNOMED CT base release ZIP."""
    path = explicit or os.environ.get("SNOMED_BASE_RELEASE_ZIP")
    if not path:
        raise ValueError(
            "No base SNOMED CT release specified.  "
            "Set SNOMED_BASE_RELEASE_ZIP env var or pass base_snomed_zip= explicitly."
        )
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"SNOMED CT base release not found at '{path}'.  "
            "Download from https://mlds.ihtsdotools.org/"
        )
    return path


# ---------------------------------------------------------------------------
# Pre-classification validation
# ---------------------------------------------------------------------------

def pre_classification_checks(delta_zip: str | Path, hierarchy_settings: HierarchySettings) -> list[str]:
    """Run lightweight structural checks on an RF2 delta ZIP.

    Validates:
    - The ZIP contains the expected Terminology files
    - StatedRelationship file has correct TSV headers
    - All ``destinationId`` values look like valid SCTIDs (6+ digit integers)
    - All ``typeId`` values are "Is a" or an attribute configured in ``hierarchy.attributes``

    Args:
        delta_zip: Path to the RF2 delta ZIP.
        hierarchy_settings: ``config.hierarchy`` (source of the valid attribute type IDs).

    Returns:
        List of issue descriptions.  Empty list means all checks passed.
    """
    issues: list[str] = []
    delta_zip = Path(delta_zip)
    valid_type_ids = {IS_A_TYPE_ID, *(str(v) for v in hierarchy_settings.relationship_type_ids().values())}

    if not delta_zip.is_file():
        issues.append(f"Delta ZIP not found: {delta_zip}")
        return issues

    stated_found = False
    stated_row_count = 0
    owl_axiom_found = False
    owl_axiom_row_count = 0
    concept_found = False

    with zipfile.ZipFile(delta_zip, "r") as zf:
        for name in zf.namelist():
            if "StatedRelationship" in name and name.endswith(".txt"):
                stated_found = True
                with zf.open(name) as f:
                    df = pd.read_csv(f, sep="\t", dtype=str)

                stated_row_count = len(df)

                # Only validate content if file is non-empty
                if stated_row_count > 0:
                    expected_cols = {
                        "id", "effectiveTime", "active", "moduleId",
                        "sourceId", "destinationId", "relationshipGroup",
                        "typeId", "characteristicTypeId", "modifierId",
                    }
                    missing_cols = expected_cols - set(df.columns)
                    if missing_cols:
                        issues.append(f"StatedRelationship missing columns: {missing_cols}")

                    if "destinationId" in df.columns:
                        bad_dests = df[
                            ~df["destinationId"].str.match(r"^\d{6,18}$", na=False)
                        ]
                        if len(bad_dests) > 0:
                            samples = bad_dests["destinationId"].head(5).tolist()
                            issues.append(
                                f"{len(bad_dests)} destinationId values look invalid "
                                f"(expected 6-18 digit SCTIDs). Samples: {samples}"
                            )

                    if "typeId" in df.columns:
                        unknown_types = set(df["typeId"]) - valid_type_ids
                        if unknown_types:
                            issues.append(
                                f"Unknown typeId values (not 'Is a' or a configured attribute): "
                                f"{unknown_types}"
                            )

            elif "OWLAxiom" in name and name.endswith(".txt"):
                owl_axiom_found = True
                with zf.open(name) as f:
                    owl_df = pd.read_csv(f, sep="\t", dtype=str)

                # Filter to active rows only
                active_owl = owl_df[owl_df.get("active", pd.Series(dtype=str)) == "1"] if "active" in owl_df.columns else owl_df
                owl_axiom_row_count = len(active_owl)

                if owl_axiom_row_count > 0:
                    expected_owl_cols = {
                        "id", "active", "moduleId", "refsetId",
                        "referencedComponentId", "owlExpression",
                    }
                    missing_owl_cols = expected_owl_cols - set(owl_df.columns)
                    if missing_owl_cols:
                        issues.append(f"OWL Axiom refset missing columns: {missing_owl_cols}")
                    elif "owlExpression" in owl_df.columns:
                        # Validate each active expression starts with a known axiom type
                        bad_exprs = active_owl[
                            ~active_owl["owlExpression"].str.match(
                                r"^(EquivalentClasses|SubClassOf|TransitiveObjectProperty|ReflexiveObjectProperty)\(",
                                na=False,
                            )
                        ]
                        if len(bad_exprs) > 0:
                            samples = bad_exprs["owlExpression"].head(3).str[:80].tolist()
                            issues.append(
                                f"{len(bad_exprs)} OWL expressions do not start with a known "
                                f"axiom type (EquivalentClasses/SubClassOf/...). "
                                f"Samples: {samples}"
                            )

                        # Validate referencedComponentId looks like SCTIDs
                        if "referencedComponentId" in owl_df.columns:
                            bad_ids = active_owl[
                                ~active_owl["referencedComponentId"].str.match(
                                    r"^\d{6,18}$", na=False
                                )
                            ]
                            if len(bad_ids) > 0:
                                samples = bad_ids["referencedComponentId"].head(5).tolist()
                                issues.append(
                                    f"{len(bad_ids)} OWL axiom referencedComponentId values "
                                    f"look invalid. Samples: {samples}"
                                )

            if "Concept" in name and name.endswith(".txt") and "OWLAxiom" not in name:
                concept_found = True

    if not stated_found and not owl_axiom_found:
        issues.append(
            "No StatedRelationship or OWL Axiom refset file found in the delta ZIP."
        )
    elif stated_row_count == 0 and owl_axiom_row_count == 0:
        issues.append(
            "No concept definitions found: StatedRelationship is empty and OWL Axiom "
            "refset has no active rows.  At least one must contain data."
        )
    if not concept_found:
        issues.append("No Concept file found in the delta ZIP.")

    return issues


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify_delta(
    delta_zip: str | Path,
    base_snomed_zip: str | None = None,
    *,
    toolkit_jar: str | None = None,
    java_xms: str = "4g",
    timeout: int = 600,
    output_dir: str | Path | None = None,
) -> Path:
    """Run ELK classification via snomed-owl-toolkit.

    This calls the snomed-owl-toolkit's ``-classify`` command which:

    1. Converts the base SNOMED RF2 snapshot + your delta to OWL
    2. Runs the ELK reasoner to infer *Is a* relationships
    3. Produces a ``classification-results-*.zip`` with the inferred
       relationship changes

    Args:
        delta_zip: Path to the RF2 delta ZIP (from ``export_to_rf2``).
        base_snomed_zip: Path to the SNOMED CT International Edition RF2
            snapshot ZIP.  Falls back to ``SNOMED_BASE_RELEASE_ZIP`` env var.
        toolkit_jar: Path to the snomed-owl-toolkit executable JAR.
            Falls back to ``SNOMED_OWL_TOOLKIT_JAR`` env var, then
            ``tools/snomed-owl-toolkit.jar``.
        java_xms: JVM initial heap size (default ``4g``).
        timeout: Maximum seconds to wait for classification (default 600).
        output_dir: Directory where the results ZIP will be written.
            Defaults to the parent directory of *delta_zip*.

    Returns:
        Path to the classification results ZIP.

    Raises:
        RuntimeError: If the classification process fails.
        FileNotFoundError: If the toolkit JAR or base release cannot be found.
        subprocess.TimeoutExpired: If classification exceeds *timeout*.
    """
    jar = _toolkit_jar(toolkit_jar)
    base = _base_release(base_snomed_zip)
    delta_zip = Path(delta_zip)
    output_dir = Path(output_dir or delta_zip.parent)

    cmd = [
        "java",
        f"-Xms{java_xms}",
        "--add-opens", "java.base/java.lang=ALL-UNNAMED",
        "-jar", jar,
        "-classify",
        "-rf2-snapshot-archives", base,
        "-rf2-authoring-delta-archive", str(delta_zip),
    ]

    logger.info("Running classification: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(output_dir),
    )

    if result.stdout:
        logger.info("snomed-owl-toolkit stdout:\n%s", result.stdout)
    if result.stderr:
        logger.warning("snomed-owl-toolkit stderr:\n%s", result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"Classification failed (exit code {result.returncode}).\n"
            f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
        )

    # Find the newest results ZIP
    pattern = str(output_dir / "classification-results-*.zip")
    candidates = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not candidates:
        raise FileNotFoundError(
            f"No classification-results-*.zip found in {output_dir} after "
            "successful classification.  Check snomed-owl-toolkit output above."
        )

    results_zip = Path(candidates[-1])
    logger.info("Classification complete → %s", results_zip)
    return results_zip


# ---------------------------------------------------------------------------
# Results parsing
# ---------------------------------------------------------------------------

def parse_classification_results(
    results_zip: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse the classification results ZIP into DataFrames.

    Args:
        results_zip: Path to the ``classification-results-*.zip`` produced by
            :func:`classify_delta`.

    Returns:
        ``(new_is_a, removed_redundant, equiv_df)`` where:

        - **new_is_a** — DataFrame of newly inferred *Is a* relationships
          (``active == 1``, ``typeId == 116680003``).  Columns:
          ``sourceId``, ``destinationId``, plus all original RF2 columns.
        - **removed_redundant** — DataFrame of relationships marked inactive
          (``active == 0``).  These are stated relationships that became
          redundant after classification.
        - **equiv_df** — DataFrame of equivalent concept pairs from the
          EquivalentConceptSimpleMap refset.  Columns include
          ``referencedComponentId`` and ``mapTarget`` (group UUID).
    """
    results_zip = Path(results_zip)
    rel_dfs: list[pd.DataFrame] = []
    equiv_df = pd.DataFrame()

    with zipfile.ZipFile(results_zip, "r") as zf:
        for name in zf.namelist():
            if "Relationship" in name and name.endswith(".txt"):
                with zf.open(name) as f:
                    df = pd.read_csv(f, sep="\t", dtype=str)
                    rel_dfs.append(df)

            # Parse equivalent concepts refset
            if "equivalent" in name.lower() or "equiv" in name.lower():
                with zf.open(name) as f:
                    equiv_df = pd.read_csv(f, sep="\t", dtype=str)
                    if len(equiv_df) > 0:
                        logger.warning(
                            "EQUIVALENT CONCEPTS FOUND (%d rows)!  "
                            "This usually indicates a modelling error — "
                            "two concepts have identical defining attributes.",
                            len(equiv_df),
                        )

    if not rel_dfs:
        logger.warning("No Relationship files found in %s", results_zip)
        empty = pd.DataFrame(columns=[
            "id", "effectiveTime", "active", "moduleId", "sourceId",
            "destinationId", "relationshipGroup", "typeId",
            "characteristicTypeId", "modifierId",
        ])
        return empty, empty, equiv_df

    all_rels = pd.concat(rel_dfs, ignore_index=True)

    new_is_a = all_rels[
        (all_rels["typeId"] == IS_A_TYPE_ID) & (all_rels["active"] == "1")
    ].copy()

    removed = all_rels[all_rels["active"] == "0"].copy()

    logger.info(
        "Classification results: %d new 'Is a' relationships, "
        "%d redundant removals, %d equivalent concept rows.",
        len(new_is_a), len(removed), len(equiv_df),
    )

    return new_is_a, removed, equiv_df


# ---------------------------------------------------------------------------
# Hierarchy after classification
# ---------------------------------------------------------------------------

DEFINITION_STATUS = {
    "900000000000073002": "fully_defined",
    "900000000000074008": "primitive",
}


@dataclass
class ReleaseHierarchy:
    """Active inferred *Is a* edges and definition status of a SNOMED CT release.

    Attributes:
        is_a: Active inferred *Is a* rows with columns ``id``, ``sourceId``, ``destinationId``.
        definition_status: Active concept ID -> ``"fully_defined"`` or ``"primitive"``.
    """

    is_a: pd.DataFrame
    definition_status: dict[str, str]

    @cached_property
    def _parents(self) -> dict[str, set[str]]:
        parents: dict[str, set[str]] = defaultdict(set)
        for source, destination in self.is_a[["sourceId", "destinationId"]].itertuples(index=False):
            parents[source].add(destination)
        return parents

    def parents(self, concept_id: str) -> set[str]:
        """Direct inferred parents of *concept_id* in the release."""
        return set(self._parents.get(concept_id, ()))


def _snapshot_member(zf: zipfile.ZipFile, prefix: str) -> str:
    names = [n for n in zf.namelist() if Path(n).name.startswith(prefix) and n.endswith(".txt")]
    if not names:
        raise FileNotFoundError(f"No '{prefix}*.txt' file found in {zf.filename}")
    return names[0]


def load_release_hierarchy(base_snomed_zip: str | Path | None = None) -> ReleaseHierarchy:
    """Read the inferred *Is a* hierarchy and definition statuses from an RF2 snapshot ZIP.

    Args:
        base_snomed_zip: The release used for classification.  Falls back to the
            ``SNOMED_BASE_RELEASE_ZIP`` env var.
    """
    base = _base_release(str(base_snomed_zip) if base_snomed_zip else None)
    with zipfile.ZipFile(base) as zf:
        with zf.open(_snapshot_member(zf, "sct2_Concept_Snapshot")) as f:
            concepts = pd.read_csv(
                f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                usecols=["id", "active", "definitionStatusId"],
            )
        with zf.open(_snapshot_member(zf, "sct2_Relationship_Snapshot")) as f:
            chunks = pd.read_csv(
                f, sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                usecols=["id", "active", "sourceId", "destinationId", "typeId"],
                chunksize=1_000_000,
            )
            is_a = pd.concat(
                chunk.loc[
                    (chunk["active"] == "1") & (chunk["typeId"] == IS_A_TYPE_ID),
                    ["id", "sourceId", "destinationId"],
                ]
                for chunk in chunks
            )
    active = concepts[concepts["active"] == "1"]
    status = dict(zip(active["id"], active["definitionStatusId"].map(DEFINITION_STATUS)))
    logger.info("Release hierarchy: %d active concepts, %d inferred 'Is a' edges.", len(status), len(is_a))
    return ReleaseHierarchy(is_a=is_a.reset_index(drop=True), definition_status=status)


Node = frozenset[str]


class ClassifiedHierarchy:
    """The inferred hierarchy after classification, with equivalent concepts merged into nodes.

    The results ZIP only lists changes, so the hierarchy is rebuilt as the release's inferred
    *Is a* edges, minus the inactivated ones, plus the new ones.

    snomed-owl-toolkit also writes an *Is a* edge (in either direction) between equivalent
    concepts, and reroutes the children of an equivalent base concept through its new twin.
    Merging each EquivalentConceptSimpleMap group into one node and ignoring edges inside a
    node removes both artifacts, so always navigate through :meth:`node`, :meth:`parents`
    and :meth:`children` instead of reading the raw *Is a* rows.
    """

    def __init__(
        self,
        release: ReleaseHierarchy,
        new_is_a: pd.DataFrame,
        removed: pd.DataFrame,
        equiv_df: pd.DataFrame,
    ) -> None:
        self.release = release
        removed_ids = set(removed["id"].dropna()) if "id" in removed.columns else set()
        base = release.is_a
        edges = pd.concat([
            base.loc[~base["id"].isin(removed_ids), ["sourceId", "destinationId"]],
            new_is_a[["sourceId", "destinationId"]],
        ])
        self._up: dict[str, set[str]] = defaultdict(set)
        self._down: dict[str, set[str]] = defaultdict(set)
        for source, destination in edges.itertuples(index=False):
            self._up[source].add(destination)
            self._down[destination].add(source)

        self._nodes: dict[str, Node] = {}
        if len(equiv_df):
            for members in equiv_df.groupby("mapTarget")["referencedComponentId"].agg(frozenset):
                for member in members:
                    self._nodes[member] = members

    @classmethod
    def from_results(cls, release: ReleaseHierarchy, results_zip: str | Path) -> ClassifiedHierarchy:
        """Build the hierarchy from a ``classification-results-*.zip``."""
        return cls(release, *parse_classification_results(results_zip))

    def node(self, concept_id: str) -> Node:
        """The equivalence group containing *concept_id* (a singleton if it has no equivalents)."""
        return self._nodes.get(concept_id, frozenset([concept_id]))

    def parents(self, node: Node) -> set[Node]:
        """Direct parent nodes of *node*."""
        return {self.node(p) for m in node for p in self._up.get(m, ()) if p not in node}

    def children(self, node: Node) -> set[Node]:
        """Direct child nodes of *node*."""
        return {self.node(c) for m in node for c in self._down.get(m, ()) if c not in node}

    def _distance(self, node: Node, target: str, step: Callable[[Node], set[Node]]) -> int | None:
        frontier, seen, depth = {node}, {node}, 0
        while frontier:
            depth += 1
            next_frontier: set[Node] = set()
            for current in frontier:
                for neighbour in step(current):
                    if target in neighbour:
                        return depth
                    if neighbour not in seen:
                        seen.add(neighbour)
                        next_frontier.add(neighbour)
            frontier = next_frontier
        return None

    def levels_up(self, node: Node, target: str) -> int | None:
        """Levels from *node* up to the ancestor containing *target*; ``None`` if not an ancestor."""
        return self._distance(node, target, self.parents)

    def levels_down(self, node: Node, target: str) -> int | None:
        """Levels from *node* down to the descendant containing *target*; ``None`` if not a descendant."""
        return self._distance(node, target, self.children)


def classified_relationships(
    hierarchy: ClassifiedHierarchy,
    id_map: pd.DataFrame,
    names: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Relationships of each exported concept after classification, read from merged nodes.

    - ``Is a``: members of each direct parent node.
    - ``Subsumes``: members of each direct child node.
    - ``Maps to``: the other members of the concept's own equivalence group.

    Targets that are themselves exported concepts are reported by their source ID
    (``omop_concept_id``) and source term; other targets by SCTID, named via *names*
    (falling back to the SCTID).

    Args:
        hierarchy: The classified hierarchy.
        id_map: ``export_to_rf2`` ID mapping (``omop_concept_id``, ``synthetic_sctid``, ``concept_name``).
        names: SCTID -> display name for base concepts.

    Returns:
        DataFrame with ``source_concept_id``, ``source_term``, ``relationship_id``,
        ``target_concept_code``, ``target_concept_name``.
    """
    names = names or {}
    synth_to_source = dict(zip(id_map["synthetic_sctid"].astype(str), id_map["omop_concept_id"].astype(str)))
    source_terms = dict(zip(id_map["omop_concept_id"].astype(str), id_map["concept_name"].astype(str)))

    def target(code: str) -> tuple[str, str]:
        if code in synth_to_source:
            source_id = synth_to_source[code]
            return source_id, source_terms.get(source_id, source_id)
        return code, names.get(code, code)

    rows = []
    for synth, source_id in synth_to_source.items():
        node = hierarchy.node(synth)
        related = [
            ("Is a", [m for parent in hierarchy.parents(node) for m in parent]),
            ("Subsumes", [m for child in hierarchy.children(node) for m in child]),
            ("Maps to", [m for m in node if m != synth]),
        ]
        for relationship_id, codes in related:
            for code in sorted(codes):
                target_code, target_name = target(code)
                rows.append({
                    "source_concept_id": source_id,
                    "source_term": source_terms.get(source_id, source_id),
                    "relationship_id": relationship_id,
                    "target_concept_code": target_code,
                    "target_concept_name": target_name,
                })
    return pd.DataFrame(rows, columns=[
        "source_concept_id", "source_term", "relationship_id",
        "target_concept_code", "target_concept_name",
    ])
