# Copyright 2025 Observational Health Data Sciences and Informatics
#
# This file is part of Ariadne
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Shared, per-component settings dataclasses used by processing classes.

Top-level config classes (Config, ConfigDrugMapping) are *composed* of these
settings so the same structures are reused across different workflows.
Each processing class accepts only the settings it actually needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Type, get_type_hints

from ariadne.utils.utils import resolve_path


# ── generic helper ────────────────────────────────────────────────────────────


def build_dataclass(cls: Type[Any], data: Dict[str, Any] | None) -> Any:
    """Recursively build a dataclass instance from a plain dict."""
    if data is None:
        data = {}
    if not is_dataclass(cls):
        return data
    kw: dict[str, Any] = {}
    # Resolve string annotations to actual types
    try:
        resolved_hints = get_type_hints(cls)
    except Exception:
        resolved_hints = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        # Use resolved type hint if available, else fall back to f.type
        raw_type = resolved_hints.get(f.name, f.type)
        # Unwrap Optional[X] / X | None to get the inner type
        origin = getattr(raw_type, "__origin__", None)
        if origin is not None:
            args = getattr(raw_type, "__args__", ())
            # For Optional[X], args is (X, NoneType); pick the non-None arg
            non_none = [a for a in args if a is not type(None)]
            raw_type = non_none[0] if non_none else raw_type
        if is_dataclass(raw_type) and isinstance(value, dict):
            kw[f.name] = build_dataclass(raw_type, value)
        else:
            kw[f.name] = value
    return cls(**kw)


def serialize_dataclass(obj: Any) -> Any:
    """Recursively serialize a dataclass (or list/dict of dataclasses) to plain dicts."""
    if is_dataclass(obj):
        result = {}
        for f in fields(obj):
            value = getattr(obj, f.name)
            result[f.name] = serialize_dataclass(value)
        return result
    elif isinstance(obj, dict):
        return {k: serialize_dataclass(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_dataclass(item) for item in obj]
    else:
        return obj


# ── reusable filter ───────────────────────────────────────────────────────────


@dataclass
class ConceptFilterSettings:
    """Shared concept filters used by vocabulary download and vector search."""

    standard_concept: List[str] = field(default_factory=lambda: ["S"])
    domain_ids: Optional[List[str]] = None
    concept_class_ids: Optional[List[str]] = None
    vocabulary_ids: Optional[List[str]] = None
    exclude_concept_class_ids: Optional[List[str]] = None
    exclude_vocabulary_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        allowed_values = {"S", "C", "None"}
        if not self.standard_concept:
            raise ValueError("filter.standard_concept must contain at least one value.")
        invalid_values = [value for value in self.standard_concept if value not in allowed_values]
        if invalid_values:
            raise ValueError(
                "Invalid filter.standard_concept values: "
                f"{invalid_values}. Allowed values are {sorted(allowed_values)}."
            )


# ── per-component settings ────────────────────────────────────────────────────


@dataclass
class AndOrRewriteSettings:
    """Data driving the ICD 'and' → 'and/or' rewrite (logic lives in TermCleaner)."""

    vocabulary_ids: List[str] = field(default_factory=list)
    excluded_codes: List[str] = field(default_factory=list)
    excluded_prefixes: List[str] = field(default_factory=list)
    excluded_name_patterns: List[str] = field(default_factory=list)
    both_combined_exception_prefixes: List[str] = field(default_factory=list)


@dataclass
class TermCleanerSettings:
    """Everything :class:`TermCleaner` needs."""

    system_prompt: str = ""
    and_or_rewrite: AndOrRewriteSettings = field(default_factory=AndOrRewriteSettings)
    max_workers: int = 4


@dataclass
class VerbatimMappingSettings:
    """Everything :func:`download_terms`, :class:`VocabVerbatimTermMapper`, and
    :class:`TermNormalizer` need."""

    terms_folder: str = "data/terms"
    verbatim_mapping_index_file: str = "data/verbatim_mapping_index.pkl"
    download_batch_size: int = 100_000
    log_folder: str = "logs"
    substrings_to_remove: List[str] = field(default_factory=list)
    include_synonyms: bool = True
    preferred_vocabulary_ids: List[str] = field(default_factory=list)
    filter: ConceptFilterSettings = field(default_factory=ConceptFilterSettings)

    def __post_init__(self) -> None:
        self.terms_folder = resolve_path(self.terms_folder)
        self.verbatim_mapping_index_file = resolve_path(self.verbatim_mapping_index_file)
        self.log_folder = resolve_path(self.log_folder)


@dataclass
class VectorSearchSettings:
    """Base settings shared by all concept searchers."""

    max_candidates: int = 25
    filter: ConceptFilterSettings = field(default_factory=ConceptFilterSettings)


@dataclass
class HecateSearchSettings(VectorSearchSettings):
    """Settings used by :class:`HecateConceptSearcher`."""

    substrings_to_remove: List[str] = field(default_factory=list)


@dataclass
class PgvectorSearchSettings(VectorSearchSettings):
    """Settings used by :class:`PgvectorConceptSearcher`."""

    substrings_to_remove: List[str] = field(default_factory=list)
    include_synonyms: bool = True
    include_mapped_terms: bool = True


@dataclass
class TfidfSearchSettings(VectorSearchSettings):
    """Settings used by :class:`TfidfConceptSearcher`."""

    terms_folder: str = "data/terms_tfidf"
    tfidf_index_file: str = "data/tfidf_index.pkl"
    download_batch_size: int = 100_000
    log_folder: str = "logs"
    include_synonyms: bool = True
    substrings_to_remove: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.terms_folder = resolve_path(self.terms_folder)
        self.tfidf_index_file = resolve_path(self.tfidf_index_file)
        self.log_folder = resolve_path(self.log_folder)


@dataclass
class ConceptContextSettings:
    """Controls which context columns :func:`add_concept_context` adds."""

    include_target_parents: bool = True
    include_target_children: bool = True
    include_target_synonyms: bool = True
    include_target_domain: bool = True
    include_target_class: bool = True
    include_target_vocabulary: bool = True
    include_target_clinical_drug_form_child_count: bool = False
    re_insert_source_target_details: bool = True


@dataclass
class LlmMapperSettings:
    """Everything :class:`LlmMapper` needs."""

    llm_mapper_responses_folder: str = "data/llm_mapper_responses"
    context: ConceptContextSettings = field(default_factory=ConceptContextSettings)
    system_prompts: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.llm_mapper_responses_folder = resolve_path(self.llm_mapper_responses_folder)


@dataclass
class DecisionModelMapperSettings:
    """Everything :class:`DecisionModelMapper` needs (target context comes from ``llm_mapping.context``)."""

    api_url: str = "https://api.typesafe.ai/v1/systemone"
    model: str = "jev-1.13.0"
    match_threshold: float = 0.9
    prune_threshold: float = 0.05
    instructions: str = ""
    no_match_description: str = "None of the candidate concepts is an exact clinical equivalent of the source term."
    responses_folder: str = "data/decision_model_responses"
    timeout_seconds: float = 30
    max_retries: int = 3
    long_context: bool = False
    input_cost_per_million: float = 0.042
    output_cost_per_million: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.prune_threshold < self.match_threshold <= 1.0:
            raise ValueError(
                "decision_model_mapping thresholds must satisfy 0 <= prune_threshold < match_threshold <= 1."
            )
        self.responses_folder = resolve_path(self.responses_folder)


@dataclass
class DrugStructuringSettings:
    """Everything :class:`LlmDrugStructurer` needs."""

    llm_mapper_responses_folder: str = "data/llm_drug_mapper_responses"
    drug_device_system_prompt: str = ""
    ingredient_system_prompt: str = ""
    drug_system_prompt: str = ""
    device_system_prompt: str = ""

    def __post_init__(self) -> None:
        self.llm_mapper_responses_folder = resolve_path(self.llm_mapper_responses_folder)


@dataclass
class MappingPerConceptClassSettings:
    """Per-concept-class settings used by the drug-mapping pipeline."""

    verbatim_mapping: VerbatimMappingSettings = field(default_factory=VerbatimMappingSettings)
    hecate_search: Optional[HecateSearchSettings] = None
    pgvector_search: Optional[PgvectorSearchSettings] = None
    tfidf_search: Optional[TfidfSearchSettings] = None
    llm_mapping: LlmMapperSettings = field(default_factory=LlmMapperSettings)

    def __post_init__(self) -> None:
        configured_searchers = [
            name
            for name, value in (
                ("hecate_search", self.hecate_search),
                ("pgvector_search", self.pgvector_search),
                ("tfidf_search", self.tfidf_search),
            )
            if value is not None
        ]
        if len(configured_searchers) != 1:
            raise ValueError(
                "Exactly one vector search block must be configured per concept class: "
                "hecate_search, pgvector_search, or tfidf_search. "
                f"Configured: {configured_searchers or 'none'}."
            )


@dataclass
class RetrievalConfig:
    """Retrieval-stage hyper-parameters for hierarchy extraction."""

    num_reference_examples: int = 5
    top_k_per_category: int = 20
    hnsw_ef_search: int = 200


@dataclass
class ParentSelectionConfig:
    """Stated-parent selection: an LLM picks primitive parents proposed by the nearest SNOMED neighbours.

    Candidate parents are the proximal primitive parents of the neighbours, restricted to the primitive
    descendants of ``root_concept_id``. A semantic tag (disorder / finding / situation) per term adds
    Disease for disorders and sends situations to ``situation_root_concept_id``.
    """

    # Nearest standard SNOMED concepts whose primitive parents become candidates.
    num_neighbours: int = 25
    # Concepts retrieved per term before exclusions; at least num_neighbours.
    candidate_pool_size: int = 40
    # Maximum number of parent IDs kept from an LLM answer.
    max_parents: int = 2
    # OMOP concept_id of the root of the allowed parent set (441840 = Clinical finding).
    root_concept_id: int = 441840
    # OMOP concept_id of the "Primitive" definition status (900000000000074008).
    primitive_status_concept_id: int = 40642538
    # Evaluation guard: drop the source concept and its descendants from neighbours and parents.
    exclude_source_descendants: bool = True
    # Concurrent neighbour searches (one database connection each) and concurrent LLM calls.
    max_workers: int = 4
    neighbour_cache_file: str = "data/notebook_results/hierarchy_parent_selection_neighbours.json"
    # One cached LLM response per source term; delete after changing the prompt or candidate settings.
    llm_response_folder: str = "data/hierarchy_parent_selection_responses"
    # One cached semantic tag (disorder / finding / situation) per source term; delete after changing the tag prompt.
    semantic_tag_response_folder: str = "data/hierarchy_semantic_tag_responses"
    # OMOP concept_id of Disease (disorder) (64572001): added as a parent when a term tagged disorder has no
    # selected parent at or below it.
    disease_concept_id: int = 4274025
    # OMOP concept_id of Situation with explicit context (243796009): stated parent of terms tagged situation that
    # have context attributes, and the second root for reference parents in evaluation.
    situation_root_concept_id: int = 4086921

    def __post_init__(self) -> None:
        if self.num_neighbours < 1:
            raise ValueError("parent_selection.num_neighbours must be >= 1.")
        if self.candidate_pool_size < self.num_neighbours:
            raise ValueError("parent_selection.candidate_pool_size must be >= num_neighbours.")
        if self.max_parents < 1:
            raise ValueError("parent_selection.max_parents must be >= 1.")
        if self.neighbour_cache_file:
            self.neighbour_cache_file = resolve_path(self.neighbour_cache_file)
        if self.llm_response_folder:
            self.llm_response_folder = resolve_path(self.llm_response_folder)
        if self.semantic_tag_response_folder:
            self.semantic_tag_response_folder = resolve_path(self.semantic_tag_response_folder)


@dataclass
class EvaluationConfig:
    """Output  for hierarchy evaluation."""

    output_dir: str = "data/notebook_results"
    llm_response_folder: str = "data/hierarchy_attribute_responses"
    max_workers: int = 4

    def __post_init__(self) -> None:
        self.llm_response_folder = resolve_path(self.llm_response_folder)


@dataclass
class ClassificationConfig:
    """Inputs for ELK classification with the snomed-owl-toolkit."""

    # SNOMED CT RF2 snapshot ZIP the delta is classified against; SNOMED_BASE_RELEASE_ZIP is used when empty.
    base_release_zip: str = ""
    # snomed-owl-toolkit executable JAR; SNOMED_OWL_TOOLKIT_JAR is used when empty.
    toolkit_jar: str = ""

    def __post_init__(self) -> None:
        if self.base_release_zip:
            self.base_release_zip = resolve_path(self.base_release_zip)
        if self.toolkit_jar:
            self.toolkit_jar = resolve_path(self.toolkit_jar)


@dataclass
class PromptsConfig:
    """Prompt templates for hierarchy extraction, candidate selection, stated-parent selection and semantic tags."""

    extraction: str = ""
    selection: str = ""
    # System prompt for the stated-parent LLM; used verbatim (no placeholders).
    parent_selection: str = ""
    # System prompt for the semantic-tag LLM (disorder / finding / situation); used verbatim.
    semantic_tag: str = ""


@dataclass
class IndexBuildConfig:
    """Batch/index build settings used by the hierarchy pgvector builder."""

    embedding_batch_size: int = 500
    embedding_cache_folder: str = "data/hierarchy_embedding_cache"

    def __post_init__(self) -> None:
        self.embedding_cache_folder = resolve_path(self.embedding_cache_folder)


@dataclass
class AttributeConfig:
    """Link between a pipeline attribute key and its SNOMED CT attribute concept."""

    attribute_id: int = 0
    ohdsi_relationship: str = ""


@dataclass
class RoleGroupingConfig:
    """Role-group composition rules (SNOMED CT Editorial Guide; not encoded in the MRCM refsets).

    Attributes:
        self_grouped: Attribute keys that must be alone in their role group.
        clusters: Named sets of attribute keys that may share a role group.
            Attributes from different clusters never share a group.
        llm_grouped_clusters: Clusters whose role groups the LLM proposes
            explicitly (``role_groups`` in the extraction/selection output).
        requires: ``{attribute: partner}`` — an attribute that is only valid
            in a group that also contains *partner*.
    """

    self_grouped: List[str] = field(default_factory=list)
    clusters: Dict[str, List[str]] = field(default_factory=dict)
    llm_grouped_clusters: List[str] = field(default_factory=list)
    requires: Dict[str, str] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return bool(self.self_grouped or self.clusters)

    def cluster_of(self, attribute_key: str) -> str | None:
        for name, members in self.clusters.items():
            if attribute_key in members:
                return name
        return None

    def llm_grouped_keys(self) -> list[str]:
        return [k for name in self.llm_grouped_clusters for k in self.clusters.get(name, [])]


@dataclass
class MrcmSettings:
    """SNOMED CT MRCM rules used for role grouping and validation.

    Rules are read from the RF2 MRCM refset snapshot files in ``folder``, limited
    to the configured ``domains`` (and the sub-domains listed there) and
    ``content_types`` (pre-coordinated only by default).
    """

    folder: str = "data/mrcm"
    content_types: List[int] = field(default_factory=lambda: [723596005, 723594008])
    domains: Dict[str, int] = field(default_factory=dict)
    default_domain: str = ""
    grouping: RoleGroupingConfig = field(default_factory=RoleGroupingConfig)

    def __post_init__(self) -> None:
        self.folder = resolve_path(self.folder)


@dataclass
class HierarchySettings:
    """Settings block loaded from the optional top-level ``hierarchy`` config key."""

    index_build: IndexBuildConfig = field(default_factory=IndexBuildConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    parent_selection: ParentSelectionConfig = field(default_factory=ParentSelectionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    classification: ClassificationConfig = field(default_factory=ClassificationConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    # The SNOMED attributes of the pipeline, keyed by pipeline attribute key (``hierarchy.attributes``).
    attributes: Dict[str, AttributeConfig] = field(default_factory=dict)
    mrcm: MrcmSettings = field(default_factory=MrcmSettings)

    def __post_init__(self) -> None:
        self.attributes = {
            key: value if isinstance(value, AttributeConfig) else AttributeConfig(**(value or {}))
            for key, value in (self.attributes or {}).items()
        }

    @property
    def snomed_relationships(self) -> List[str]:
        """OHDSI ``relationship_id`` of every configured attribute.

        Used to fetch reference-example attributes and to build the ``snomed_attribute`` table.
        """
        return list(self.relationship_by_attribute().values())

    def relationship_type_ids(self) -> Dict[str, int]:
        """OHDSI ``relationship_id`` (e.g. ``"Has finding site"``) → SNOMED attribute concept ID (RF2 ``typeId``)."""
        return {
            attribute.ohdsi_relationship: attribute.attribute_id
            for attribute in self.attributes.values()
            if attribute.ohdsi_relationship and attribute.attribute_id
        }

    def relationship_by_attribute(self) -> Dict[str, str]:
        """Pipeline attribute key (e.g. ``"finding_site"``) → OHDSI ``relationship_id``."""
        return {key: attribute.ohdsi_relationship for key, attribute in self.attributes.items() if attribute.ohdsi_relationship}

    def attribute_by_relationship(self) -> Dict[str, str]:
        """OHDSI ``relationship_id`` → pipeline attribute key."""
        return {relationship: key for key, relationship in self.relationship_by_attribute().items()}
