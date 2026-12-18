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
    ingredient_system_prompt: str = ""
    drug_system_prompt: str = ""

    def __post_init__(self) -> None:
        self.llm_mapper_responses_folder = resolve_path(self.llm_mapper_responses_folder)


@dataclass
class DrugDeviceClassificationSettings:
    """Everything :class:`DrugDeviceClassifier` needs."""

    llm_mapper_responses_folder: str = "data/llm_drug_mapper_responses"
    system_prompt: str = ""
    batch_size: int = 25
    # Decision model question; rows whose top category has probability above ``threshold`` skip the LLM.
    instructions: str = ""
    responses_folder: str = "data/decision_model_drug_device_responses"
    threshold: float = 0.9
    timeout_seconds: float = 60
    max_retries: int = 3
    input_cost_per_million: float = 0.042
    output_cost_per_million: float = 0.0

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("drug_device_classification.batch_size must be at least 1.")
        # Above 0.5 guarantees at most one category can be selected.
        if not 0.5 <= self.threshold < 1.0:
            raise ValueError("drug_device_classification.threshold must satisfy 0.5 <= threshold < 1.")
        self.llm_mapper_responses_folder = resolve_path(self.llm_mapper_responses_folder)
        self.responses_folder = resolve_path(self.responses_folder)


@dataclass
class DeviceStructuringSettings:
    """Everything :class:`DeviceStructurer` needs."""

    llm_mapper_responses_folder: str = "data/llm_drug_mapper_responses"
    system_prompt: str = ""

    def __post_init__(self) -> None:
        self.llm_mapper_responses_folder = resolve_path(self.llm_mapper_responses_folder)


@dataclass
class DoseFormMapperSettings:
    """Everything :class:`DoseFormMapper` needs."""

    dose_forms_file: str = "data/dose_forms_selection.csv"
    instructions: str = ""
    llm_system_prompt: str = ""
    responses_folder: str = "data/decision_model_dose_form_responses"
    # A dose form (or bucket of dose forms, by summed probability) above this is selected without the LLM.
    threshold: float = 0.9
    # Without a confident selection, dose forms above this probability are sent to the LLM.
    llm_candidate_threshold: float = 0.05
    timeout_seconds: float = 60
    max_retries: int = 3
    input_cost_per_million: float = 0.042
    output_cost_per_million: float = 0.0

    def __post_init__(self) -> None:
        # Above 0.5 guarantees at most one dose form or bucket can be selected.
        if not 0.5 <= self.threshold < 1.0:
            raise ValueError("dose_form_mapping.threshold must satisfy 0.5 <= threshold < 1.")
        if not 0.0 <= self.llm_candidate_threshold < self.threshold:
            raise ValueError("dose_form_mapping.llm_candidate_threshold must satisfy 0 <= value < threshold.")
        self.dose_forms_file = resolve_path(self.dose_forms_file)
        self.responses_folder = resolve_path(self.responses_folder)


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
    """Stated-parent selection by primitive-ancestor consensus of nearest SNOMED neighbours.

    Candidate parents are the primitive descendants of ``root_concept_id``. The root itself is the
    fallback parent.
    """

    # Nearest standard SNOMED concepts that vote on the parent.
    num_neighbours: int = 10
    # Concepts retrieved per term before exclusions; at least num_neighbours.
    candidate_pool_size: int = 40
    min_similarity: float = 0.6
    # Minimum similarity-weighted share of neighbours that must sit under a candidate parent.
    min_support: float = 0.5
    max_parents: int = 2
    # OMOP concept_id of the root of the allowed parent set (441840 = Clinical finding).
    root_concept_id: int = 441840
    # OMOP concept_id of the "Primitive" definition status (900000000000074008).
    primitive_status_concept_id: int = 40642538
    # Evaluation guard: drop the source concept and its descendants from neighbours and parents.
    exclude_source_descendants: bool = True
    # Concurrent neighbour searches (one database connection each).
    max_workers: int = 4
    neighbour_cache_file: str = "data/notebook_results/hierarchy_parent_selection_neighbours.json"

    def __post_init__(self) -> None:
        if self.num_neighbours < 1:
            raise ValueError("parent_selection.num_neighbours must be >= 1.")
        if self.candidate_pool_size < self.num_neighbours:
            raise ValueError("parent_selection.candidate_pool_size must be >= num_neighbours.")
        if not 0.0 < self.min_support <= 1.0:
            raise ValueError("parent_selection.min_support must be in (0, 1].")
        if self.max_parents < 1:
            raise ValueError("parent_selection.max_parents must be >= 1.")
        if self.neighbour_cache_file:
            self.neighbour_cache_file = resolve_path(self.neighbour_cache_file)


@dataclass
class EvaluationConfig:
    """Output  for hierarchy evaluation."""

    output_dir: str = "data/notebook_results"
    llm_response_folder: str = "data/hierarchy_attribute_responses"
    max_workers: int = 4

    def __post_init__(self) -> None:
        self.llm_response_folder = resolve_path(self.llm_response_folder)


@dataclass
class PromptsConfig:
    """Prompt templates for hierarchy extraction and candidate selection."""

    extraction: str = ""
    selection: str = ""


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
class HydeSettings:
    """HyDE mode of the simple hierarchy workflow: the LLM proposes hypothetical parents that are then searched."""

    enabled: bool = False
    initial_candidates: int = 5
    max_hypothetical_parents: int = 10
    hits_per_parent: int = 5
    system_prompt: str = ""

    def __post_init__(self) -> None:
        if self.initial_candidates < 1 or self.max_hypothetical_parents < 1 or self.hits_per_parent < 1:
            raise ValueError(
                "simple_hierarchy.hyde.initial_candidates, max_hypothetical_parents and hits_per_parent must be >= 1."
            )


@dataclass
class ParentFilterSettings:
    """Decision-model pre-filter of the simple hierarchy workflow: drops easy-negative candidate parents (Noul
    questions) before the LLM review. ``{name}`` in the templates is replaced by the candidate parent's name."""

    enabled: bool = False
    # Candidates with P(valid parent) < threshold are not sent to the LLM
    threshold: float = 0.10
    max_questions_per_request: int = 25
    question: str = (
        'In the SNOMED CT hierarchy, is SNOMED concept ("{name}") equivalent to the source term, or a direct or '
        "indirect IS-A ancestor of it?"
    )
    guidance: str = "Use official SNOMED CT taxonomy and modeling conventions rather than everyday clinical phrasing."
    criteria_true: str = (
        'Under SNOMED CT modeling conventions, "{name}" is equivalent to the source term or a direct or indirect '
        "IS-A ancestor of it."
    )
    criteria_false: str = (
        'Under SNOMED CT modeling conventions, "{name}" is neither equivalent to the source term nor an ancestor of it.'
    )
    timeout_seconds: float = 30
    max_retries: int = 3
    long_context: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("simple_hierarchy.parent_filter.threshold must be between 0 and 1.")
        if self.max_questions_per_request < 1:
            raise ValueError("simple_hierarchy.parent_filter.max_questions_per_request must be >= 1.")


@dataclass
class SimpleHierarchySettings:
    """Everything the simple vector-search + LLM parent placement workflow needs."""

    gold_standard_file: str = "data/gold_standards/hierarchy_snomed_gs.csv"
    output_folder: str = "data/simple_hierarchy"
    # Candidates kept per source term after exclusions (the Hecate fetch size is hecate_search.max_candidates).
    max_candidates: int = 25
    max_ancestor_levels: int = 2
    exclude_source_and_descendants: bool = True
    max_terms: Optional[int] = None
    max_workers: int = 4
    system_prompt: str = ""
    hyde: HydeSettings = field(default_factory=HydeSettings)
    parent_filter: ParentFilterSettings = field(default_factory=ParentFilterSettings)
    # Context shown to the reviewer with every candidate parent: direct parents, synonyms and children
    max_synonyms: int = 5
    max_children: int = 5
    # Restricts the ancestors, direct parents and children taken from the vocabulary. ConfigSimpleHierarchy defaults
    # it to hecate_search.filter so that the search and the downstream steps use the same filters.
    filter: Optional[ConceptFilterSettings] = None

    def __post_init__(self) -> None:
        if self.max_candidates < 1 or self.max_ancestor_levels < 0:
            raise ValueError("simple_hierarchy.max_candidates must be >= 1 and max_ancestor_levels >= 0.")
        if self.max_synonyms < 0 or self.max_children < 0:
            raise ValueError("simple_hierarchy.max_synonyms and max_children must be >= 0.")
        self.gold_standard_file = resolve_path(self.gold_standard_file)
        self.output_folder = resolve_path(self.output_folder)


@dataclass
class TopDownHierarchySettings:
    """Everything the top-down decision-model hierarchy placement workflow needs."""

    gold_standard_file: str = "data/gold_standards/hierarchy_snomed_gs.csv"
    output_folder: str = "data/top_down_hierarchy"
    root_concept_id: int = 441840  # SNOMED "Clinical finding"; only its descendants are asked about
    descend_threshold: float = 0.5
    accept_threshold: float = 0.7
    max_children_per_request: int = 25
    max_grandchild_names: int = 5
    max_synonyms: int = 5
    exclude_source_and_descendants: bool = True
    max_terms: Optional[int] = None
    max_workers: int = 4
    # Templates for each Noul question; {name} is replaced by the candidate ancestor's name. The instructions are
    # the question, the guidance and the candidate's context (synonyms, direct parents, example subtypes).
    question: str = (
        'In the SNOMED CT hierarchy, is the source term a direct or indirect IS-A descendant of SNOMED concept ("{name}")?'
    )
    guidance: str = "Use official SNOMED CT taxonomy and modeling conventions rather than everyday clinical phrasing."
    criteria_true: str = (
        'Under SNOMED CT modeling conventions, the source term belongs under "{name}" as a direct or indirect IS-A '
        "descendant (or is equivalent to it)."
    )
    criteria_false: str = 'Under SNOMED CT modeling conventions, the source term does not belong under "{name}".'
    filter: ConceptFilterSettings = field(
        default_factory=lambda: ConceptFilterSettings(vocabulary_ids=["SNOMED"], domain_ids=["Condition"])
    )
    timeout_seconds: float = 30
    max_retries: int = 3
    long_context: bool = False
    input_cost_per_million: float = 0.042
    output_cost_per_million: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.descend_threshold <= 1.0:
            raise ValueError("top_down_hierarchy.descend_threshold must be between 0 and 1.")
        if not 0.0 <= self.accept_threshold <= 1.0:
            raise ValueError("top_down_hierarchy.accept_threshold must be between 0 and 1.")
        if self.max_children_per_request < 1 or self.max_grandchild_names < 0 or self.max_synonyms < 0:
            raise ValueError(
                "top_down_hierarchy.max_children_per_request must be >= 1; "
                "max_grandchild_names and max_synonyms must be >= 0."
            )
        self.gold_standard_file = resolve_path(self.gold_standard_file)
        self.output_folder = resolve_path(self.output_folder)


@dataclass
class HierarchySettings:
    """Settings block loaded from the optional top-level ``hierarchy`` config key."""

    index_build: IndexBuildConfig = field(default_factory=IndexBuildConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    parent_selection: ParentSelectionConfig = field(default_factory=ParentSelectionConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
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
