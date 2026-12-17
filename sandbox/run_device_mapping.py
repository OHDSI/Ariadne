"""
Maps source device terms to standard OMOP concepts in the Device domain.

Mapping policy:
- Only standard concepts are accepted.
- Concepts are as specific as possible: an exact match is preferred, otherwise the closest higher-level concept is used
  (recorded with map_predicate "broadMatch").

Usage:
    python run_device_mapping.py [input_csv] [gold_standard_csv]

The input CSV must have the columns source_code and source_term. The gold standard CSV is optional and should follow
the format of data/gold_standards/exact_matching_gs.csv, using "exactMatch" or "broadMatch" as predicates.
"""

import sys
from pathlib import Path

import pandas as pd

from ariadne.evaluation.concept_selection_evaluator import evaluate
from ariadne.llm_mapping import LlmMapper
from ariadne.llm_mapping.concept_context_retriever import add_concept_context
from ariadne.llm_mapping.llm_mapper import split_predicate
from ariadne.term_cleanup.term_cleaner import TermCleaner
from ariadne.utils.config import Config
from ariadne.utils.utils import get_project_root
from ariadne.vector_search.hecate_concept_searcher import HecateConceptSearcher
from ariadne.vector_search.parent_candidate_expander import add_parent_candidates
from ariadne.verbatim_mapping.term_downloader import download_terms
from ariadne.verbatim_mapping.vocab_verbatim_term_mapper import VocabVerbatimTermMapper

DEVICE_TERM_COLUMN = "source_term"
DEVICE_CODE_COLUMN = "source_code"
MATCHED_CONCEPT_ID_COLUMN = "matched_concept_id"
EXACT_MATCH = "exactMatch"
LLM_OUTPUT_COLUMNS = [
    DEVICE_CODE_COLUMN,
    DEVICE_TERM_COLUMN,
    "cleaned_term",
    "mapped_concept_id",
    "mapped_concept_name",
    "map_predicate",
    "mapped_rationale",
]

# Generic SNOMED device concepts are searched separately, because product-level concepts (NDC, dm+d) with near-identical
# names can otherwise crowd them out of the candidate list. They are the closest higher-level concepts for many products.
GENERIC_VOCABULARY_IDS = ["SNOMED"]

# Only the direct parents of candidates up to this rank are added as extra (higher-level) candidates.
PARENT_EXPANSION_MAX_RANK = 10


def _map_with_llm(config: Config, unmatched_terms: pd.DataFrame, results_folder: Path) -> pd.DataFrame:
    if unmatched_terms.empty:
        return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)

    # Embedding vector search, once over all device vocabularies and once over generic SNOMED device concepts only
    vector_search_results_file = results_folder / "vector_search_results_combined.csv"
    if vector_search_results_file.exists():
        vector_search_results = pd.read_csv(vector_search_results_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded vector search results from file.")
    else:
        standard_concept_filter = config.verbatim_mapping.standard_concept_filter
        concept_searcher = HecateConceptSearcher(
            standard_concept="S",
            concept_class_ids=standard_concept_filter.concept_class_ids,
            domain_ids=standard_concept_filter.domain_ids,
        )
        all_vocabulary_results = concept_searcher.search_terms(
            unmatched_terms, term_column="cleaned_term", limit=config.vector_search.max_candidates
        )
        generic_results = concept_searcher.search_terms(
            unmatched_terms,
            term_column="cleaned_term",
            limit=config.vector_search.max_candidates,
            vocabulary_ids=GENERIC_VOCABULARY_IDS,
        )
        vector_search_results = pd.concat([all_vocabulary_results, generic_results], ignore_index=True)
        if vector_search_results.empty:
            return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)
        vector_search_results = vector_search_results.drop_duplicates(
            subset=[DEVICE_CODE_COLUMN, MATCHED_CONCEPT_ID_COLUMN]
        )

        # Add direct parents of the top candidates, so a closest higher-level concept is available to the LLM
        vector_search_results = add_parent_candidates(
            vector_search_results,
            source_id_column=DEVICE_CODE_COLUMN,
            max_rank=PARENT_EXPANSION_MAX_RANK,
            domain_ids=standard_concept_filter.domain_ids,
        )
        vector_search_results = vector_search_results.sort_values(
            by=[DEVICE_CODE_COLUMN, "match_rank"], na_position="last"
        ).reset_index(drop=True)
        vector_search_results.to_csv(vector_search_results_file, index=False)

    # Add concept context, and drop any candidate that is not a standard concept
    context_file_name = results_folder / "vector_search_context.csv"
    if context_file_name.exists():
        vector_search_results_context = pd.read_csv(context_file_name, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded vector search context from file.")
    else:
        vector_search_results_context = add_concept_context(
            vector_search_results,
            add_standard_concept=True,
            add_parents=config.llm_mapping.context.include_target_parents,
            add_children=config.llm_mapping.context.include_target_children,
            add_synonyms=config.llm_mapping.context.include_target_synonyms,
        )
        # Hecate may run on a different vocabulary release than the local database
        missing_in_database = vector_search_results_context["matched_standard_concept"].isna()
        if missing_in_database.any():
            missing_concept_ids = vector_search_results_context.loc[missing_in_database, MATCHED_CONCEPT_ID_COLUMN]
            print(
                f"Warning: dropping {missing_in_database.sum()} candidates ({missing_concept_ids.nunique()} unique "
                "concepts) that are not in the vocabulary database."
            )
        vector_search_results_context = vector_search_results_context[
            vector_search_results_context["matched_standard_concept"] == "S"
        ]
        vector_search_results_context.to_csv(context_file_name, index=False)

    # LLM selection: exact match, otherwise closest higher-level concept
    if vector_search_results_context.empty:
        return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)
    llm_mapper = LlmMapper(settings=config.llm_mapping)
    mapped_terms = llm_mapper.map_terms(
        vector_search_results_context,
        source_id_column=DEVICE_CODE_COLUMN,
        source_term_column=DEVICE_TERM_COLUMN,
    )
    print(f"Total LLM cost: ${llm_mapper.get_total_cost():.6f}")
    if mapped_terms.empty:
        return pd.DataFrame(columns=LLM_OUTPUT_COLUMNS)
    predicates_and_rationales = mapped_terms["mapped_rationale"].apply(split_predicate)
    mapped_terms["map_predicate"] = [predicate for predicate, _ in predicates_and_rationales]
    mapped_terms["mapped_rationale"] = [rationale for _, rationale in predicates_and_rationales]
    mapped_terms.loc[mapped_terms["mapped_concept_id"] == -1, "map_predicate"] = None
    mapped_terms.to_csv(results_folder / "llm_mapped_terms.csv", index=False)
    return mapped_terms


def main() -> None:
    config = Config("config_device_mapping.yaml")
    project_root = get_project_root()
    results_folder = project_root / "sandbox" / "device_results"
    results_folder.mkdir(parents=True, exist_ok=True)

    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else project_root / "sandbox" / "device_terms_example.csv"
    gold_standard_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    # Load input file and make unique
    source_terms = pd.read_csv(input_path, dtype={DEVICE_CODE_COLUMN: str})
    unique_terms = (
        source_terms.loc[:, [DEVICE_CODE_COLUMN, DEVICE_TERM_COLUMN]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Clean terms
    cleaned_terms_file = results_folder / "cleaned_terms.csv"
    if cleaned_terms_file.exists():
        cleaned_terms = pd.read_csv(cleaned_terms_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded cleaned terms from file.")
    else:
        term_cleaner = TermCleaner(config.term_cleaning)
        cleaned_terms = term_cleaner.clean_terms(unique_terms, term_column=DEVICE_TERM_COLUMN)
        print(f"Total LLM cost: ${term_cleaner.get_total_cost():.6f}")
        cleaned_terms.to_csv(cleaned_terms_file, index=False)

    # Verbatim matching (the term index only contains standard concepts)
    verbatim_match_file = results_folder / "verbatim_maps.csv"
    if verbatim_match_file.exists():
        verbatim_matches = pd.read_csv(verbatim_match_file, dtype={DEVICE_CODE_COLUMN: str})
        print("Loaded verbatim matches from file.")
    else:
        download_terms(settings=config.verbatim_mapping)
        verbatim_mapper = VocabVerbatimTermMapper(settings=config.verbatim_mapping)  # Will construct the index if needed
        verbatim_matches = verbatim_mapper.map_terms(cleaned_terms.copy())
        verbatim_matches.to_csv(verbatim_match_file, index=False)

    unmatched_terms = cleaned_terms[
        cleaned_terms[DEVICE_CODE_COLUMN].isin(
            verbatim_matches[DEVICE_CODE_COLUMN][verbatim_matches["mapped_concept_id"] == -1]
        )
    ]

    mapped_terms = _map_with_llm(config, unmatched_terms, results_folder)

    # Combine verbatim matches and LLM matches
    # First take all verbatim matches that were successful
    final_mapped_terms = verbatim_matches[verbatim_matches["mapped_concept_id"] != -1][
        [
            DEVICE_CODE_COLUMN,
            DEVICE_TERM_COLUMN,
            "cleaned_term",
            "mapped_concept_id",
            "mapped_concept_name",
        ]
    ].copy()
    final_mapped_terms["map_predicate"] = EXACT_MATCH
    final_mapped_terms["map_method"] = "verbatim"

    # Then add the LLM matches (for the terms that were not verbatim matched)
    llm_mapped_terms_filtered = mapped_terms[LLM_OUTPUT_COLUMNS].copy()
    llm_mapped_terms_filtered["map_method"] = "llm"

    # Terms without any standard device candidate (e.g. because they are not a device) are reported as no match
    unmapped_terms = cleaned_terms[
        ~cleaned_terms[DEVICE_CODE_COLUMN].isin(final_mapped_terms[DEVICE_CODE_COLUMN])
        & ~cleaned_terms[DEVICE_CODE_COLUMN].isin(llm_mapped_terms_filtered[DEVICE_CODE_COLUMN])
    ][[DEVICE_CODE_COLUMN, DEVICE_TERM_COLUMN, "cleaned_term"]].copy()
    unmapped_terms["mapped_concept_id"] = -1
    unmapped_terms["mapped_concept_name"] = "no_match"
    unmapped_terms["map_method"] = "none"
    final_mapped_terms = pd.concat(
        [final_mapped_terms, llm_mapped_terms_filtered, unmapped_terms], ignore_index=True
    )
    final_mapped_terms.to_csv(results_folder / "final_mapped_terms.csv", index=False)
    print(final_mapped_terms.groupby(["map_method", "map_predicate"], dropna=False).size())

    # Evaluate
    if gold_standard_path is not None:
        final_evaluation_results = evaluate(
            final_mapped_terms,
            gold_standard_file=gold_standard_path,
            mapped_predicate_column="map_predicate",
            accept_broad_matches=True,
        )
        final_evaluation_results.to_csv(results_folder / "final_evaluation.csv", index=False)
        print(f"Accuracy: {final_evaluation_results['is_correct'].mean():.3f}")


if __name__ == "__main__":
    main()
