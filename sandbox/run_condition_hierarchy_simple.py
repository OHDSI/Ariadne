import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from ariadne.evaluation.simple_hierarchy_evaluator import (
    evaluate_parent_detail,
    evaluate_pool_recall,
    evaluate_simple_hierarchy,
)
from ariadne.simple_hierarchy.decision_model_parent_filter import DecisionModelParentFilter
from ariadne.simple_hierarchy.hyde_parent_proposer import HydeParentProposer
from ariadne.simple_hierarchy.llm_parent_reviewer import LlmParentReviewer
from ariadne.simple_hierarchy.simple_hierarchy_mapper import SimpleHierarchyMapper, results_to_frames
from ariadne.simple_hierarchy.vocabulary_hierarchy import VocabularyHierarchy
from ariadne.utils.config_simple_hierarchy import ConfigSimpleHierarchy
from ariadne.vector_search.hecate_concept_searcher import HecateConceptSearcher

load_dotenv()


def main():
    project_root = Path.cwd().parent
    os.chdir(project_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    config = ConfigSimpleHierarchy()
    settings = config.simple_hierarchy
    #settings.max_terms = 25  # testing only; remove to use simple_hierarchy.max_terms from the config
    output_folder = Path(settings.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    gold_standard = pd.read_csv(settings.gold_standard_file)
    terms = gold_standard[["source_concept_id", "source_term"]].drop_duplicates("source_concept_id")
    if settings.max_terms:
        terms = terms.head(settings.max_terms)
        gold_standard = gold_standard[gold_standard["source_concept_id"].isin(terms["source_concept_id"])]

    hierarchy = VocabularyHierarchy()
    proposer = (
        HydeParentProposer(
            settings.hyde.system_prompt, str(output_folder / "llm_cache"), settings.hyde.max_hypothetical_parents
        )
        if settings.hyde.enabled
        else None
    )
    parent_filter = (
        DecisionModelParentFilter(settings.parent_filter, str(output_folder / "dm_cache"))
        if settings.parent_filter.enabled
        else None
    )
    mapper = SimpleHierarchyMapper(
        searcher=HecateConceptSearcher(config.hecate_search),
        hierarchy=hierarchy,
        reviewer=LlmParentReviewer(settings.system_prompt, str(output_folder / "llm_cache")),
        settings=settings,
        proposer=proposer,
        parent_filter=parent_filter,
    )
    results = mapper.map_terms(terms)

    failed = [r for r in results if "error" in r]
    print(f"Processed {len(results)} terms ({len(failed)} failed). LLM cost: ${sum(r.get('cost', 0) for r in results):.4f}")

    parents, pool = results_to_frames(results)
    parents.to_csv(output_folder / "parents.csv", index=False)
    pool.to_csv(output_folder / "pool.csv", index=False)

    per_term, summary = evaluate_simple_hierarchy(parents, gold_standard, hierarchy)
    per_term.to_csv(output_folder / "evaluation_per_term.csv", index=False)
    pool_per_term, pool_summary = evaluate_pool_recall(pool, gold_standard)
    pool_per_term.to_csv(output_folder / "evaluation_pool_recall.csv", index=False)
    evaluate_parent_detail(parents, pool, gold_standard).to_csv(output_folder / "evaluation_parent_detail.csv", index=False)
    for key, value in {**summary, **pool_summary}.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
