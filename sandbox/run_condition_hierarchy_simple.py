import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from ariadne.evaluation.simple_hierarchy_evaluator import evaluate_simple_hierarchy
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
    output_folder = Path(settings.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    gold_standard = pd.read_csv(settings.gold_standard_file)
    terms = gold_standard[["source_concept_id", "source_term"]].drop_duplicates("source_concept_id")
    if settings.max_terms:
        terms = terms.head(settings.max_terms)
        gold_standard = gold_standard[gold_standard["source_concept_id"].isin(terms["source_concept_id"])]

    hierarchy = VocabularyHierarchy()
    mapper = SimpleHierarchyMapper(
        searcher=HecateConceptSearcher(config.hecate_search),
        hierarchy=hierarchy,
        reviewer=LlmParentReviewer(settings.system_prompt, str(output_folder / "llm_cache")),
        settings=settings,
    )
    results = mapper.map_terms(terms)

    failed = [r for r in results if "error" in r]
    print(f"Processed {len(results)} terms ({len(failed)} failed). LLM cost: ${sum(r.get('cost', 0) for r in results):.4f}")

    parents, pool = results_to_frames(results)
    parents.to_csv(output_folder / "parents.csv", index=False)
    pool.to_csv(output_folder / "pool.csv", index=False)

    per_term, summary = evaluate_simple_hierarchy(parents, gold_standard, hierarchy)
    per_term.to_csv(output_folder / "evaluation_per_term.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    main()
