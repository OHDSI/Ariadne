import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from ariadne.evaluation.top_down_hierarchy_evaluator import (
    diagnose_pruning,
    evaluate_top_down,
    gold_path_report,
    sweep_descend_threshold,
)
from ariadne.simple_hierarchy.top_down_hierarchy_mapper import TopDownHierarchyMapper, results_to_frames
from ariadne.simple_hierarchy.vocabulary_hierarchy import VocabularyHierarchy
from ariadne.utils.config_top_down_hierarchy import ConfigTopDownHierarchy

load_dotenv()


def main():
    project_root = Path.cwd().parent
    os.chdir(project_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    settings = ConfigTopDownHierarchy().top_down_hierarchy
    settings.max_terms = 25
    output_folder = Path(settings.output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    gold_standard = pd.read_csv(settings.gold_standard_file)
    terms = gold_standard[["source_concept_id", "source_term"]].drop_duplicates("source_concept_id")
    if settings.max_terms:
        terms = terms.head(settings.max_terms)
        gold_standard = gold_standard[gold_standard["source_concept_id"].isin(terms["source_concept_id"])]

    hierarchy = VocabularyHierarchy()
    mapper = TopDownHierarchyMapper(hierarchy, settings)
    results = mapper.map_terms(terms)

    failed = [r for r in results if "error" in r]
    print(f"Processed {len(results)} terms ({len(failed)} failed). Cost: ${sum(r.get('cost', 0) for r in results):.4f}")

    parents, nodes = results_to_frames(results)
    parents.to_csv(output_folder / "parents.csv", index=False)
    nodes.to_csv(output_folder / "nodes.csv", index=False)

    threshold = settings.descend_threshold
    accept_threshold = settings.accept_threshold
    per_term, summary = evaluate_top_down(results, gold_standard, hierarchy, threshold, accept_threshold)
    per_term.to_csv(output_folder / "evaluation_per_term.csv", index=False)
    for key, value in summary.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")

    diagnose_pruning(results, gold_standard, hierarchy, threshold).to_csv(output_folder / "pruning_losses.csv", index=False)
    gold_path_report(results, gold_standard, hierarchy).to_csv(output_folder / "gold_paths.csv", index=False)
    sweep = sweep_descend_threshold(
        results,
        gold_standard,
        hierarchy,
        [0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        run_threshold=threshold,
        accept_thresholds=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    )
    sweep.to_csv(output_folder / "threshold_sweep.csv", index=False)
    print(
        sweep[
            [
                "descend_threshold",
                "accept_threshold",
                "macro_exact_f1",
                "macro_lenient_f1",
                "macro_lenient_precision",
                "macro_lenient_recall",
            ]
        ]
    )


if __name__ == "__main__":
    main()
