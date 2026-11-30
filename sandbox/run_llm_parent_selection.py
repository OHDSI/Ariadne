"""Select parents with the LLM for the hierarchy gold-standard terms and evaluate them.

Compares with the neighbour-consensus selector (``hierarchy.parent_selection``). Set
``hierarchy.llm_parent_selection.parent_scope`` to ``primitive`` (stated parents, evaluated against
proximal primitive parents) or ``any`` (final parents, evaluated against direct parents).
"""
import logging
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

from ariadne.evaluation.stated_parent_evaluator import OUTCOMES, evaluate_stated_parents
from ariadne.hierarchy.llm_parent_selector import build_llm_parents_map
from ariadne.hierarchy.parent_selector import build_stated_parents_map
from ariadne.utils.config import Config
from ariadne.utils.utils import get_environment_variable

load_dotenv()


def main():
    project_root = Path.cwd().parent
    os.chdir(project_root)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    config = Config()
    llm_settings = config.hierarchy.llm_parent_selection
    output_dir = project_root / "data" / "notebook_results"

    gold_standard = pd.read_csv(project_root / "data" / "gold_standards" / "hierarchy_attributes_snomed_gs.csv")
    raw_results = (
        gold_standard[["source_concept_id", "source_term"]].drop_duplicates("source_concept_id").to_dict("records")
    )

    conn_str = get_environment_variable("VOCAB_CONNECTION_STRING").replace("+psycopg", "")
    schema = get_environment_variable("VOCAB_SCHEMA")
    with psycopg.connect(conn_str) as conn:
        _, llm_details = build_llm_parents_map(raw_results, conn, schema, llm_settings)
        llm_eval = evaluate_stated_parents(llm_details, conn, schema, llm_settings)

        _, consensus_details = build_stated_parents_map(
            raw_results, conn, schema, config.hierarchy.parent_selection
        )
        # Use the same reference as the LLM run so the outcomes are comparable.
        reference = "direct" if llm_settings.parent_scope == "any" else "proximal_primitive"
        consensus_eval = evaluate_stated_parents(
            consensus_details, conn, schema, config.hierarchy.parent_selection, reference=reference
        )

    llm_details.to_csv(output_dir / "hierarchy_llm_parents.csv", index=False)
    llm_eval.to_csv(output_dir / "hierarchy_llm_parents_eval.csv", index=False)

    comparison = pd.DataFrame(
        {
            "llm": llm_eval["outcome"].value_counts(),
            "consensus": consensus_eval["outcome"].value_counts(),
        }
    ).reindex(OUTCOMES).fillna(0).astype(int)
    print(f"Reference: {reference}")
    print(comparison)


if __name__ == "__main__":
    main()
