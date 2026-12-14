"""Evaluates extracted drug ingredients, strengths and box sizes against a gold standard.

Ingredients are matched per drug on OMOP concept ID. Extracted ingredient and unit codes are mapped to
concept IDs through the relationship_to_concept table. Strengths are compared exactly (with a small float
tolerance) after mapping units to concept IDs.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NO_MATCH_ID = -1
STRENGTH_PARTS = ["amount", "numerator", "denominator"]
REL_TOL = 1e-6


@dataclass
class DrugStructureEvaluation:
    ingredient_details: pd.DataFrame
    drug_details: pd.DataFrame
    summary: dict[str, float]


def _to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"NA": np.nan, "": np.nan}), errors="coerce")


def _numbers_equal(a: pd.Series, b: pd.Series) -> pd.Series:
    both_missing = a.isna() & b.isna()
    close = pd.Series(
        [
            (not (math.isnan(x) or math.isnan(y))) and math.isclose(x, y, rel_tol=REL_TOL, abs_tol=1e-9)
            for x, y in zip(a, b)
        ],
        index=a.index,
    )
    return both_missing | close


def _concept_map(relationship_df: pd.DataFrame, drug_class: str) -> dict[str, int]:
    rows = relationship_df[relationship_df["drug_class_id"] == drug_class]
    mapping: dict[str, int] = {}
    for code, concept_id in zip(rows["concept_code"], pd.to_numeric(rows["mapped_concept_id"], errors="coerce")):
        mapping[str(code)] = NO_MATCH_ID if pd.isna(concept_id) else int(concept_id)
    return mapping


def _prepare_extracted(
    ingredient_df: pd.DataFrame, relationship_df: pd.DataFrame
) -> pd.DataFrame:
    ingredient_map = _concept_map(relationship_df, "Ingredient")
    unit_map = _concept_map(relationship_df, "Unit")

    df = pd.DataFrame({"drug_code": ingredient_df["drug_code"].astype(str)})
    df["ingredient_name"] = ingredient_df["ingredient_name"]
    codes = ingredient_df["ingredient_code"].where(
        ingredient_df["ingredient_code"].notna() & (ingredient_df["ingredient_code"] != ""),
        ingredient_df["ingredient_name"],
    )
    df["ingredient_concept_id"] = codes.map(lambda code: ingredient_map.get(str(code), NO_MATCH_ID))
    for part in STRENGTH_PARTS:
        df[f"{part}_value"] = _to_number(ingredient_df[f"{part}_value"])
        df[f"{part}_unit_concept_id"] = (
            ingredient_df[f"{part}_unit"]
            .map(lambda unit: unit_map.get(str(unit), NO_MATCH_ID) if pd.notna(unit) else np.nan)
            .astype(float)
        )
    return df


def _prepare_gold(gold_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "drug_code": gold_df["drug_code"].astype(str),
            "drug_name": gold_df["drug_name"],
            "ingredient_name": gold_df["ingredient_name"],
            "ingredient_concept_id": _to_number(gold_df["ingredient_concept_id"]).astype("Int64"),
        }
    )
    for part in STRENGTH_PARTS:
        df[f"{part}_value"] = _to_number(gold_df[f"{part}_value"])
        df[f"{part}_unit_concept_id"] = _to_number(gold_df[f"{part}_unit_concept_id"])
    df["box_size"] = _to_number(gold_df["box_size"])
    return df


def evaluate_drug_structuring(
    ingredient_df: pd.DataFrame,
    drug_df: pd.DataFrame,
    relationship_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    classification_df: pd.DataFrame | None = None,
) -> DrugStructureEvaluation:
    """Compares extracted ingredients/strengths/box sizes with the gold standard.

    Only drugs present in the gold standard (and, if a classification is given, classified as
    'drug') are evaluated. Extracted ingredients without a mapped
    concept ID (-1) are treated as spurious.
    """
    gold = _prepare_gold(gold_df)
    extracted = _prepare_extracted(ingredient_df, relationship_df)
    if classification_df is not None:
        drug_codes = set(classification_df.loc[classification_df["category"] == "drug", "drug_code"].astype(str))
        gold = gold[gold["drug_code"].isin(drug_codes)]
    gold_codes = set(gold["drug_code"])
    extracted = extracted[extracted["drug_code"].isin(gold_codes)]

    gold = gold.drop_duplicates(["drug_code", "ingredient_concept_id"])
    extracted = extracted.drop_duplicates(["drug_code", "ingredient_concept_id"])

    gold["ingredient_concept_id"] = gold["ingredient_concept_id"].astype(float)
    extracted["ingredient_concept_id"] = extracted["ingredient_concept_id"].astype(float)
    key = ["drug_code", "ingredient_concept_id"]
    details = gold.drop(columns=["box_size"]).merge(
        extracted, on=key, how="outer", suffixes=("_gold", "_extracted"), indicator=True
    )
    details["ingredient_status"] = details["_merge"].map(
        {"both": "matched", "left_only": "missing", "right_only": "spurious"}
    )
    details = details.drop(columns="_merge")
    drug_names = gold.drop_duplicates("drug_code").set_index("drug_code")["drug_name"]
    details["drug_name"] = details["drug_code"].map(drug_names)
    details["ingredient_name"] = details["ingredient_name_gold"].fillna(details["ingredient_name_extracted"])
    details = details.drop(columns=["ingredient_name_gold", "ingredient_name_extracted"])

    matched = details["ingredient_status"] == "matched"
    for part in STRENGTH_PARTS:
        value_ok = _numbers_equal(details[f"{part}_value_gold"], details[f"{part}_value_extracted"])
        unit_ok = _numbers_equal(
            details[f"{part}_unit_concept_id_gold"], details[f"{part}_unit_concept_id_extracted"]
        )
        details[f"{part}_value_correct"] = (value_ok & matched).where(matched)
        details[f"{part}_unit_correct"] = (unit_ok & matched).where(matched)
    correct_columns = [f"{p}_{s}_correct" for p in STRENGTH_PARTS for s in ("value", "unit")]
    details["strength_correct"] = details[correct_columns].all(axis=1).where(matched)

    # Drug level: all ingredients and strengths correct, and box size
    drug_ok = details.groupby("drug_code").apply(
        lambda g: bool((g["ingredient_status"] == "matched").all() and (g["strength_correct"] == True).all()),
        include_groups=False,
    )
    gold_box = gold.groupby("drug_code").agg(drug_name=("drug_name", "first"), box_size_gold=("box_size", "first"))
    drugs = gold_box.join(
        pd.DataFrame(
            {
                "drug_code": drug_df["drug_code"].astype(str),
                "box_size_extracted": _to_number(drug_df["box_size"]),
            }
        )
        .drop_duplicates("drug_code")
        .set_index("drug_code"),
        how="left",
    )
    drugs["ingredients_and_strengths_correct"] = drug_ok.reindex(drugs.index).fillna(False)
    # A gold box size of 1 is the implicit default, so a missing extracted value is correct
    box_ok = _numbers_equal(drugs["box_size_gold"], drugs["box_size_extracted"]) | (
        (drugs["box_size_gold"] == 1) & drugs["box_size_extracted"].isna()
    )
    drugs["box_size_correct"] = box_ok
    drugs["box_size_error"] = np.select(
        [
            box_ok,
            drugs["box_size_gold"].isna(),
            drugs["box_size_extracted"].isna(),
        ],
        ["none", "spurious", "missing"],
        default="wrong",
    )
    drugs = drugs.reset_index()

    summary = _summarize(details, drugs)
    return DrugStructureEvaluation(details, drugs, summary)


def _summarize(details: pd.DataFrame, drugs: pd.DataFrame) -> dict[str, float]:
    status = details["ingredient_status"]
    tp = int((status == "matched").sum())
    fn = int((status == "missing").sum())
    fp = int((status == "spurious").sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else float("nan")

    matched = details[status == "matched"]
    summary: dict[str, float] = {
        "drugs": len(drugs),
        "ingredient_true_positives": tp,
        "ingredient_false_negatives": fn,
        "ingredient_false_positives": fp,
        "ingredient_precision": precision,
        "ingredient_recall": recall,
        "ingredient_f1": f1,
        "strength_accuracy": matched["strength_correct"].astype(float).mean() if tp else float("nan"),
    }
    for part in STRENGTH_PARTS:
        for suffix in ("value", "unit"):
            column = f"{part}_{suffix}_correct"
            summary[f"{part}_{suffix}_accuracy"] = matched[column].astype(float).mean() if tp else float("nan")
    summary["drug_ingredients_and_strengths_accuracy"] = drugs["ingredients_and_strengths_correct"].mean()
    summary["box_size_accuracy"] = drugs["box_size_correct"].mean()
    for error in ("wrong", "missing", "spurious"):
        summary[f"box_size_{error}"] = int((drugs["box_size_error"] == error).sum())
    return summary


def evaluate_drug_structuring_files(
    ingredient_path: Path,
    drug_path: Path,
    relationship_path: Path,
    gold_path: Path,
    classification_path: Path | None = None,
    output_folder: Path | None = None,
) -> DrugStructureEvaluation:
    evaluation = evaluate_drug_structuring(
        ingredient_df=pd.read_csv(ingredient_path, dtype=str),
        drug_df=pd.read_csv(drug_path, dtype=str),
        relationship_df=pd.read_csv(relationship_path, dtype=str),
        gold_df=pd.read_csv(gold_path, dtype=str),
        classification_df=pd.read_csv(classification_path, dtype=str) if classification_path else None,
    )
    for name, value in evaluation.summary.items():
        logging.info("%s: %s", name, f"{value:.3f}" if isinstance(value, float) else value)
    if output_folder is not None:
        evaluation.ingredient_details.to_csv(output_folder / "evaluation_ingredients.csv", index=False)
        evaluation.drug_details.to_csv(output_folder / "evaluation_drugs.csv", index=False)
    return evaluation
