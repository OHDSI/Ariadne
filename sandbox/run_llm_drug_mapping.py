import logging
import os.path
from pathlib import Path

import pandas as pd

from ariadne.evaluation.drug_structure_evaluator import evaluate_drug_structuring_files
from ariadne.llm_mapping.device_structurer import DeviceStructurer, normalize_devices
from ariadne.llm_mapping.dose_form_mapper import DoseFormMapper
from ariadne.llm_mapping.drug_device_classifier import DrugDeviceClassifier
from ariadne.llm_mapping.drug_mapper import DrugMapper
from ariadne.llm_mapping.llm_drug_structurer import (
    DrugStructureResult,
    LlmDrugStructurer,
    normalize_structured_drugs,
)
from ariadne.utils.config_drug_mapping import ConfigDrugMapping


INPUT_CSV = Path(r"E:\git\Ariadne\data\sample_data\drug_codes_2_sample.csv")
INPUT_DICT_MD = Path(r"E:\git\Ariadne\data\sample_data\drug_codes_2_dictionary.md")
DRUG_RESULTS_FOLDER = Path(r"E:\git\Ariadne\sandbox\drug_results")
GOLD_STANDARD_CSV = Path(r"E:\git\Ariadne\data\gold_standards\drug_ingredient_strength.csv")
BRAND_GOLD_STANDARD_CSV = Path(r"E:\git\Ariadne\data\gold_standards\drug_brand.csv")
SUPPLIER_GOLD_STANDARD_CSV = Path(r"E:\git\Ariadne\data\gold_standards\drug_supplier.csv")
DRUG_CODE_COLUMN = "APPID"
FULL_DRUG_NAME_COLUMN = "NM_AMPP"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    configDrugMapping = ConfigDrugMapping()

    DRUG_RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    # Read input
    source_df = pd.read_csv(INPUT_CSV, dtype=str)

    # Stage 1: Split the source rows into drugs and devices
    classify_path = DRUG_RESULTS_FOLDER / "classification.csv"

    if os.path.isfile(classify_path):
        logging.info("Classification file already exists. Loading from file")
        classification_df = pd.read_csv(classify_path, dtype=str)
        category_by_code = classification_df.drop_duplicates("drug_code").set_index("drug_code")["category"]
        categories = source_df[DRUG_CODE_COLUMN].map(category_by_code)
        if categories.isna().any():
            raise ValueError(f"{classify_path} does not cover all source rows. Delete it to classify again.")
        drug_source_df = source_df[categories == "drug"].reset_index(drop=True)
        device_source_df = source_df[categories == "device"].reset_index(drop=True)
    else:
        classifier = DrugDeviceClassifier(configDrugMapping.drug_device_classification)
        split = classifier.classify(source_df, drug_code_column=DRUG_CODE_COLUMN)
        split.classification_df.to_csv(classify_path, index=False)
        drug_source_df = split.drug_df
        device_source_df = split.device_df

    # Stage 2a: Structure the drugs and save to files
    ingredient_path = DRUG_RESULTS_FOLDER / "ingredients.csv"
    ingredient_debug_path = DRUG_RESULTS_FOLDER / "ingredients_with_full_drug_name.csv"
    drug_path = DRUG_RESULTS_FOLDER / "drugs.csv"

    if os.path.isfile(ingredient_path) and os.path.isfile(ingredient_debug_path) and os.path.isfile(drug_path):
        logging.info("Structured drug files already exist. Loading from files")
        result = DrugStructureResult(
            ingredient_df=pd.read_csv(ingredient_path, dtype=str),
            drug_df=pd.read_csv(drug_path, dtype=str),
        )
    else:
        structurer = LlmDrugStructurer(
            settings=configDrugMapping.drug_structuring,
            dictionary_markdown_file=INPUT_DICT_MD,
        )
        result = structurer.structure_drugs(drug_source_df, drug_code_column=DRUG_CODE_COLUMN)
        result.ingredient_df.to_csv(ingredient_path, index=False)
        result.drug_df.to_csv(drug_path, index=False)

        # Debug export: keep ingredient rows but add NM_AMPP when available from source input.
        ingredient_debug_df = result.ingredient_df.copy()
        if FULL_DRUG_NAME_COLUMN not in ingredient_debug_df.columns and FULL_DRUG_NAME_COLUMN in source_df.columns:
            merge_columns = [DRUG_CODE_COLUMN, FULL_DRUG_NAME_COLUMN]
            ingredient_debug_df = ingredient_debug_df.merge(
                source_df[merge_columns].drop_duplicates(subset=[DRUG_CODE_COLUMN]),
                left_on="drug_code",
                right_on=DRUG_CODE_COLUMN,
                how="left",
            )
        ingredient_debug_df.to_csv(ingredient_debug_path, index=False)

    # Stage 2b: Map the drugs to dose forms (not yet used by the drug mapping below)
    dose_form_path = DRUG_RESULTS_FOLDER / "dose_forms.csv"
    if not os.path.isfile(dose_form_path):
        dose_form_mapper = DoseFormMapper(configDrugMapping.dose_form_mapping)
        dose_forms = dose_form_mapper.map_terms(
            drug_source_df,
            key_column=DRUG_CODE_COLUMN,
            dictionary=INPUT_DICT_MD.read_text(encoding="utf-8"),
        )
        dose_forms.to_csv(dose_form_path, index=False)

    # Stage 2c: Structure the devices and save to file
    device_path = DRUG_RESULTS_FOLDER / "devices.csv"
    if os.path.isfile(device_path):
        logging.info("Structured device file already exists. Loading from file")
        device_df = pd.read_csv(device_path, dtype=str)
    else:
        device_structurer = DeviceStructurer(
            settings=configDrugMapping.device_structuring,
            dictionary_markdown_file=INPUT_DICT_MD,
        )
        device_df = device_structurer.structure_devices(device_source_df, drug_code_column=DRUG_CODE_COLUMN)
        device_df.to_csv(device_path, index=False)

    # Stage 3: Normalize drug and device attributes and save to files
    drug_concept_stage_path = DRUG_RESULTS_FOLDER / "drug_concept_stage.csv"
    internal_relationship_stage_path = DRUG_RESULTS_FOLDER / "internal_relationship_stage.csv"
    ds_stage_path = DRUG_RESULTS_FOLDER / "ds_stage.csv"

    if os.path.isfile(internal_relationship_stage_path) and os.path.isfile(ds_stage_path) and os.path.isfile(drug_concept_stage_path):
        logging.info("Normalized drug files already exist. Loading from files")
        drug_concept_stage = pd.read_csv(drug_concept_stage_path, dtype=str)
    else:
        normalized_result = normalize_structured_drugs(result)
        drug_concept_stage = pd.concat(
            [normalized_result.drug_concept_stage, normalize_devices(device_df)], ignore_index=True
        )
        drug_concept_stage.to_csv(drug_concept_stage_path, index=False)
        normalized_result.internal_relationship_stage.to_csv(internal_relationship_stage_path, index=False)
        normalized_result.ds_stage.to_csv(ds_stage_path, index=False)

    # Stage 4: Map to standard concepts
    mapped_drugs_path = DRUG_RESULTS_FOLDER / "relationship_to_concept.csv"

    if not os.path.isfile(mapped_drugs_path):
        drug_mapper = DrugMapper(configDrugMapping)
        mapped_drugs = drug_mapper.map_drug_concepts(drug_concept_stage)
        mapped_drugs.to_csv(mapped_drugs_path, index=False)

    # Stage 5: Evaluate extracted drug attributes against their gold standards
    evaluate_drug_structuring_files(
        ingredient_path=ingredient_debug_path,
        drug_path=drug_path,
        relationship_path=mapped_drugs_path,
        gold_path=GOLD_STANDARD_CSV,
        classification_path=classify_path,
        output_folder=DRUG_RESULTS_FOLDER,
        brand_gold_path=BRAND_GOLD_STANDARD_CSV,
        supplier_gold_path=SUPPLIER_GOLD_STANDARD_CSV,
    )


if __name__ == "__main__":
    main()
