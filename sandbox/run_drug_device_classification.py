"""
Classifies the sample dm+d rows that have a gold standard as drug or device and evaluates the result.

Uses the `drug_device_classification` settings in config_drug_mapping.yaml. Responses are cached on disk.
"""

import logging
from pathlib import Path

import pandas as pd

from ariadne.evaluation.drug_device_evaluator import evaluate_drug_device_classification
from ariadne.llm_mapping.drug_device_classifier import DrugDeviceClassifier
from ariadne.utils.config_drug_mapping import ConfigDrugMapping

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "data" / "sample_data" / "drug_codes_2_sample.csv"
DICTIONARY_MD = ROOT / "data" / "sample_data" / "drug_codes_2_dictionary.md"
GOLD_STANDARD_CSV = ROOT / "data" / "gold_standards" / "drug_drug_or_device.csv"
OUTPUT_CSV = ROOT / "sandbox" / "drug_device_classification_results.csv"
KEY_COLUMN = "APPID"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    config = ConfigDrugMapping()
    gold = pd.read_csv(GOLD_STANDARD_CSV, dtype={"drug_code": str})
    drugs = pd.read_csv(INPUT_CSV, dtype=str)
    drugs = drugs[drugs[KEY_COLUMN].isin(gold["drug_code"])]

    dictionary = DICTIONARY_MD.read_text(encoding="utf-8")
    classifier = DrugDeviceClassifier(config.drug_device_classification)
    split = classifier.classify(drugs, drug_code_column=KEY_COLUMN, dictionary=dictionary)

    metrics, results = evaluate_drug_device_classification(split.classification_df, GOLD_STANDARD_CSV)
    results.to_csv(OUTPUT_CSV, index=False)
    logging.info("Split %d rows: %d drugs, %d devices, %d other", len(drugs), len(split.drug_df),
                 len(split.device_df), len(split.other_df))
    logging.info("Accuracy: %.4f", metrics["accuracy"])
    logging.info("Drug: %s", metrics["drug"])
    logging.info("Device: %s", metrics["device"])
    logging.info("Confusion matrix (gold x predicted):\n%s", metrics["confusion_matrix"])
    logging.info("Wrote per-code results to %s", OUTPUT_CSV)
    logging.info("Cost of non-cached calls: $%.4f", classifier.get_total_cost())


if __name__ == "__main__":
    main()
