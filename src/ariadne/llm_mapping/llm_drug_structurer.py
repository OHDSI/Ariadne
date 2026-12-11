import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ariadne.llm_mapping.llm_batch_runner import LlmBatchRunner
from ariadne.utils.settings import DrugStructuringSettings


_BATCH_SIZE = 25

logger = logging.getLogger(__name__)

_INGREDIENT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "row_number": {"type": "integer"},
                    "ingredient_name": {"type": ["string", "null"]},
                    "ingredient_code": {"type": ["string", "null"]},
                    "amount_value": {"type": ["number", "null"]},
                    "amount_unit": {"type": ["string", "null"]},
                    "numerator_value": {"type": ["number", "null"]},
                    "numerator_unit": {"type": ["string", "null"]},
                    "denominator_value": {"type": ["number", "null"]},
                    "denominator_unit": {"type": ["string", "null"]},
                },
                "required": [
                    "row_number",
                    "ingredient_name",
                    "ingredient_code",
                    "amount_value",
                    "amount_unit",
                    "numerator_value",
                    "numerator_unit",
                    "denominator_value",
                    "denominator_unit",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}

_DRUG_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "row_number": {"type": "integer"},
                    "full_product_name": {"type": ["string", "null"]},
                    "brand_name": {"type": ["string", "null"]},
                    "brand_code": {"type": ["string", "null"]},
                    "supplier_name": {"type": ["string", "null"]},
                    "supplier_code": {"type": ["string", "null"]},
                    "box_size": {"type": ["integer", "null"]},
                },
                "required": [
                    "row_number",
                    "full_product_name",
                    "brand_name",
                    "brand_code",
                    "supplier_name",
                    "supplier_code",
                    "box_size",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class DrugStructureResult:
    ingredient_df: pd.DataFrame
    drug_df: pd.DataFrame


@dataclass(frozen=True)
class NormalizedDrugStructureResult:
    drug_concept_stage: pd.DataFrame
    internal_relationship_stage: pd.DataFrame
    ds_stage: pd.DataFrame


def _normalize_optional_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    return normalized


def _resolved_code(preferred_code: Any, fallback_name: Any) -> str | None:
    return _normalize_optional_text(preferred_code) or _normalize_optional_text(fallback_name)


def normalize_structured_drugs(structured: DrugStructureResult) -> NormalizedDrugStructureResult:
    concept_rows: list[dict[str, Any]] = []
    relationship_rows: list[dict[str, Any]] = []
    ds_rows: list[dict[str, Any]] = []

    drug_df = structured.drug_df.copy()
    ingredient_df = structured.ingredient_df.copy()

    drug_attribute_codes: dict[str, dict[str, str]] = {}
    ingredient_codes_by_drug: dict[str, list[str]] = {}

    unit_values: set[str] = set()
    for unit_column in ["amount_unit", "numerator_unit", "denominator_unit"]:
        if unit_column not in ingredient_df.columns:
            continue
        for unit_value in ingredient_df[unit_column].dropna().tolist():
            normalized_unit = _normalize_optional_text(unit_value)
            if normalized_unit:
                unit_values.add(normalized_unit)

    for unit_value in sorted(unit_values):
        concept_rows.append(
            {
                "concept_name": unit_value,
                "domain_id": "Unit",
                "concept_class_id": "Unit",
                "concept_code": unit_value,
            }
        )

    for _, row in drug_df.iterrows():
        drug_code = _normalize_optional_text(row.get("drug_code"))
        if not drug_code:
            continue

        brand_name = _normalize_optional_text(row.get("brand_name"))
        concept_rows.append(
            {
                "concept_name": row.get("full_product_name"),
                "domain_id": "Drug",
                "concept_class_id": "Branded Drug" if brand_name else "Clinical Drug",
                "concept_code": drug_code,
            }
        )

        attribute_codes: dict[str, str] = {}


        brand_code = _resolved_code(row.get("brand_code"), brand_name)
        if brand_name and brand_code:
            concept_rows.append(
                {
                    "concept_name": brand_name,
                    "domain_id": "Drug",
                    "concept_class_id": "Brand Name",
                    "concept_code": brand_code,
                }
            )
            attribute_codes["brand"] = brand_code

        supplier_name = _normalize_optional_text(row.get("supplier_name"))
        supplier_code = _resolved_code(row.get("supplier_code"), supplier_name)
        if supplier_name and supplier_code:
            concept_rows.append(
                {
                    "concept_name": supplier_name,
                    "domain_id": "Drug",
                    "concept_class_id": "Supplier",
                    "concept_code": supplier_code,
                }
            )
            attribute_codes["supplier"] = supplier_code

        drug_attribute_codes[drug_code] = attribute_codes

    for _, row in ingredient_df.iterrows():
        drug_code = _normalize_optional_text(row.get("drug_code"))
        ingredient_name = _normalize_optional_text(row.get("ingredient_name"))
        ingredient_code = _resolved_code(row.get("ingredient_code"), ingredient_name)
        if not drug_code or not ingredient_name or not ingredient_code:
            continue

        concept_rows.append(
            {
                "concept_name": ingredient_name,
                "domain_id": "Drug",
                "concept_class_id": "Ingredient",
                "concept_code": ingredient_code,
            }
        )
        ingredient_codes_by_drug.setdefault(drug_code, []).append(ingredient_code)

        amount_value = row.get("amount_value")
        amount_unit = row.get("amount_unit")
        numerator_value = row.get("numerator_value")
        numerator_unit = row.get("numerator_unit")
        denominator_value = row.get("denominator_value")
        denominator_unit = row.get("denominator_unit")

        has_strength_information = any(
            [
                not pd.isna(amount_value),
                not pd.isna(amount_unit),
                not pd.isna(numerator_value),
                not pd.isna(numerator_unit),
                not pd.isna(denominator_value),
                not pd.isna(denominator_unit)
            ]
        )

        if has_strength_information:
            ds_rows.append(
                {
                    "drug_concept_code": drug_code,
                    "ingredient_concept_code": ingredient_code,
                    "amount_value": amount_value,
                    "amount_unit": amount_unit,
                    "numerator_value": numerator_value,
                    "numerator_unit": numerator_unit,
                    "denominator_value": denominator_value,
                    "denominator_unit": denominator_unit,
                    "box_size": None,
                }
            )




    for _, row in drug_df.iterrows():
        drug_code = _normalize_optional_text(row.get("drug_code"))
        if not drug_code:
            continue

        attribute_codes = drug_attribute_codes.get(drug_code, {})
        for code in attribute_codes.values():
            relationship_rows.append(
                {
                    "concept_code_1": drug_code,
                    "concept_code_2": code,
                }
            )

        for ingredient_code in ingredient_codes_by_drug.get(drug_code, []):
            relationship_rows.append(
                {
                    "concept_code_1": drug_code,
                    "concept_code_2": ingredient_code,
                }
            )

    drug_concept_stage = pd.DataFrame(
        concept_rows,
        columns=["concept_name", "domain_id", "concept_class_id", "concept_code"],
    )
    if not drug_concept_stage.empty:
        drug_concept_stage = drug_concept_stage.drop_duplicates().reset_index(drop=True)

    internal_relationship_stage = pd.DataFrame(
        relationship_rows,
        columns=["concept_code_1", "concept_code_2"],
    )
    if not internal_relationship_stage.empty:
        internal_relationship_stage = internal_relationship_stage.drop_duplicates().reset_index(drop=True)

    ds_stage = pd.DataFrame(
        ds_rows,
        columns=[
            "drug_concept_code",
            "ingredient_concept_code",
            "amount_value",
            "amount_unit",
            "numerator_value",
            "numerator_unit",
            "denominator_value",
            "denominator_unit",
            "box_size",
        ],
    )
    if not ds_stage.empty:
        box_size_by_drug = {}
        for _, row in drug_df.iterrows():
            drug_code = _normalize_optional_text(row.get("drug_code"))
            if not drug_code:
                continue
            if drug_code not in box_size_by_drug and row.get("box_size") is not None:
                box_size_by_drug[drug_code] = row.get("box_size")

        ds_stage["box_size"] = ds_stage["drug_concept_code"].map(box_size_by_drug)
        ds_stage = ds_stage.drop_duplicates().reset_index(drop=True)

    return NormalizedDrugStructureResult(
        drug_concept_stage=drug_concept_stage,
        internal_relationship_stage=internal_relationship_stage,
        ds_stage=ds_stage,
    )


class LlmDrugStructurer(LlmBatchRunner):
    """Extracts ingredients, strengths, brands, suppliers and box sizes from drug source rows.

    Input rows must already be classified as drugs (see ``DrugDeviceClassifier``).
    """

    dictionary_context_stages = frozenset({"ingredient", "drug"})

    def __init__(
        self,
        settings: DrugStructuringSettings,
        dictionary_markdown_file: str | os.PathLike[str] | None = None,
    ):
        super().__init__(settings.llm_mapper_responses_folder, dictionary_markdown_file)
        self.drug_structuring_prompts = settings

    @staticmethod
    def _normalize_optional_code(value: Any) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip()
        if not normalized:
            return None
        return normalized

    def structure_drugs(self, df: pd.DataFrame, drug_code_column: str) -> DrugStructureResult:
        if drug_code_column not in df.columns:
            raise ValueError(f"drug_code_column '{drug_code_column}' not found in dataframe.")

        sort_column = self._first_non_code_column(df, drug_code_column)
        sorted_df = df.copy()
        if sort_column is not None:
            sorted_df = sorted_df.sort_values(by=sort_column, kind="mergesort")
        sorted_df = sorted_df.reset_index(drop=True)
        rows_total = len(sorted_df)
        start_time = time.perf_counter()
        self._run_metrics = self._new_run_metrics()

        logger.info("Starting drug structuring for rows_total=%d batch_size=%d", rows_total, _BATCH_SIZE)

        ingredient_rows: list[dict[str, Any]] = []
        drug_rows: list[dict[str, Any]] = []

        try:
            for start in range(0, rows_total, _BATCH_SIZE):
                batch_df = sorted_df.iloc[start : start + _BATCH_SIZE].copy().reset_index(drop=True)
                batch_records = self._batch_records(batch_df, drug_code_column)

                ingredients = self._call_llm_batch(
                    stage="ingredient",
                    records=batch_records,
                    system_prompt=self.drug_structuring_prompts.ingredient_system_prompt,
                    schema=_INGREDIENT_SCHEMA,
                )
                if ingredients is not None:
                    for item in ingredients.get("results", []):
                        if not isinstance(item, dict):
                            continue
                        row_number = item.get("row_number")
                        if not isinstance(row_number, int) or not (0 <= row_number < len(batch_df)):
                            continue
                        ingredient_rows.append(
                            {
                                "drug_code": batch_df.iloc[row_number][drug_code_column],
                                "ingredient_name": item.get("ingredient_name"),
                                "ingredient_code": self._normalize_optional_code(item.get("ingredient_code")),
                                "amount_value": item.get("amount_value"),
                                "amount_unit": item.get("amount_unit"),
                                "numerator_value": item.get("numerator_value"),
                                "numerator_unit": item.get("numerator_unit"),
                                "denominator_value": item.get("denominator_value"),
                                "denominator_unit": item.get("denominator_unit"),
                            }
                        )

                drugs = self._call_llm_batch(
                    stage="drug",
                    records=batch_records,
                    system_prompt=self.drug_structuring_prompts.drug_system_prompt,
                    schema=_DRUG_SCHEMA,
                )
                if drugs is not None:
                    for item in drugs.get("results", []):
                        if not isinstance(item, dict):
                            continue
                        row_number = item.get("row_number")
                        if not isinstance(row_number, int) or not (0 <= row_number < len(batch_df)):
                            continue
                        drug_rows.append(
                            {
                                "drug_code": batch_df.iloc[row_number][drug_code_column],
                                "full_product_name": item.get("full_product_name"),
                                "brand_name": item.get("brand_name"),
                                "brand_code": self._normalize_optional_code(item.get("brand_code")),
                                "supplier_name": item.get("supplier_name"),
                                "supplier_code": self._normalize_optional_code(item.get("supplier_code")),
                                "box_size": item.get("box_size"),
                            }
                        )

                rows_processed = min(start + _BATCH_SIZE, rows_total)
                if rows_processed % _BATCH_SIZE == 0 or rows_processed == rows_total:
                    logger.info(
                        "Drug structuring progress rows_processed=%d/%d live_cost_usd=%.6f cache_hits=%d api_calls=%d "
                        "api_seconds=%.1f input_tokens=%d output_tokens=%d reasoning_tokens=%d",
                        rows_processed,
                        rows_total,
                        self._run_metrics["live_cost_usd"],
                        self._run_metrics["cache_hits"],
                        self._run_metrics["api_calls"],
                        self._run_metrics.get("api_seconds", 0.0),
                        self._run_metrics.get("input_tokens", 0),
                        self._run_metrics.get("output_tokens", 0),
                        self._run_metrics.get("reasoning_tokens", 0),
                    )
        finally:
            run_metrics = self._run_metrics or self._new_run_metrics()
            self._run_metrics = None

        ingredient_df = pd.DataFrame(
            ingredient_rows,
            columns=[
                "drug_code",
                "ingredient_name",
                "ingredient_code",
                "amount_value",
                "amount_unit",
                "numerator_value",
                "numerator_unit",
                "denominator_value",
                "denominator_unit",
            ],
        )
        drug_df = pd.DataFrame(
            drug_rows,
            columns=[
                "drug_code",
                "full_product_name",
                "brand_name",
                "brand_code",
                "supplier_name",
                "supplier_code",
                "box_size",
            ],
        )

        if not ingredient_df.empty:
            ingredient_df = ingredient_df.drop_duplicates().reset_index(drop=True)
        if not drug_df.empty:
            drug_df = drug_df.drop_duplicates().reset_index(drop=True)

        elapsed_seconds = time.perf_counter() - start_time
        logger.info(
            "Drug structuring complete rows_processed=%d rows_total=%d live_cost_usd=%.6f cache_hits=%d api_calls=%d content_filter_events=%d elapsed_seconds=%.2f api_seconds=%.1f input_tokens=%d output_tokens=%d reasoning_tokens=%d output_rows_ingredient=%d output_rows_drug=%d",
            rows_total,
            rows_total,
            run_metrics["live_cost_usd"],
            run_metrics["cache_hits"],
            run_metrics["api_calls"],
            run_metrics["content_filter_events"],
            elapsed_seconds,
            run_metrics.get("api_seconds", 0.0),
            run_metrics.get("input_tokens", 0),
            run_metrics.get("output_tokens", 0),
            run_metrics.get("reasoning_tokens", 0),
            len(ingredient_df),
            len(drug_df),
        )

        return DrugStructureResult(ingredient_df=ingredient_df, drug_df=drug_df)



