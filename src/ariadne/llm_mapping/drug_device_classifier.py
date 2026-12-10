import logging
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ariadne.llm_mapping.llm_batch_runner import LlmBatchRunner
from ariadne.utils.settings import DrugDeviceClassificationSettings

logger = logging.getLogger(__name__)

_CLASSIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "row_number": {"type": "integer"},
                    "category": {"type": "string", "enum": ["drug", "device", "other"]},
                },
                "required": ["row_number", "category"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


class DrugDeviceClassificationError(RuntimeError):
    """Raised when a source row could not be classified."""


@dataclass(frozen=True)
class DrugDeviceSplit:
    """The input rows split by category; the frames keep all input columns.

    ``classification_df`` has columns ``drug_code`` and ``category`` (``drug``, ``device`` or ``other``).
    """

    drug_df: pd.DataFrame
    device_df: pd.DataFrame
    other_df: pd.DataFrame
    classification_df: pd.DataFrame


class DrugDeviceClassifier(LlmBatchRunner):
    """Classifies source rows as drug, device or other using an LLM."""

    def __init__(self, settings: DrugDeviceClassificationSettings):
        super().__init__(settings.llm_mapper_responses_folder)
        self.settings = settings

    @staticmethod
    def _normalize_category(value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"drug", "device", "other"}:
            return text
        if "drug" in text:
            return "drug"
        if "device" in text:
            return "device"
        return "other"

    def _classify_batch(self, batch_df: pd.DataFrame, drug_code_column: str) -> list[str]:
        records = self._batch_records(batch_df, drug_code_column)
        classified = self._call_llm_batch(
            stage="classify",
            records=records,
            system_prompt=self.settings.system_prompt,
            schema=_CLASSIFICATION_SCHEMA,
        )
        first_code = batch_df.iloc[0][drug_code_column]
        if classified is None:
            raise DrugDeviceClassificationError(
                f"The LLM returned no classification for a batch of {len(batch_df)} rows starting at code "
                f"'{first_code}' (content filter triggered?)."
            )

        category_by_row: dict[int, str] = {}
        for item in classified.get("results", []):
            if isinstance(item, dict) and isinstance(item.get("row_number"), int):
                category_by_row[item["row_number"]] = self._normalize_category(item.get("category"))

        missing = [row for row in range(len(batch_df)) if row not in category_by_row]
        if missing:
            codes = [str(batch_df.iloc[row][drug_code_column]) for row in missing]
            raise DrugDeviceClassificationError(f"The LLM did not classify these codes: {codes}.")
        return [category_by_row[row] for row in range(len(batch_df))]

    def classify(self, df: pd.DataFrame, drug_code_column: str) -> DrugDeviceSplit:
        """Splits ``df`` into drug, device and other rows.

        Args:
            df: Source rows with a unique code column and any further descriptive columns.
            drug_code_column: Name of the code column.

        Raises:
            DrugDeviceClassificationError: If any row could not be classified.
        """
        if drug_code_column not in df.columns:
            raise ValueError(f"drug_code_column '{drug_code_column}' not found in dataframe.")
        if df[drug_code_column].isna().any():
            raise ValueError(f"drug_code_column '{drug_code_column}' contains empty values.")
        if df[drug_code_column].duplicated().any():
            raise ValueError(f"drug_code_column '{drug_code_column}' contains duplicate values.")

        sort_column = self._first_non_code_column(df, drug_code_column)
        sorted_df = df.copy()
        if sort_column is not None:
            sorted_df = sorted_df.sort_values(by=sort_column, kind="mergesort")
        sorted_df = sorted_df.reset_index(drop=True)

        batch_size = self.settings.batch_size
        rows_total = len(sorted_df)
        start_time = time.perf_counter()
        self._run_metrics = self._new_run_metrics()
        logger.info("Starting drug/device classification for rows_total=%d batch_size=%d", rows_total, batch_size)

        categories: list[str] = []
        try:
            for start in range(0, rows_total, batch_size):
                batch_df = sorted_df.iloc[start : start + batch_size].reset_index(drop=True)
                categories.extend(self._classify_batch(batch_df, drug_code_column))
                rows_processed = len(categories)
                if rows_processed % batch_size == 0 or rows_processed == rows_total:
                    logger.info(
                        "Drug/device classification progress rows_processed=%d/%d live_cost_usd=%.6f cache_hits=%d "
                        "api_calls=%d",
                        rows_processed,
                        rows_total,
                        self._run_metrics["live_cost_usd"],
                        self._run_metrics["cache_hits"],
                        self._run_metrics["api_calls"],
                    )
        finally:
            run_metrics = self._run_metrics
            self._run_metrics = None

        category_series = pd.Series(categories, index=sorted_df.index, dtype=object)
        classification_df = pd.DataFrame(
            {"drug_code": sorted_df[drug_code_column], "category": category_series}
        )
        drug_df = sorted_df[category_series == "drug"].reset_index(drop=True)
        device_df = sorted_df[category_series == "device"].reset_index(drop=True)
        other_df = sorted_df[category_series == "other"].reset_index(drop=True)

        if not other_df.empty:
            logger.warning(
                "%d rows were classified as neither drug nor device: %s",
                len(other_df),
                other_df[drug_code_column].astype(str).tolist()[:20],
            )
        logger.info(
            "Drug/device classification complete rows_total=%d drugs=%d devices=%d other=%d live_cost_usd=%.6f "
            "cache_hits=%d api_calls=%d elapsed_seconds=%.2f",
            rows_total,
            len(drug_df),
            len(device_df),
            len(other_df),
            run_metrics["live_cost_usd"],
            run_metrics["cache_hits"],
            run_metrics["api_calls"],
            time.perf_counter() - start_time,
        )
        return DrugDeviceSplit(
            drug_df=drug_df,
            device_df=device_df,
            other_df=other_df,
            classification_df=classification_df,
        )
