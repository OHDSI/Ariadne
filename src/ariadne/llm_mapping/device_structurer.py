import logging
import os
import time
from typing import Any

import pandas as pd

from ariadne.llm_mapping.llm_batch_runner import LlmBatchRunner
from ariadne.utils.settings import DeviceStructuringSettings

logger = logging.getLogger(__name__)

_BATCH_SIZE = 25

_DEVICE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "row_number": {"type": "integer"},
                    "full_device_name": {"type": ["string", "null"]},
                },
                "required": ["row_number", "full_device_name"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}

DEVICE_CONCEPT_STAGE_COLUMNS = ["concept_name", "domain_id", "concept_class_id", "concept_code"]


class DeviceStructurer(LlmBatchRunner):
    """Extracts the full device name of device source rows and turns it into drug concept stage rows."""

    dictionary_context_stages = frozenset({"device"})

    def __init__(
        self,
        settings: DeviceStructuringSettings,
        dictionary_markdown_file: str | os.PathLike[str] | None = None,
    ):
        super().__init__(settings.llm_mapper_responses_folder, dictionary_markdown_file)
        self.settings = settings

    def structure_devices(self, df: pd.DataFrame, drug_code_column: str) -> pd.DataFrame:
        """Returns a DataFrame with columns ``drug_code`` and ``full_device_name``."""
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
        logger.info("Starting device structuring for rows_total=%d batch_size=%d", rows_total, _BATCH_SIZE)

        device_rows: list[dict[str, Any]] = []
        try:
            for start in range(0, rows_total, _BATCH_SIZE):
                batch_df = sorted_df.iloc[start : start + _BATCH_SIZE].reset_index(drop=True)
                devices = self._call_llm_batch(
                    stage="device",
                    records=self._batch_records(batch_df, drug_code_column),
                    system_prompt=self.settings.system_prompt,
                    schema=_DEVICE_SCHEMA,
                )
                if devices is not None:
                    for item in devices.get("results", []):
                        if not isinstance(item, dict):
                            continue
                        row_number = item.get("row_number")
                        if not isinstance(row_number, int) or not (0 <= row_number < len(batch_df)):
                            continue
                        device_rows.append(
                            {
                                "drug_code": batch_df.iloc[row_number][drug_code_column],
                                "full_device_name": item.get("full_device_name"),
                            }
                        )
                rows_processed = min(start + _BATCH_SIZE, rows_total)
                logger.info(
                    "Device structuring progress rows_processed=%d/%d live_cost_usd=%.6f cache_hits=%d api_calls=%d",
                    rows_processed,
                    rows_total,
                    self._run_metrics["live_cost_usd"],
                    self._run_metrics["cache_hits"],
                    self._run_metrics["api_calls"],
                )
        finally:
            run_metrics = self._run_metrics
            self._run_metrics = None

        device_df = pd.DataFrame(device_rows, columns=["drug_code", "full_device_name"])
        if not device_df.empty:
            device_df = device_df.drop_duplicates().reset_index(drop=True)
        logger.info(
            "Device structuring complete rows_total=%d output_rows=%d live_cost_usd=%.6f cache_hits=%d api_calls=%d "
            "content_filter_events=%d elapsed_seconds=%.2f",
            rows_total,
            len(device_df),
            run_metrics["live_cost_usd"],
            run_metrics["cache_hits"],
            run_metrics["api_calls"],
            run_metrics["content_filter_events"],
            time.perf_counter() - start_time,
        )
        return device_df


def normalize_devices(device_df: pd.DataFrame) -> pd.DataFrame:
    """Converts structured devices to drug concept stage rows (``Device`` domain and class).

    The device concept code is the source code, as for drugs.
    """
    rows: list[dict[str, Any]] = []
    for _, row in device_df.iterrows():
        drug_code = row.get("drug_code")
        full_device_name = row.get("full_device_name")
        if drug_code is None or pd.isna(drug_code) or full_device_name is None or pd.isna(full_device_name):
            continue
        drug_code = str(drug_code).strip()
        full_device_name = str(full_device_name).strip()
        if not drug_code or not full_device_name:
            continue
        rows.append(
            {
                "concept_name": full_device_name,
                "domain_id": "Device",
                "concept_class_id": "Device",
                "concept_code": drug_code,
            }
        )
    result = pd.DataFrame(rows, columns=DEVICE_CONCEPT_STAGE_COLUMNS)
    if not result.empty:
        result = result.drop_duplicates().reset_index(drop=True)
    return result
