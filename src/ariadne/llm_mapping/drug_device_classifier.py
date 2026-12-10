import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd

from ariadne.llm_mapping.llm_batch_runner import LlmBatchRunner
from ariadne.utils.gen_ai_api import DecisionModelApiError, get_decision_model_response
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


CATEGORIES = ["drug", "device", "other"]
QUESTION_ID = "category"

METHOD_DECISION_MODEL = "decision_model"
METHOD_LLM = "llm"


class DrugDeviceClassificationError(RuntimeError):
    """Raised when a source row could not be classified."""


@dataclass(frozen=True)
class DrugDeviceSplit:
    """The input rows split by category; the frames keep all input columns.

    ``classification_df`` has columns ``drug_code``, ``category`` (``drug``, ``device`` or ``other``), ``map_method``
    (``decision_model`` or ``llm``) and ``probability`` (of the category; empty for ``llm``).
    """

    drug_df: pd.DataFrame
    device_df: pd.DataFrame
    other_df: pd.DataFrame
    classification_df: pd.DataFrame


class DrugDeviceClassifier(LlmBatchRunner):
    """Classifies source rows as drug, device or other.

    A System One decision model answers one ``choice`` question per row. If the top category has probability above
    ``threshold`` it is the result; otherwise the row is classified by the LLM in batches.
    """

    def __init__(self, settings: DrugDeviceClassificationSettings):
        if not settings.instructions.strip():
            raise ValueError("drug_device_classification.instructions must be set.")
        super().__init__(settings.llm_mapper_responses_folder)
        self.settings = settings
        self.decision_responses_folder = settings.responses_folder
        os.makedirs(self.decision_responses_folder, exist_ok=True)
        self._input_tokens = 0
        self._output_tokens = 0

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

    @staticmethod
    def _build_state(row: Mapping[str, Any], drug_code_column: str) -> dict[str, Any]:
        state = {}
        for column, value in row.items():
            if column == drug_code_column:
                continue
            if hasattr(value, "item"):
                value = value.item()
            if value is None or pd.isna(value) or str(value).strip() == "":
                continue
            state[str(column)] = value
        return state

    def _build_request(self, state: dict[str, Any], dictionary: str | None) -> dict[str, Any]:
        instructions = self.settings.instructions.replace("{dictionary}", (dictionary or "").strip())
        return {
            "state": state,
            "questions": {
                QUESTION_ID: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {category: {"name": category} for category in CATEGORIES},
                }
            },
        }

    @staticmethod
    def _parse_answer(response: Mapping[str, Any]) -> dict[str, float]:
        try:
            raw = response["answers"][QUESTION_ID]["probabilities"]
            probabilities = {str(k): float(v) for k, v in raw.items()}
        except (KeyError, TypeError, ValueError) as e:
            raise DrugDeviceClassificationError(f"Unexpected decision model response: {e}") from e
        missing = [category for category in CATEGORIES if category not in probabilities]
        if missing:
            raise DrugDeviceClassificationError(f"Decision model response is missing options: {missing}")
        return {category: probabilities[category] for category in CATEGORIES}

    def _score_row(self, code: str, state: dict[str, Any], dictionary: str | None) -> dict[str, float]:
        """Category probabilities for one row, from cache or the decision model API."""
        file_part = re.sub(r"[^\w.-]", "_", code)
        response_file = os.path.join(self.decision_responses_folder, f"response_{file_part}.json")
        if os.path.exists(response_file):
            with open(response_file, "r", encoding="utf-8") as f:
                return self._parse_answer(json.load(f))

        request_body = self._build_request(state, dictionary)
        try:
            response = get_decision_model_response(
                request_body["state"],
                request_body["questions"],
                timeout_seconds=self.settings.timeout_seconds,
                max_retries=self.settings.max_retries,
            )
        except DecisionModelApiError as e:
            raise DrugDeviceClassificationError(f"Decision model failed for code '{code}': {e}") from e
        probabilities = self._parse_answer(response)
        usage = response.get("usage") or {}
        self._input_tokens += int(usage.get("input_tokens") or 0)
        self._output_tokens += int(usage.get("output_tokens") or 0)

        with open(response_file, "w", encoding="utf-8") as f:
            json.dump(response, f, indent=2)
        request_file = os.path.join(self.decision_responses_folder, f"request_{file_part}.json")
        with open(request_file, "w", encoding="utf-8") as f:
            json.dump(request_body, f, indent=2, ensure_ascii=False)
        return probabilities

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

    def classify(self, df: pd.DataFrame, drug_code_column: str, dictionary: str | None = None) -> DrugDeviceSplit:
        """Splits ``df`` into drug, device and other rows.

        Args:
            df: Source rows with a unique code column and any further descriptive columns.
            drug_code_column: Name of the code column.
            dictionary: Optional text describing the columns; substituted for ``{dictionary}`` in the decision
                model instructions.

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

        categories: list[str | None] = [None] * rows_total
        methods: list[str | None] = [None] * rows_total
        probabilities: list[float | None] = [None] * rows_total
        try:
            for n, (position, row) in enumerate(sorted_df.iterrows(), start=1):
                code = str(row[drug_code_column])
                scores = self._score_row(code, self._build_state(row, drug_code_column), dictionary)
                best = max(scores, key=scores.get)
                if scores[best] > self.settings.threshold:
                    categories[position] = best
                    methods[position] = METHOD_DECISION_MODEL
                    probabilities[position] = scores[best]
                if n % 25 == 0:
                    logger.info("Decision model scored %d / %d rows", n, rows_total)

            uncertain = [i for i, category in enumerate(categories) if category is None]
            logger.info("Routing %d of %d rows to the LLM", len(uncertain), rows_total)
            for start in range(0, len(uncertain), batch_size):
                positions = uncertain[start : start + batch_size]
                batch_df = sorted_df.iloc[positions].reset_index(drop=True)
                for position, category in zip(positions, self._classify_batch(batch_df, drug_code_column)):
                    categories[position] = category
                    methods[position] = METHOD_LLM
                rows_processed = min(start + batch_size, len(uncertain))
                logger.info(
                    "Drug/device LLM progress rows_processed=%d/%d live_cost_usd=%.6f cache_hits=%d api_calls=%d",
                    rows_processed,
                    len(uncertain),
                    self._run_metrics["live_cost_usd"],
                    self._run_metrics["cache_hits"],
                    self._run_metrics["api_calls"],
                )
        finally:
            run_metrics = self._run_metrics
            self._run_metrics = None

        category_series = pd.Series(categories, index=sorted_df.index, dtype=object)
        classification_df = pd.DataFrame(
            {
                "drug_code": sorted_df[drug_code_column],
                "category": category_series,
                "map_method": pd.Series(methods, index=sorted_df.index, dtype=object),
                "probability": pd.Series(probabilities, index=sorted_df.index, dtype=float),
            }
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

    def get_total_cost(self) -> float:
        """Cost in USD of the non-cached decision model and LLM calls made by this classifier."""
        decision_model_cost = (
            self._input_tokens * self.settings.input_cost_per_million
            + self._output_tokens * self.settings.output_cost_per_million
        ) / 1_000_000
        return decision_model_cost + self._cost
