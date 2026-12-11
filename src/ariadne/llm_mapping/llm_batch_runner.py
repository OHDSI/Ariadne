import hashlib
import json
import logging
import os
import re
import time
from typing import Any

import pandas as pd

from ariadne.utils.gen_ai_api import get_llm_response
from ariadne.utils.utils import resolve_path

logger = logging.getLogger(__name__)


class LlmBatchRunner:
    """Shared machinery for stages that send batches of source rows to the LLM.

    Provides on-disk response caching (relied on for cost control and reproducibility), optional source dictionary
    context for selected stages, run metrics and cost tracking.
    """

    # Stages whose system prompt is extended with the source dictionary.
    dictionary_context_stages: frozenset[str] = frozenset()

    def __init__(
        self,
        responses_folder: str | os.PathLike[str],
        dictionary_markdown_file: str | os.PathLike[str] | None = None,
    ):
        self.responses_folder = os.fspath(responses_folder)
        os.makedirs(self.responses_folder, exist_ok=True)
        self._cost = 0.0
        self._dictionary_context_markdown = self._load_dictionary_context(dictionary_markdown_file)
        self._run_metrics: dict[str, Any] | None = None

    @staticmethod
    def _new_run_metrics() -> dict[str, Any]:
        return {
            "live_cost_usd": 0.0,
            "api_calls": 0,
            "cache_hits": 0,
            "content_filter_events": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "api_seconds": 0.0,
        }

    def _increment_run_metric(self, metric_name: str, amount: int | float = 1) -> None:
        if self._run_metrics is None:
            return
        self._run_metrics[metric_name] = self._run_metrics.get(metric_name, 0) + amount

    @staticmethod
    def _load_dictionary_context(dictionary_markdown_file: str | os.PathLike[str] | None) -> str | None:
        if not dictionary_markdown_file:
            return None
        resolved_dictionary_path = resolve_path(os.fspath(dictionary_markdown_file))
        try:
            with open(resolved_dictionary_path, "r", encoding="utf-8") as file_handle:
                return file_handle.read().strip()
        except OSError as exc:
            raise ValueError(
                f"Could not read dictionary_markdown_file '{resolved_dictionary_path}': {exc}"
            ) from exc

    def _effective_system_prompt(self, stage: str, system_prompt: str) -> str:
        if stage not in self.dictionary_context_stages or not self._dictionary_context_markdown:
            return system_prompt

        return (
            f"{system_prompt.rstrip()}\n\n"
            "# Additional source dictionary context\n"
            "Use this dictionary only as source field semantics/context. "
            "Do not copy text blindly when extracting values.\n\n"
            f"{self._dictionary_context_markdown}"
        )

    @staticmethod
    def _extract_json_dict(response_text: str) -> dict[str, Any] | None:
        response_json_match = re.search(r"{.*}", response_text, flags=re.DOTALL)
        if not response_json_match:
            return None
        try:
            return json.loads(response_json_match.group(0))
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _first_non_code_column(df: pd.DataFrame, drug_code_column: str) -> str | None:
        for column in df.columns:
            if column != drug_code_column:
                return column
        return None

    @staticmethod
    def _batch_records(batch_df: pd.DataFrame, drug_code_column: str) -> list[dict[str, Any]]:
        payload_df = batch_df.drop(columns=[drug_code_column]).reset_index(drop=True)
        records: list[dict[str, Any]] = []
        for row_number, (_, row) in enumerate(payload_df.iterrows()):
            record = {"row_number": row_number}
            record.update(row.to_dict())
            records.append(record)
        return records

    def _cache_key(self, stage: str, records: list[dict[str, Any]], system_prompt: str) -> str:
        payload = json.dumps(
            {"stage": stage, "rows": records, "system_prompt": system_prompt},
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _call_llm_batch(
        self,
        stage: str,
        records: list[dict[str, Any]],
        system_prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any] | None:
        effective_system_prompt = self._effective_system_prompt(stage, system_prompt)
        cache_key = self._cache_key(stage, records, effective_system_prompt)
        response_file = os.path.join(self.responses_folder, f"drug_structurer_{stage}_{cache_key}.txt")

        if os.path.exists(response_file):
            self._increment_run_metric("cache_hits")
            logger.debug("Using cached LLM response for stage=%s rows=%d", stage, len(records))
            with open(response_file, "r", encoding="utf-8") as f:
                response = f.read()
            if response == "*Content filter triggered*":
                self._increment_run_metric("content_filter_events")
                logger.warning("Content filter triggered for cached stage=%s rows=%d cache_key=%s", stage, len(records), cache_key)
                return None
            parsed_cached = self._extract_json_dict(response)
            if parsed_cached is None:
                raise ValueError(f"Could not parse cached response from {response_file}.")
            return parsed_cached

        prompt = (
            "Process the provided JSON rows and return structured output exactly as requested.\n"
            "Input JSON:\n"
            f"{json.dumps({'rows': records}, ensure_ascii=False)}"
        )

        input_file = os.path.join(self.responses_folder, f"drug_structurer_{stage}_{cache_key}_input.txt")
        with open(input_file, "w", encoding="utf-8") as f:
            f.write(f"# System prompt\n{effective_system_prompt}\n\n# User prompt\n{prompt}\n")

        call_start = time.perf_counter()
        response_with_usage = get_llm_response(
            prompt=prompt,
            system_prompt=effective_system_prompt,
            json_schema=schema,
            json_schema_name=f"drug_structurer_{stage}",
        )
        call_seconds = time.perf_counter() - call_start
        self._increment_run_metric("api_calls")
        self._increment_run_metric("api_seconds", call_seconds)
        response = response_with_usage["content"]
        if not response:
            self._increment_run_metric("content_filter_events")
            logger.warning("Content filter triggered for stage=%s rows=%d cache_key=%s", stage, len(records), cache_key)
            with open(response_file, "w", encoding="utf-8") as f:
                f.write("*Content filter triggered*")
            return None

        usage = response_with_usage["usage"]
        batch_cost = usage["total_cost_usd"]
        self._cost = self._cost + batch_cost
        self._increment_run_metric("live_cost_usd", batch_cost)
        # output_tokens includes reasoning_tokens
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        reasoning_tokens = int(usage.get("reasoning_tokens") or 0)
        self._increment_run_metric("input_tokens", input_tokens)
        self._increment_run_metric("output_tokens", output_tokens)
        self._increment_run_metric("reasoning_tokens", reasoning_tokens)
        logger.debug(
            "Completed LLM API call for stage=%s rows=%d seconds=%.2f input_tokens=%d output_tokens=%d "
            "reasoning_tokens=%d batch_cost_usd=%.6f total_cost_usd=%.6f",
            stage,
            len(records),
            call_seconds,
            input_tokens,
            output_tokens,
            reasoning_tokens,
            batch_cost,
            self._cost,
        )

        with open(response_file, "w", encoding="utf-8") as f:
            f.write(response)

        parsed = response_with_usage.get("parsed_json")
        if isinstance(parsed, dict):
            return parsed

        parsed = self._extract_json_dict(response)
        if parsed is None:
            raise ValueError(f"Could not parse {stage} response JSON.")
        return parsed

    def get_total_cost(self) -> float:
        return self._cost
