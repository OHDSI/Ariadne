# Copyright 2025 Observational Health Data Sciences and Informatics
#
# This file is part of Ariadne
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Maps drug rows directly to OMOP dose form concepts.

A System One decision model (e.g. TypeSafe's Jev) answers one ``choice`` question per drug over the allowed dose
forms. Some dose forms are ambiguous with each other (e.g. cream vs. ointment); these are grouped into *buckets*
in the dose form selection file. Per drug:

- If one dose form, or the summed probability of a bucket, is above ``threshold``, that is the result. A bucket
  returns all its dose forms (one row each), even when only a single member is above the threshold.
- Otherwise the dose forms with probability above ``llm_candidate_threshold`` are sent to an LLM that picks one.
  If it picks a bucket member, all members of the bucket are returned.

Failures (API errors, unusable answers) raise :class:`DoseFormMappingError`.
"""

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv

from ariadne.utils.gen_ai_api import get_llm_response
from ariadne.utils.settings import DoseFormMapperSettings

load_dotenv()

logger = logging.getLogger(__name__)

QUESTION_ID = "dose_form"
API_KEY_ENV_VAR = "TYPESAFE_API_KEY"
_RETRY_STATUS_CODES = {429, 500, 502, 503, 504}

METHOD_DECISION_MODEL = "decision_model"
METHOD_BUCKET = "bucket"
METHOD_LLM = "llm"

OUTPUT_COLUMNS = ["dose_form_concept_id", "dose_form_concept_name", "map_method", "probability"]


class DoseFormMappingError(Exception):
    """Raised when a dose form cannot be determined (API failure or unusable answer)."""


class DoseFormCatalog:
    """The allowed dose forms and their buckets."""

    def __init__(self, dose_forms: pd.DataFrame):
        missing = {"concept_id", "concept_name", "bucket"} - set(dose_forms.columns)
        if missing:
            raise ValueError(f"Dose forms file is missing columns: {sorted(missing)}")
        self.names: Dict[int, str] = {}
        self.bucket_of: Dict[int, Optional[str]] = {}
        self._bucket_members: Dict[str, List[int]] = {}
        for row in dose_forms.itertuples():
            concept_id = int(row.concept_id)
            if concept_id in self.names:
                raise ValueError(f"Duplicate dose form concept_id {concept_id}.")
            bucket = str(row.bucket).strip() if pd.notna(row.bucket) and str(row.bucket).strip() else None
            self.names[concept_id] = str(row.concept_name)
            self.bucket_of[concept_id] = bucket
            if bucket is not None:
                self._bucket_members.setdefault(bucket, []).append(concept_id)
        if not self.names:
            raise ValueError("Dose forms file is empty.")

    @classmethod
    def from_csv(cls, path: str) -> "DoseFormCatalog":
        return cls(pd.read_csv(path))

    @property
    def concept_ids(self) -> List[int]:
        return list(self.names.keys())

    def expand(self, concept_id: int) -> List[int]:
        """The concept itself, or all members of its bucket."""
        bucket = self.bucket_of[concept_id]
        return list(self._bucket_members[bucket]) if bucket is not None else [concept_id]

    def group_probabilities(self, probabilities: Mapping[int, float]) -> Dict[Tuple[int, ...], float]:
        """Probability per group: the sum over a bucket's members, or the dose form's own for non-bucket forms."""
        groups: Dict[Tuple[int, ...], float] = {}
        for concept_id, probability in probabilities.items():
            group = tuple(self.expand(concept_id))
            groups[group] = groups.get(group, 0.0) + probability
        return groups

    def confident_selection(
        self, probabilities: Mapping[int, float], threshold: float
    ) -> Optional[Tuple[List[int], float]]:
        """
        Returns (dose form concept IDs, probability) of the group with probability > ``threshold``, or None.

        Callers must use ``threshold >= 0.5`` so that at most one group can qualify.
        """
        groups = self.group_probabilities(probabilities)
        best_group = max(groups, key=groups.get)
        if groups[best_group] > threshold:
            return list(best_group), groups[best_group]
        return None


def _plain(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _safe_file_part(key: str) -> str:
    return re.sub(r"[^\w.-]", "_", key)


class DoseFormMapper:
    """Maps drug rows to dose form concepts with a decision model and an LLM fallback."""

    def __init__(self, settings: DoseFormMapperSettings):
        if not settings.instructions.strip():
            raise ValueError("dose_form_mapping.instructions must be set.")
        if not settings.llm_system_prompt.strip():
            raise ValueError("dose_form_mapping.llm_system_prompt must be set.")
        self.settings = settings
        self.catalog = DoseFormCatalog.from_csv(settings.dose_forms_file)
        self.responses_folder = settings.responses_folder
        os.makedirs(self.responses_folder, exist_ok=True)
        self._input_tokens = 0
        self._output_tokens = 0
        self._llm_cost = 0.0

    def _call_api(self, request_body: Dict[str, Any]) -> Dict[str, Any]:
        api_key = os.getenv(API_KEY_ENV_VAR)
        if not api_key:
            raise EnvironmentError(f"Environment variable {API_KEY_ENV_VAR} is not set.")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        last_error: Optional[Exception] = None
        for attempt in range(self.settings.max_retries + 1):
            if attempt > 0:
                time.sleep(2 ** (attempt - 1))
            try:
                response = requests.post(
                    self.settings.api_url,
                    headers=headers,
                    json=request_body,
                    timeout=self.settings.timeout_seconds,
                )
            except (requests.ConnectionError, requests.Timeout) as e:
                last_error = e
                continue
            if response.status_code in _RETRY_STATUS_CODES:
                last_error = DoseFormMappingError(f"HTTP {response.status_code}: {response.text[:500]}")
                continue
            if response.status_code != 200:
                raise DoseFormMappingError(f"HTTP {response.status_code}: {response.text[:500]}")
            try:
                return response.json()
            except ValueError as e:
                raise DoseFormMappingError(f"Response is not valid JSON: {e}") from e
        raise DoseFormMappingError(
            f"Decision model call failed after {self.settings.max_retries + 1} attempts: {last_error}"
        )

    @staticmethod
    def parse_answer(response: Mapping[str, Any], option_keys: List[str]) -> Tuple[Dict[int, float], Optional[float]]:
        """
        Extracts per-dose-form probabilities and confidence from a System One response.

        Raises:
            DoseFormMappingError: If the answer is missing or does not cover all options.
        """
        try:
            answer = response["answers"][QUESTION_ID]
            probabilities = {str(k): float(v) for k, v in answer["probabilities"].items()}
        except (KeyError, TypeError, ValueError) as e:
            raise DoseFormMappingError(f"Unexpected decision model response: {e}") from e
        missing = [key for key in option_keys if key not in probabilities]
        if missing:
            raise DoseFormMappingError(f"Decision model response is missing options: {missing}")
        confidence = answer.get("confidence")
        return (
            {int(key): probabilities[key] for key in option_keys},
            float(confidence) if confidence is not None else None,
        )

    @staticmethod
    def build_state(row: Mapping[str, Any]) -> Dict[str, Any]:
        """The non-empty columns of a drug row."""
        state = {}
        for column, value in row.items():
            value = _plain(value)
            if value is None or (not isinstance(value, (list, dict)) and pd.isna(value)):
                continue
            if str(value).strip() == "":
                continue
            state[str(column)] = value
        return state

    @staticmethod
    def _fill_dictionary(template: str, dictionary: Optional[str]) -> str:
        return template.replace("{dictionary}", (dictionary or "").strip())

    def build_request(self, state: Dict[str, Any], dictionary: Optional[str] = None) -> Dict[str, Any]:
        criteria = {str(concept_id): {"name": name} for concept_id, name in self.catalog.names.items()}
        return {
            "model": self.settings.model,
            "state": state,
            "questions": {
                QUESTION_ID: {
                    "type": "choice",
                    "instructions": self._fill_dictionary(self.settings.instructions, dictionary),
                    "criteria": criteria,
                }
            },
        }

    def score_drug(
        self, key: str, state: Dict[str, Any], dictionary: Optional[str] = None
    ) -> Tuple[Dict[int, float], Optional[float]]:
        """
        Gets dose form probabilities for one drug, from cache or the API.

        Returns:
            (probabilities keyed by dose form concept ID, confidence)

        Raises:
            DoseFormMappingError: If the call fails or the answer is unusable. Failures are not cached.
        """
        request_body = self.build_request(state, dictionary)
        option_keys = list(request_body["questions"][QUESTION_ID]["criteria"].keys())
        file_part = _safe_file_part(key)
        response_file = os.path.join(self.responses_folder, f"response_{file_part}.json")
        if os.path.exists(response_file):
            with open(response_file, "r", encoding="utf-8") as f:
                return self.parse_answer(json.load(f), option_keys)

        try:
            response = self._call_api(request_body)
        except requests.RequestException as e:
            raise DoseFormMappingError(str(e)) from e
        result = self.parse_answer(response, option_keys)
        usage = response.get("usage") or {}
        self._input_tokens += int(usage.get("input_tokens") or 0)
        self._output_tokens += int(usage.get("output_tokens") or 0)

        with open(response_file, "w", encoding="utf-8") as f:
            json.dump(response, f, indent=2)
        request_file = os.path.join(self.responses_folder, f"request_{file_part}.json")
        with open(request_file, "w", encoding="utf-8") as f:
            json.dump(request_body, f, indent=2, ensure_ascii=False)
        return result

    def score_drugs(self, drugs: pd.DataFrame, key_column: str, dictionary: Optional[str] = None) -> pd.DataFrame:
        """
        Returns the decision model probabilities for every drug and dose form, without applying thresholds.
        Useful for threshold tuning (see :func:`sweep_dose_form_threshold`).

        Returns:
            A long DataFrame with columns ``key`` (str), ``concept_id`` (int), ``probability`` and ``confidence``.
        """
        rows = []
        for key, _, state in self._iterate_drugs(drugs, key_column):
            probabilities, confidence = self.score_drug(key, state, dictionary)
            rows.extend(
                {"key": key, "concept_id": concept_id, "probability": probability, "confidence": confidence}
                for concept_id, probability in probabilities.items()
            )
        return pd.DataFrame(rows, columns=["key", "concept_id", "probability", "confidence"])

    @staticmethod
    def _iterate_drugs(drugs: pd.DataFrame, key_column: str):
        if key_column not in drugs.columns:
            raise ValueError(f"key_column '{key_column}' is not present in input data.")
        if drugs[key_column].isna().any():
            raise ValueError(f"key_column '{key_column}' contains empty values.")
        keys = drugs[key_column].astype(str)
        if keys.duplicated().any():
            raise ValueError(f"key_column '{key_column}' contains duplicate values.")
        for key, original_key, (_, row) in zip(keys, drugs[key_column], drugs.iterrows()):
            yield key, original_key, DoseFormMapper.build_state(row)

    def _choose_with_llm(
        self, key: str, state: Dict[str, Any], candidates: List[int], dictionary: Optional[str]
    ) -> int:
        system_prompt = self._fill_dictionary(self.settings.llm_system_prompt, dictionary)
        schema = {
            "type": "object",
            "properties": {
                "rationale": {"type": "string"},
                # Gemini rejects integer enums with large values, so IDs are strings (converted back below).
                "concept_id": {"type": "string", "enum": [str(c) for c in candidates]},
            },
            "required": ["rationale", "concept_id"],
            "additionalProperties": False,
        }
        prompt = (
            "Choose the dose form that best describes the drug product.\n"
            "Input JSON:\n"
            + json.dumps(
                {
                    "state": state,
                    "candidates": [{"concept_id": c, "concept_name": self.catalog.names[c]} for c in candidates],
                },
                ensure_ascii=False,
                default=str,
            )
        )
        cache_hash = hashlib.sha256(
            json.dumps([system_prompt, prompt], ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:12]
        response_file = os.path.join(self.responses_folder, f"llm_response_{_safe_file_part(key)}_{cache_hash}.json")

        if os.path.exists(response_file):
            with open(response_file, "r", encoding="utf-8") as f:
                parsed = json.load(f)
        else:
            response = get_llm_response(
                prompt=prompt,
                system_prompt=system_prompt,
                json_schema=schema,
                json_schema_name="dose_form_selection",
            )
            parsed = response.get("parsed_json")
            if not isinstance(parsed, dict):
                content = response.get("content")
                if not content:
                    raise DoseFormMappingError(f"LLM returned no content for drug '{key}'.")
                match = re.search(r"{.*}", content, flags=re.DOTALL)
                try:
                    parsed = json.loads(match.group(0)) if match else None
                except json.JSONDecodeError:
                    parsed = None
                if not isinstance(parsed, dict):
                    raise DoseFormMappingError(f"Could not parse LLM response for drug '{key}'.")
            self._llm_cost += float((response.get("usage") or {}).get("total_cost_usd") or 0.0)
            # The choice is validated against the candidates below, on cache hits too.
            with open(response_file, "w", encoding="utf-8") as f:
                json.dump(parsed, f, indent=2, ensure_ascii=False)

        try:
            concept_id = int(parsed["concept_id"])
        except (KeyError, TypeError, ValueError) as e:
            raise DoseFormMappingError(f"LLM answer for drug '{key}' has no usable concept_id: {parsed}") from e
        if concept_id not in candidates:
            raise DoseFormMappingError(
                f"LLM answer for drug '{key}' ({concept_id}) is not one of the candidates {candidates}."
            )
        return concept_id

    def _result_rows(self, concept_ids: List[int], method: str, probability: Optional[float]) -> List[Dict[str, Any]]:
        return [
            {
                "dose_form_concept_id": concept_id,
                "dose_form_concept_name": self.catalog.names[concept_id],
                "map_method": method,
                "probability": probability,
            }
            for concept_id in concept_ids
        ]

    def map_drug(self, key: str, state: Dict[str, Any], dictionary: Optional[str] = None) -> List[Dict[str, Any]]:
        """Maps one drug; returns one row per resulting dose form."""
        probabilities, _ = self.score_drug(key, state, dictionary)
        selection = self.catalog.confident_selection(probabilities, self.settings.threshold)
        if selection is not None:
            concept_ids, probability = selection
            method = METHOD_BUCKET if self.catalog.bucket_of[concept_ids[0]] is not None else METHOD_DECISION_MODEL
            return self._result_rows(concept_ids, method, probability)

        candidates = sorted(
            (c for c, p in probabilities.items() if p > self.settings.llm_candidate_threshold),
            key=lambda c: probabilities[c],
            reverse=True,
        )
        if not candidates:
            raise DoseFormMappingError(
                f"No dose form for drug '{key}' has probability above {self.settings.llm_candidate_threshold}."
            )
        chosen = self._choose_with_llm(key, state, candidates, dictionary)
        return self._result_rows(self.catalog.expand(chosen), METHOD_LLM, None)

    def map_terms(self, drugs: pd.DataFrame, key_column: str, dictionary: Optional[str] = None) -> pd.DataFrame:
        """
        Maps drug rows to dose forms.

        Args:
            drugs: One row per drug. All non-empty columns are given to the models as the drug's description.
            key_column: Column uniquely identifying each drug (also used for caching).
            dictionary: Optional text (e.g. markdown) describing the columns of ``drugs``. Substituted for
                ``{dictionary}`` in the decision model instructions and the LLM system prompt.

        Returns:
            A long DataFrame with ``key_column`` plus ``dose_form_concept_id``, ``dose_form_concept_name``,
            ``map_method`` (``decision_model``, ``bucket`` or ``llm``) and ``probability`` (of the dose form or
            summed over its bucket; empty for ``llm``). Drugs with a bucket result have one row per dose form.

        Raises:
            DoseFormMappingError: If any drug fails.
        """
        rows = []
        total = len(drugs)
        for n, (key, original_key, state) in enumerate(self._iterate_drugs(drugs, key_column), start=1):
            for result in self.map_drug(key, state, dictionary):
                rows.append({key_column: original_key, **result})
            if n % 25 == 0:
                logger.info("Processed %d / %d drugs", n, total)
        result_df = pd.DataFrame(rows, columns=[key_column] + OUTPUT_COLUMNS)
        result_df["dose_form_concept_id"] = result_df["dose_form_concept_id"].astype("Int64")
        logger.info("Dose form mapping complete. Cost so far: $%.4f", self.get_total_cost())
        return result_df

    def get_total_cost(self) -> float:
        """Cost in USD of the non-cached calls made by this mapper."""
        decision_model_cost = (
            self._input_tokens * self.settings.input_cost_per_million
            + self._output_tokens * self.settings.output_cost_per_million
        ) / 1_000_000
        return decision_model_cost + self._llm_cost
