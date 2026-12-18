import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from ariadne.utils.gen_ai_api import DecisionModelApiError, get_decision_model_response
from ariadne.utils.settings import ParentFilterSettings

logger = logging.getLogger(__name__)


class ParentFilterError(Exception):
    pass


class DecisionModelParentFilter:
    """Scores every candidate parent with a Noul question (P(equivalent or ancestor of the source term)).

    Raw probabilities are cached per request, so the threshold can be changed without new API calls.

    Args:
        settings: Question templates, threshold and API settings.
        cache_folder: Folder for the request/response files.
    """

    def __init__(self, settings: ParentFilterSettings, cache_folder: str):
        self.settings = settings
        self.cache_folder = Path(cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _fill(template: str, name: str) -> str:
        return template.replace("{name}", name)

    def _instructions(self, name: str, context: str) -> str:
        sections = [
            self._fill(self.settings.question, name),
            self._fill(self.settings.guidance, name),
            f"Candidate ancestor: {name}",
            context,
        ]
        return "\n\n".join(section.strip() for section in sections if section and section.strip())

    def build_request(
        self, source_term: str, candidates: Sequence[tuple], context: Optional[Mapping[int, str]] = None
    ) -> Dict[str, Any]:
        """One Noul question per ``(concept_id, concept_name)`` candidate."""
        context = context or {}
        questions = {
            f"c{concept_id}": {
                "type": "noul",
                "instructions": self._instructions(name, context.get(concept_id, "")),
                "criteria": {
                    "true": self._fill(self.settings.criteria_true, name).strip(),
                    "false": self._fill(self.settings.criteria_false, name).strip(),
                },
            }
            for concept_id, name in candidates
        }
        return {"state": {"source_term": source_term}, "questions": questions}

    @staticmethod
    def parse_response(response: Mapping[str, Any], concept_ids: Sequence[int]) -> Dict[int, float]:
        probabilities: Dict[int, float] = {}
        for concept_id in concept_ids:
            try:
                probability = float(response["answers"][f"c{concept_id}"]["noul"])
            except (KeyError, TypeError, ValueError) as e:
                raise ParentFilterError(f"Unexpected decision model response for {concept_id}: {e}") from e
            if not 0.0 <= probability <= 1.0:
                raise ParentFilterError(f"Noul value out of range for {concept_id}: {probability}")
            probabilities[concept_id] = probability
        return probabilities

    def _cache_file(self, source_id: Any, request: Mapping[str, Any]) -> Path:
        # Keyed on the full request, so changing the templates or context invalidates the cache
        digest = hashlib.md5(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        return self.cache_folder / f"response_{source_id}_{digest}.json"

    def _fetch(self, cache_file: Path, request: Dict[str, Any]) -> Dict[str, Any]:
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))["response"]
        input_file = cache_file.with_name("input_" + cache_file.name.removeprefix("response_"))
        input_file.write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            response = get_decision_model_response(
                request["state"],
                request["questions"],
                timeout_seconds=self.settings.timeout_seconds,
                max_retries=self.settings.max_retries,
                long_context=self.settings.long_context,
            )
        except DecisionModelApiError as e:
            raise ParentFilterError(str(e)) from e
        cache_file.write_text(
            json.dumps({"request": request, "response": response}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return response

    def score(
        self, source_id: Any, source_term: str, pool: pd.DataFrame, context: Optional[Mapping[int, str]] = None
    ) -> Dict[int, float]:
        """``{concept_id: P(valid parent)}`` for every concept in the pool."""
        candidates = [(int(i), str(n)) for i, n in zip(pool["matched_concept_id"], pool["matched_concept_name"])]
        size = self.settings.max_questions_per_request
        probabilities: Dict[int, float] = {}
        for start in range(0, len(candidates), size):
            chunk = candidates[start : start + size]
            request = self.build_request(source_term, chunk, context)
            response = self._fetch(self._cache_file(source_id, request), request)
            probabilities.update(self.parse_response(response, [concept_id for concept_id, _ in chunk]))
        return probabilities

    def keep(self, probabilities: Mapping[int, float]) -> List[int]:
        """Concept IDs whose probability reaches the threshold."""
        return [i for i, p in probabilities.items() if p >= self.settings.threshold]
