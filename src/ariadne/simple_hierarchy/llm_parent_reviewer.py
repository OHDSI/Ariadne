import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from ariadne.utils import gen_ai_api

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3

_SCHEMA = {
    "type": "object",
    "properties": {
        "valid_ancestors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "id": {"type": "string"},
                    "subsumption_check": {"type": "string"},
                },
                "required": ["term", "id", "subsumption_check"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["valid_ancestors"],
    "additionalProperties": False,
}


def build_prompt(source_term: str, pool: pd.DataFrame) -> str:
    lines = [f"- `{row.matched_concept_id}`: `{row.matched_concept_name}`" for row in pool.itertuples()]
    return f"Source: `{source_term}`\nCandidates:\n" + "\n".join(lines)


def validate_ancestors(parsed: Dict[str, Any], pool: pd.DataFrame) -> Tuple[List[int], str, List[str]]:
    """Checks that each ancestor's ID is an input candidate and its term matches the candidate name for that ID.

    Returns ``(approved concept IDs, rationale, errors)``; the rationale joins the subsumption checks.
    """
    names = {int(i): str(n) for i, n in zip(pool["matched_concept_id"], pool["matched_concept_name"])}
    approved: List[int] = []
    checks: List[str] = []
    errors: List[str] = []
    for item in parsed.get("valid_ancestors", []):
        try:
            concept_id = int(str(item["id"]).strip())
        except (KeyError, ValueError, TypeError):
            errors.append(f"invalid ID in {item}")
            continue
        if concept_id not in names:
            errors.append(f"ID {concept_id} is not an input candidate")
            continue
        term = str(item.get("term", ""))
        if term.strip().lower() != names[concept_id].strip().lower():
            errors.append(f"ID {concept_id}: term '{term}' does not match candidate '{names[concept_id]}'")
            continue
        if concept_id in approved:
            continue
        approved.append(concept_id)
        checks.append(f"{concept_id} {names[concept_id]}: {item.get('subsumption_check', '')}")
    return approved, "\n".join(checks), errors


class LlmParentReviewer:
    """Asks the LLM which pooled concepts are valid parents of a source term; caches prompt and response on disk."""

    def __init__(self, system_prompt: str, cache_folder: str):
        self.system_prompt = system_prompt
        self.cache_folder = Path(cache_folder)
        self.cache_folder.mkdir(parents=True, exist_ok=True)

    def review(self, source_id: Any, source_term: str, pool: pd.DataFrame) -> Tuple[List[int], str, float]:
        """Returns ``(approved concept IDs, rationale, cost in USD)``; the cost is 0 for cached responses."""
        if pool.empty:
            return [], "", 0.0
        prompt = build_prompt(source_term, pool)
        prompt_hash = hashlib.sha256((self.system_prompt + "\n" + prompt).encode("utf-8")).hexdigest()
        input_file = self.cache_folder / f"input_{source_id}.txt"
        response_file = self.cache_folder / f"response_{source_id}.json"

        if response_file.exists():
            cached = json.loads(response_file.read_text(encoding="utf-8"))
            if cached.get("prompt_hash") == prompt_hash and "valid_ancestors" in cached:
                approved, rationale, errors = validate_ancestors(cached, pool)
                if not errors:
                    return approved, rationale, 0.0

        input_file.write_text(f"{self.system_prompt}\n\n{prompt}", encoding="utf-8")
        total_cost = 0.0
        errors: List[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = gen_ai_api.get_llm_response(
                prompt,
                system_prompt=self.system_prompt,
                json_schema=_SCHEMA,
                json_schema_name="simple_hierarchy_parents",
            )
            total_cost += float(response.get("usage", {}).get("total_cost_usd", 0.0) or 0.0)
            parsed = response.get("parsed_json")
            if parsed is None:
                parsed = json.loads(response.get("content") or "")
            approved, rationale, errors = validate_ancestors(parsed, pool)
            if not errors:
                break
            logger.warning(
                "Source %s: invalid LLM output (attempt %d/%d): %s", source_id, attempt, MAX_ATTEMPTS, "; ".join(errors)
            )
        else:
            raise ValueError(
                f"Source {source_id}: LLM ID/term mismatch after {MAX_ATTEMPTS} attempts: {'; '.join(errors)}"
            )
        response_file.write_text(
            json.dumps(
                {
                    "prompt_hash": prompt_hash,
                    "source_term": source_term,
                    "valid_ancestors": parsed.get("valid_ancestors", []),
                    "approved_concept_ids": approved,
                    "cost": total_cost,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return approved, rationale, total_cost
