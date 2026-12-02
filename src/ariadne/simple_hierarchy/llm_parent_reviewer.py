import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from ariadne.utils import gen_ai_api

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
DEFAULT_BATCH_SIZE = 25

def build_schema(pool: pd.DataFrame) -> Dict[str, Any]:
    """JSON schema constraining each ancestor's term to a candidate name and its row to a valid row number."""
    names = list(dict.fromkeys(str(n) for n in pool["matched_concept_name"]))
    return {
        "type": "object",
        "properties": {
            "valid_ancestors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "term": {"type": "string", "enum": names},
                        "row": {"type": "integer", "enum": list(range(1, len(pool) + 1))},
                        "subsumption_check": {"type": "string"},
                    },
                    "required": ["term", "row", "subsumption_check"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["valid_ancestors"],
        "additionalProperties": False,
    }


def build_prompt(source_term: str, pool: pd.DataFrame) -> str:
    lines = [f"- `{i}`: `{row.matched_concept_name}`" for i, row in enumerate(pool.itertuples(), start=1)]
    return f"Source Term: `{source_term}`\nCandidates Parents:\n" + "\n".join(lines)


def validate_ancestors(parsed: Dict[str, Any], pool: pd.DataFrame) -> Tuple[List[int], str, List[str]]:
    """Checks that each ancestor's row number exists and its term matches the candidate name in that row.

    Returns ``(approved concept IDs, rationale, errors)``; the rationale joins the subsumption checks.
    """
    ids = [int(i) for i in pool["matched_concept_id"]]
    names = [str(n) for n in pool["matched_concept_name"]]
    approved: List[int] = []
    checks: List[str] = []
    errors: List[str] = []
    for item in parsed.get("valid_ancestors", []):
        try:
            row = int(str(item["row"]).strip())
        except (KeyError, ValueError, TypeError):
            errors.append(f"invalid row in {item}")
            continue
        if not 1 <= row <= len(ids):
            errors.append(f"row {row} is not an input candidate")
            continue
        term = str(item.get("term", ""))
        if term.strip().lower() != names[row - 1].strip().lower():
            errors.append(f"row {row}: term '{term}' does not match candidate '{names[row - 1]}'")
            continue
        concept_id = ids[row - 1]
        if concept_id in approved:
            continue
        approved.append(concept_id)
        checks.append(f"{concept_id} {names[row - 1]}: {item.get('subsumption_check', '')}")
    return approved, "\n".join(checks), errors


class LlmParentReviewer:
    """Asks the LLM which pooled concepts are valid parents of a source term; caches prompt and response on disk."""

    def __init__(self, system_prompt: str, cache_folder: str, batch_size: int = DEFAULT_BATCH_SIZE):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.system_prompt = system_prompt
        self.cache_folder = Path(cache_folder)
        self.batch_size = batch_size
        self.cache_folder.mkdir(parents=True, exist_ok=True)

    def review(self, source_id: Any, source_term: str, pool: pd.DataFrame) -> Tuple[List[int], str, float]:
        """Returns ``(approved concept IDs, rationale, cost in USD)``; the cost is 0 for cached responses.

        The pool is presented to the LLM in batches of at most ``batch_size`` candidates.
        """
        approved: List[int] = []
        rationales: List[str] = []
        total_cost = 0.0
        for batch_index, start in enumerate(range(0, len(pool), self.batch_size)):
            batch = pool.iloc[start : start + self.batch_size]
            batch_approved, rationale, cost = self._review_batch(source_id, source_term, batch, batch_index)
            approved.extend(i for i in batch_approved if i not in approved)
            if rationale:
                rationales.append(rationale)
            total_cost += cost
        return approved, "\n".join(rationales), total_cost

    def _review_batch(
        self, source_id: Any, source_term: str, pool: pd.DataFrame, batch_index: int
    ) -> Tuple[List[int], str, float]:
        suffix = f"_b{batch_index}" if batch_index else ""
        prompt = build_prompt(source_term, pool)
        prompt_hash = hashlib.sha256((self.system_prompt + "\n" + prompt).encode("utf-8")).hexdigest()
        input_file = self.cache_folder / f"input_{source_id}{suffix}.txt"
        response_file = self.cache_folder / f"response_{source_id}{suffix}.json"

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
                json_schema=build_schema(pool),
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
                f"Source {source_id}: LLM row/term mismatch after {MAX_ATTEMPTS} attempts: {'; '.join(errors)}"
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
