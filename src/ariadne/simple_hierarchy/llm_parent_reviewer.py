import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from ariadne.utils import gen_ai_api

_SCHEMA = {
    "type": "object",
    "properties": {
        "approved_concept_ids": {"type": "array", "items": {"type": "integer"}},
        "rationale": {"type": "string"},
    },
    "required": ["approved_concept_ids", "rationale"],
    "additionalProperties": False,
}


def build_prompt(source_term: str, pool: pd.DataFrame) -> str:
    lines = [f"- {row.matched_concept_id}: {row.matched_concept_name}" for row in pool.itertuples()]
    return f"Source term: {source_term}\n\nCandidate concepts (concept ID: name):\n" + "\n".join(lines)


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
            if cached.get("prompt_hash") == prompt_hash:
                return cached["approved_concept_ids"], cached["rationale"], 0.0

        input_file.write_text(f"{self.system_prompt}\n\n{prompt}", encoding="utf-8")
        response = gen_ai_api.get_llm_response(
            prompt,
            system_prompt=self.system_prompt,
            json_schema=_SCHEMA,
            json_schema_name="simple_hierarchy_parents",
        )
        parsed = response.get("parsed_json")
        if parsed is None:
            parsed = json.loads(response.get("content") or "")
        in_pool = set(pool["matched_concept_id"].astype(int))
        approved = list(dict.fromkeys(int(i) for i in parsed["approved_concept_ids"] if int(i) in in_pool))
        rationale = parsed.get("rationale", "")
        cost = float(response.get("usage", {}).get("total_cost_usd", 0.0) or 0.0)
        response_file.write_text(
            json.dumps(
                {"prompt_hash": prompt_hash, "approved_concept_ids": approved, "rationale": rationale, "cost": cost},
                indent=2,
            ),
            encoding="utf-8",
        )
        return approved, rationale, cost
