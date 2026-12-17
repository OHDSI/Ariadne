import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ariadne.utils import gen_ai_api

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def build_schema(max_parents: int) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hypothetical_parents": {"type": "array", "items": {"type": "string"}, "maxItems": max_parents},
        },
        "required": ["hypothetical_parents"],
        "additionalProperties": False,
    }


def build_prompt(source_term: str, examples: Sequence[Tuple[str, Sequence[str]]], max_parents: int) -> str:
    """``examples`` are ``(similar concept name, [direct parent names])`` pairs."""
    lines = []
    for name, parents in examples:
        lines.append(f"- `{name}` -> parents: " + (", ".join(f"`{p}`" for p in parents) or "(none)"))
    return (
        f"Source Term: `{source_term}`\n"
        f"Maximum number of hypothetical parents: {max_parents}\n"
        "Similar concepts and their direct parents:\n" + "\n".join(lines)
    )


def clean_proposals(parsed: Dict[str, Any], max_parents: int) -> List[str]:
    """Trimmed, case-insensitively deduplicated proposals, capped at ``max_parents``."""
    proposals: List[str] = []
    seen = set()
    for item in parsed.get("hypothetical_parents", []):
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            proposals.append(text)
    return proposals[:max_parents]


class HydeParentProposer:
    """Asks the LLM for hypothetical parent concept names of a source term (HyDE); caches responses on disk."""

    def __init__(self, system_prompt: str, cache_folder: str, max_parents: int):
        if max_parents < 1:
            raise ValueError("max_parents must be at least 1")
        self.system_prompt = system_prompt
        self.cache_folder = Path(cache_folder)
        self.max_parents = max_parents
        self.cache_folder.mkdir(parents=True, exist_ok=True)

    def propose(
        self, source_id: Any, source_term: str, examples: Sequence[Tuple[str, Sequence[str]]]
    ) -> Tuple[List[str], float]:
        """Returns ``(hypothetical parent names, cost in USD)``; the cost is 0 for cached responses."""
        prompt = build_prompt(source_term, examples, self.max_parents)
        prompt_hash = hashlib.sha256((self.system_prompt + "\n" + prompt).encode("utf-8")).hexdigest()
        response_file = self.cache_folder / f"hyde_response_{source_id}.json"

        if response_file.exists():
            cached = json.loads(response_file.read_text(encoding="utf-8"))
            if cached.get("prompt_hash") == prompt_hash and "hypothetical_parents" in cached:
                return clean_proposals(cached, self.max_parents), 0.0

        total_cost = 0.0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = gen_ai_api.get_llm_response(
                prompt,
                system_prompt=self.system_prompt,
                json_schema=build_schema(self.max_parents),
                json_schema_name="simple_hierarchy_hyde_parents",
            )
            total_cost += float(response.get("usage", {}).get("total_cost_usd", 0.0) or 0.0)
            try:
                parsed = response.get("parsed_json")
                if parsed is None:
                    parsed = json.loads(response.get("content") or "")
                if not isinstance(parsed.get("hypothetical_parents"), list):
                    raise ValueError("missing hypothetical_parents list")
                break
            except (ValueError, TypeError, AttributeError) as error:
                logger.warning("Source %s: invalid HyDE output (attempt %d/%d): %s", source_id, attempt, MAX_ATTEMPTS, error)
        else:
            raise ValueError(f"Source {source_id}: invalid HyDE LLM output after {MAX_ATTEMPTS} attempts")

        proposals = clean_proposals(parsed, self.max_parents)
        response_file.write_text(
            json.dumps(
                {
                    "prompt_hash": prompt_hash,
                    "source_term": source_term,
                    "hypothetical_parents": proposals,
                    "cost": total_cost,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return proposals, total_cost
