"""LLM selection of stated parents for new SNOMED CT concepts.

Each source term's candidate primitive parents (see
:func:`~ariadne.hierarchy.parent_selector.rank_parent_candidates`) are shown to an LLM with the
``hierarchy.prompts.parent_selection`` system prompt; it picks up to ``max_parents`` of them.

Responses are cached per source term in ``parent_selection.llm_response_folder``. The cache is not
invalidated automatically: delete the folder after changing the prompt or the candidate settings.
Failed calls and unparseable responses are not cached, so they are retried on the next run.

Each term also gets a semantic tag (:mod:`ariadne.hierarchy.semantic_tagger`):

- ``situation`` with at least one extracted context attribute: the stated parent is Situation with
  explicit context (``situation_root_concept_id``) and no parent LLM call is made. When only one of the
  two signals says situation, the term keeps the LLM parents and ``semantic_tag_conflict`` is set.
- ``disorder``: when none of the selected parents is at or below Disease (``disease_concept_id``),
  Disease is added (beyond ``max_parents``) and replaces selected parents that are its ancestors.

Usage::

    with psycopg.connect(conn_str) as conn:
        stated_parents, selections = select_stated_parents_llm(results, conn, schema, config.hierarchy)
    # stated_parents: {source_concept_id (or source_key): [parent_sctid, ...]} for export_to_rf2
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

from ariadne.hierarchy.llm_attribute_extractor import parse_json_response
from ariadne.hierarchy.parent_selector import (
    PrimitiveAncestry,
    fetch_primitive_ancestry,
    rank_parent_candidates,
    retrieve_neighbours,
    usable_neighbours,
)
from ariadne.hierarchy.semantic_tagger import ConceptInfo, fetch_concept_info, tag_terms
from ariadne.utils.concurrency import run_concurrently
from ariadne.utils.gen_ai_api import get_llm_response
from ariadne.utils.settings import HierarchySettings

logger = logging.getLogger(__name__)

NO_CANDIDATES_MESSAGE = "No candidate primitive parents from selected neighbours."
SITUATION_REASONING = "Tagged situation with context attributes: the stated parent is Situation with explicit context."
# error_type values that are not cached, so the term is retried on the next run.
_RETRIED_ERRORS = {"llm_call_error", "llm_parse_error"}
_CONTEXT_ATTRIBUTES = ("finding_context", "temporal_context", "subject_relationship_context")


def _empty_usage() -> dict[str, Any]:
    return {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_cost_usd": 0.0, "model_used": ""}


# ---------------------------------------------------------------------------
# Source entries
# ---------------------------------------------------------------------------


def _source_key(entry: dict) -> int | str | None:
    sid = entry.get("source_concept_id")
    if sid is not None and not (isinstance(sid, float) and pd.isna(sid)):
        return int(sid)
    return entry.get("source_key")


def _has_context_attributes(entry: dict) -> bool:
    attributes = entry.get("attributes")
    return isinstance(attributes, dict) and any(attributes.get(key) for key in _CONTEXT_ATTRIBUTES)


def _load_entries(results: list[dict]) -> list[dict]:
    """One entry per source (first occurrence wins), keyed by OMOP concept_id or ``source_key``."""
    seen: set[int | str] = set()
    entries: list[dict] = []
    for entry in results:
        key = _source_key(entry)
        if key is None or key in seen:
            continue
        seen.add(key)
        entries.append(
            {
                "source_key": key,
                "source_concept_id": key if isinstance(key, int) else None,
                "source_term": str(entry.get("source_term") or ""),
                "source_concept_code": str(entry.get("source_concept_code") or ""),
                "has_context_attributes": _has_context_attributes(entry),
            }
        )
    return entries


# ---------------------------------------------------------------------------
# Prompt and response handling (pure)
# ---------------------------------------------------------------------------


def build_user_prompt(source_term: str, source_concept_code: str, candidates: list[dict[str, Any]]) -> str:
    """User prompt listing the ranked candidates (rows from ``rank_parent_candidates``)."""
    top_consensus = max(c["n_supporting_neighbours"] for c in candidates)
    top_consensus_ids = [str(c["candidate_concept_id"]) for c in candidates if c["n_supporting_neighbours"] == top_consensus]
    lines = []
    for c in candidates:
        examples = ", ".join(c["supporting_neighbours"][:3]) if c["supporting_neighbours"] else "none"
        lines.append(
            f"- {c['candidate_concept_id']} | {c['candidate_concept_code']} | {c['candidate_concept_name']} "
            f"| depth={c['candidate_depth']} | supporting_neighbours={c['n_supporting_neighbours']} "
            f"| example_supporters={examples}"
        )
    candidate_lines = "\n".join(lines)
    return (
        f"Source term: {source_term}\n"
        f"Source concept code: {source_concept_code or 'NA'}\n"
        f"Top-consensus candidate IDs by neighbour count: {', '.join(top_consensus_ids)}\n"
        "Candidate primitive parents:\n"
        f"{candidate_lines}\n\n"
        "Select 1 or 2 candidate IDs in selected_parent_concept_ids. "
        "Reasoning must be concise and evidence-based."
    )


def resolve_selected_parents(
    parsed: dict[str, Any], candidates: list[dict[str, Any]], max_selected: int
) -> tuple[list[int], list[str], list[str]]:
    """Map the parsed LLM answer to candidate concept IDs.

    IDs are read from ``selected_parent_concept_ids`` (or ``parent_concept_id``); values that are
    candidate concept codes are accepted too, as are ``selected_parent_concept_codes`` (or
    ``parent_concept_code``).

    Returns:
        ``(selected_ids, match_methods, raw_values)``: at most *max_selected* candidate IDs in answer
        order, how each was matched, and the raw values (including ones that matched nothing).
    """
    by_id = {int(c["candidate_concept_id"]): c for c in candidates}
    by_code = {
        str(c["candidate_concept_code"]): int(c["candidate_concept_id"])
        for c in candidates
        if str(c.get("candidate_concept_code") or "").strip()
    }

    def as_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            if pd.isna(value):
                return None
            return int(value)
        if isinstance(value, str):
            text = value.strip()
            if not text or text.lower() == "null":
                return None
            if text.lstrip("-").isdigit():
                return int(text)
        return None

    def as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    selected_ids: list[int] = []
    methods: list[str] = []
    raw_values: list[str] = []

    id_candidates = as_list(parsed.get("selected_parent_concept_ids"))
    if not id_candidates and parsed.get("parent_concept_id") is not None:
        id_candidates = [parsed.get("parent_concept_id")]

    code_candidates = as_list(parsed.get("selected_parent_concept_codes"))
    if not code_candidates and parsed.get("parent_concept_code") is not None:
        code_candidates = [parsed.get("parent_concept_code")]

    def add_selected(cid: int, method: str, raw: str) -> None:
        if cid not in selected_ids:
            selected_ids.append(cid)
            methods.append(method)
            raw_values.append(raw)

    for raw_id in id_candidates:
        raw_id_text = str(raw_id).strip() if raw_id is not None else ""
        parsed_id = as_int(raw_id)
        if parsed_id is not None and parsed_id in by_id:
            add_selected(parsed_id, "concept_id", raw_id_text)
            continue
        if raw_id_text and raw_id_text in by_code:
            add_selected(by_code[raw_id_text], "concept_code_from_parent_field", raw_id_text)
            continue
        if raw_id_text:
            raw_values.append(raw_id_text)

    for raw_code in code_candidates:
        raw_code_text = str(raw_code).strip() if raw_code is not None else ""
        if raw_code_text and raw_code_text in by_code:
            add_selected(by_code[raw_code_text], "concept_code", raw_code_text)
            continue
        if raw_code_text:
            raw_values.append(raw_code_text)

    if max_selected > 0 and len(selected_ids) > max_selected:
        selected_ids = selected_ids[:max_selected]
        methods = methods[:max_selected]

    return selected_ids, methods, raw_values


def _selection_row(
    entry: dict,
    num_neighbours: int,
    candidates: list[dict[str, Any]],
    response: dict[str, Any] | None,
    ancestry: PrimitiveAncestry,
    max_parents: int,
    *,
    tag: dict[str, Any] | None = None,
    situation_parent: bool = False,
    disease: ConceptInfo | None = None,
    situation_root: ConceptInfo | None = None,
    root_concept_id: int | None = None,
) -> dict[str, Any]:
    tag = tag or {}
    semantic_tag = tag.get("semantic_tag", "")
    selected_parent_ids: list[int] = []
    match_methods: list[str] = []
    raw_values: list[str] = []
    reasoning = ""
    llm_raw = ""
    parse_error = ""
    error_type = ""
    usage = _empty_usage()

    if situation_parent:
        selected_parent_ids = [situation_root.concept_id]
        reasoning = SITUATION_REASONING
    elif not candidates:
        parse_error = NO_CANDIDATES_MESSAGE
        error_type = "no_candidates"
    elif response.get("call_error"):
        parse_error = f"llm_call_error: {response['call_error']}"
        error_type = "llm_call_error"
    else:
        llm_raw = response.get("content") or ""
        usage = response.get("usage") or usage
        try:
            parsed = parse_json_response(llm_raw)
            selected_parent_ids, match_methods, raw_values = resolve_selected_parents(parsed, candidates, max_parents)
            reasoning = str(parsed.get("reasoning") or "").strip()
        except Exception as exc:
            parse_error = f"llm_parse_error: {exc}"
            error_type = "llm_parse_error"

    if situation_parent:
        resolved_ids = list(selected_parent_ids)
    else:
        candidate_ids = {c["candidate_concept_id"] for c in candidates}
        resolved_ids = [cid for cid in selected_parent_ids if cid in candidate_ids]
        if not resolved_ids and not error_type:
            error_type = "no_valid_ids"
    selection_valid = bool(resolved_ids) and len(resolved_ids) == len(selected_parent_ids)

    disease_added = False
    if (
        semantic_tag == "disorder"
        and disease is not None
        and resolved_ids
        and not any(cid == disease.concept_id or ancestry.is_ancestor(disease.concept_id, cid) for cid in resolved_ids)
    ):
        # Disease replaces selected parents that are its ancestors (e.g. the root, Clinical finding).
        resolved_ids = [
            cid for cid in resolved_ids if cid != root_concept_id and not ancestry.is_ancestor(cid, disease.concept_id)
        ]
        resolved_ids.append(disease.concept_id)
        disease_added = True

    known: dict[int, Any] = dict(ancestry.concepts)
    for concept in (disease, situation_root):
        if concept is not None:
            known[concept.concept_id] = concept
    selected_parents = [known[cid] for cid in resolved_ids if cid in known]
    codes = [p.concept_code for p in selected_parents]
    names = [p.concept_name for p in selected_parents]

    return {
        "source_key": entry["source_key"],
        "source_concept_id": entry["source_concept_id"],
        "source_term": entry["source_term"],
        "source_concept_code": entry["source_concept_code"],
        "num_neighbours_used": num_neighbours,
        "candidate_count": len(candidates),
        "semantic_tag": semantic_tag,
        "semantic_tag_reason": tag.get("semantic_tag_reason", ""),
        "semantic_tag_conflict": bool(semantic_tag) and (semantic_tag == "situation") != bool(entry.get("has_context_attributes")),
        "situation_parent": situation_parent,
        "disease_added": disease_added,
        "selected_parent_concept_id": resolved_ids[0] if resolved_ids else None,
        "selected_parent_concept_ids": ";".join(str(cid) for cid in resolved_ids),
        "selected_parent_raw": ";".join(raw_values),
        "selected_parent_match_method": ";".join(match_methods),
        "selected_parent_concept_code": codes[0] if codes else "",
        "selected_parent_concept_codes": ";".join(codes),
        "selected_parent_concept_name": names[0] if names else "",
        "selected_parent_concept_names": "; ".join(names),
        "selected_parent_count": len(resolved_ids),
        "selection_reasoning": reasoning,
        "selection_valid": selection_valid,
        "llm_model": usage.get("model_used", ""),
        "llm_input_tokens": usage.get("input_tokens", 0),
        "llm_output_tokens": usage.get("output_tokens", 0),
        "llm_reasoning_tokens": usage.get("reasoning_tokens", 0),
        "llm_total_cost_usd": usage.get("total_cost_usd", 0.0),
        "llm_cached": bool(response and response.get("cached")),
        "llm_parse_error": parse_error,
        "error_type": error_type,
        "llm_raw_response": llm_raw,
        "candidate_snapshot_json": json.dumps(candidates, ensure_ascii=False),
    }


# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------


def _cache_path(folder: str | Path, source_key: int | str) -> Path:
    return Path(folder) / (re.sub(r"[^A-Za-z0-9._-]", "_", str(source_key)) + ".json")


def _load_cached_response(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            cached = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Ignoring unreadable cached response %s: %s", path, exc)
        return None
    return cached if isinstance(cached, dict) and "content" in cached else None


def _save_response(path: Path, response: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump({"content": response.get("content"), "usage": response.get("usage")}, fh, indent=2)
    tmp_path.replace(path)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def select_stated_parents_llm(
    results: list[dict],
    conn: psycopg.Connection,
    schema: str,
    hierarchy_settings: HierarchySettings,
) -> tuple[dict[int | str, list[str]], pd.DataFrame]:
    """Let an LLM choose the stated parents of every source in the hierarchy pipeline results.

    Args:
        results: Result dicts from ``process_hierarchy``. Uses ``source_concept_id`` (or
            ``source_key``), ``source_term`` and ``source_concept_code``.
        conn: Open psycopg connection to the vocabulary database.
        schema: OHDSI Vocabularies schema name.
        hierarchy_settings: ``config.hierarchy`` (``parent_selection``, ``prompts.parent_selection`` and
            ``prompts.semantic_tag``).

    Returns:
        ``(stated_parents, selections)``. *stated_parents* maps each source with a valid selection to
        its parent SCTIDs, as expected by ``export_to_rf2(stated_parent=...)``; sources without one are
        left out (the exporter falls back to Clinical finding). *selections* has one row per source
        with the semantic tag, the selected parents (``situation_parent`` / ``disease_added`` mark the
        tag rules), reasoning, token usage, ``error_type`` (``no_candidates``, ``llm_call_error``,
        ``llm_parse_error``, ``no_valid_ids`` or empty), the raw response and the candidate snapshot.
    """
    settings = hierarchy_settings.parent_selection
    system_prompt = hierarchy_settings.prompts.parent_selection
    if not system_prompt:
        raise ValueError("hierarchy.prompts.parent_selection is empty.")

    entries = _load_entries(results)
    neighbours = retrieve_neighbours([e["source_term"] for e in entries], settings)
    usable = usable_neighbours(
        [(e["source_key"], e["source_term"]) for e in entries], neighbours, conn, schema, settings
    )
    ancestry = fetch_primitive_ancestry({n.concept_id for hits in usable.values() for n in hits}, conn, schema, settings)
    candidates = {key: rank_parent_candidates(hits, ancestry) if hits else [] for key, hits in usable.items()}
    tags = tag_terms([(e["source_key"], e["source_term"]) for e in entries], usable, conn, schema, hierarchy_settings)
    fixed = fetch_concept_info([settings.disease_concept_id, settings.situation_root_concept_id], conn, schema)
    disease = fixed.get(settings.disease_concept_id)
    situation_root = fixed.get(settings.situation_root_concept_id)
    situation_keys = {
        e["source_key"]
        for e in entries
        if situation_root is not None
        and tags[e["source_key"]]["semantic_tag"] == "situation"
        and e["has_context_attributes"]
    }

    def ask(entry: dict) -> dict[str, Any]:
        path = _cache_path(settings.llm_response_folder, entry["source_key"])
        cached = _load_cached_response(path)
        if cached is not None:
            return {**cached, "cached": True}
        user_prompt = build_user_prompt(entry["source_term"], entry["source_concept_code"], candidates[entry["source_key"]])
        try:
            llm = get_llm_response(user_prompt, system_prompt=system_prompt)
        except Exception as exc:
            return {"call_error": str(exc), "cached": False}
        return {"content": llm.get("content"), "usage": llm.get("usage"), "cached": False}

    pending = [e for e in entries if candidates[e["source_key"]] and e["source_key"] not in situation_keys]
    responses: dict[int | str, dict[str, Any]] = {}
    for idx, response in run_concurrently(pending, ask, settings.max_workers):
        responses[pending[idx]["source_key"]] = response

    rows = []
    for entry in entries:
        key = entry["source_key"]
        response = responses.get(key)
        row = _selection_row(
            entry,
            len(usable[key]),
            candidates[key],
            response,
            ancestry,
            settings.max_parents,
            tag=tags[key],
            situation_parent=key in situation_keys,
            disease=disease,
            situation_root=situation_root,
            root_concept_id=settings.root_concept_id,
        )
        rows.append(row)
        if response is None or response["cached"]:
            continue
        if row["error_type"] in _RETRIED_ERRORS:
            logger.warning("Parent selection for %s failed (%s); not caching so it retries next run.", key, row["error_type"])
            continue
        _save_response(_cache_path(settings.llm_response_folder, key), response)

    selections = pd.DataFrame(rows)
    if not selections.empty:
        selections["source_concept_id"] = selections["source_concept_id"].astype("Int64")
        selections["selected_parent_concept_id"] = selections["selected_parent_concept_id"].astype("Int64")

    stated_parents = {
        row["source_key"]: row["selected_parent_concept_codes"].split(";")
        for row in rows
        if row["selection_valid"] and row["selected_parent_concept_codes"]
    }
    new_calls = [r for r in rows if r["source_key"] in responses and not r["llm_cached"] and r["error_type"] != "llm_call_error"]
    logger.info(
        "Stated parents: %d / %d sources with a selection (%d situation parents, %d with Disease added); "
        "%d new LLM calls ($%.4f), %d cached.",
        len(stated_parents),
        len(rows),
        sum(r["situation_parent"] for r in rows),
        sum(r["disease_added"] for r in rows),
        len(new_calls),
        sum(r["llm_total_cost_usd"] for r in new_calls),
        sum(r["llm_cached"] for r in rows),
    )
    return stated_parents, selections
