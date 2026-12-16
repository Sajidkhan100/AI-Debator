"""Pydantic schemas + code validators for structured agent output.

The LLM proposes JSON; these models and validators decide whether it may
enter graph state.  Validation errors are returned as exact strings so the
caller can re-prompt the model listing what to fix.
"""
from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

QuestionType = Literal["comparison", "concept", "profile_lookup", "technical", "policy"]


def parse_model_json(raw) -> dict:
    """Robust JSON-object parsing: strip code fences, find the object."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("model output contained no JSON object") from None
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f"model output was not valid JSON: {exc.msg}") from None
    if not isinstance(value, dict):
        raise ValueError("model output must be a JSON object")
    return value


class Criterion(BaseModel):
    id: str
    name: str
    weight: float = Field(gt=0, le=1)
    search_queries: dict[str, list[str]] = Field(default_factory=lambda: {"A": [], "B": []})


_FALLBACK = {
    "comparison": [("Performance and results", 0.30), ("Cost and effort", 0.20),
                   ("Ease of learning and use", 0.20), ("Long-term outlook", 0.20),
                   ("Risks and limitations", 0.10)],
    "policy": [("Effectiveness", 0.30), ("Cost and feasibility", 0.25),
               ("Fairness and who is affected", 0.20), ("Risks and side effects", 0.15),
               ("Evidence quality", 0.10)],
    "concept": [("Accuracy of the definition", 0.35), ("Key ideas and examples", 0.30),
                ("Common misconceptions", 0.20), ("Practical relevance", 0.15)],
    "technical": [("Correctness", 0.40), ("Evidence and documentation", 0.25),
                  ("Practical trade-offs", 0.20), ("Recency", 0.15)],
    "profile_lookup": [("Verified identity and role", 0.35), ("Work and achievements", 0.30),
                       ("Recency of information", 0.20), ("Source reliability", 0.15)],
}


def fallback_criteria(question_type: str = "comparison") -> list[dict]:
    rows = _FALLBACK.get(question_type, _FALLBACK["comparison"])
    return [{"id": f"c{i + 1}", "name": name, "weight": weight,
             "search_queries": {"A": [], "B": []}} for i, (name, weight) in enumerate(rows)]


def normalize_criteria_detail(value, question_type: str = "comparison",
                              side_a: str = "", side_b: str = "",
                              debate: bool = True) -> list[dict]:
    """Coerce Clerk criteria (dicts or strings) into weighted Criterion dicts.

    Debate criteria are padded/trimmed to 4-6; weights are renormalised to
    sum to exactly 1.  Missing per-side search queries are generated
    deterministically from side + criterion names.
    """
    items: list[dict] = []
    raw_items = value if isinstance(value, list) else []
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            item = {"name": item.strip()}
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("criterion") or item.get("title") or "").strip()
        if not name or name.casefold() in {i["name"].casefold() for i in items}:
            continue
        try:
            weight = float(item.get("weight") or 0)
        except (TypeError, ValueError):
            weight = 0.0
        queries = item.get("search_queries") or {}
        if isinstance(queries, list):
            queries = {"A": queries, "B": queries}
        if not isinstance(queries, dict):
            queries = {}
        items.append({
            "id": str(item.get("id") or f"c{len(items) + 1}"),
            "name": name,
            "weight": weight if weight > 0 else 0.0,
            "search_queries": {
                "A": [str(q) for q in (queries.get("A") or queries.get("a") or []) if str(q).strip()][:2],
                "B": [str(q) for q in (queries.get("B") or queries.get("b") or []) if str(q).strip()][:2],
            },
        })
    # Unique, stable ids c1..cn (model-supplied ids are not trusted for joins).
    for i, item in enumerate(items):
        item["id"] = f"c{i + 1}"
    if debate:
        for fb in fallback_criteria(question_type):
            if len(items) >= 4:
                break
            if fb["name"].casefold() not in {i["name"].casefold() for i in items}:
                fb = dict(fb, id=f"c{len(items) + 1}")
                items.append(fb)
        items = items[:6]
    elif not items:
        items = fallback_criteria(question_type)
    total = sum(i["weight"] for i in items)
    if total <= 0:
        for item in items:
            item["weight"] = 1.0 / len(items)
    else:
        for item in items:
            item["weight"] = item["weight"] / total
    # Round to 4dp while keeping the sum exactly 1.
    for item in items:
        item["weight"] = round(item["weight"], 4)
    items[-1]["weight"] = round(1.0 - sum(i["weight"] for i in items[:-1]), 4)
    for item in items:
        for side_key, side_name in (("A", side_a), ("B", side_b)):
            if side_name and not item["search_queries"][side_key]:
                item["search_queries"][side_key] = [f"{side_name} {item['name']}"]
        Criterion(**item)  # schema check; raises on malformed criteria
    return items


def question_type_of(case: dict, question: str = "") -> str:
    """Map legacy Clerk intent/mode onto the spec question_type values."""
    given = str(case.get("question_type") or "").strip().lower()
    if given in {"comparison", "concept", "profile_lookup", "technical", "policy"}:
        return given
    intent = str(case.get("intent") or "").strip().lower()
    q = (question or case.get("issue") or "").casefold()
    if re.search(r"\b(github|profile|linkedin)\b", q) or intent == "profile_lookup":
        return "profile_lookup"
    if intent in {"definition", "explanation"}:
        return "concept"
    if intent in {"howto", "factual"} or re.search(r"\b(how does|how do|code|error|install|api)\b", q):
        return "technical"
    if re.search(r"\b(should|allow|ban|policy|law|government|university|school)\b", q) \
            and case.get("mode") == "debate":
        return "policy"
    return "comparison" if case.get("mode") == "debate" else "concept"
