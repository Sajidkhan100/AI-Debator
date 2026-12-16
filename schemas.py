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


class Claim(BaseModel):
    claim_id: str
    criterion: str
    type: Literal["fact", "inference", "opinion"]
    statement: str
    evidence_ids: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    reasoning: str = ""
    weak_link: bool = False

    @field_validator("statement")
    @classmethod
    def _statement_nonempty(cls, value: str) -> str:
        if not str(value).strip():
            raise ValueError("statement must not be empty")
        return str(value).strip()


class AdvocateOutput(BaseModel):
    claims: list[Claim] = Field(default_factory=list)
    no_evidence_notes: list[str] = Field(default_factory=list)
    concessions: list[str] = Field(default_factory=list)


def validate_claims(output: AdvocateOutput, ledger: dict, criteria_ids: set[str],
                    side: str = "") -> tuple[list[dict], dict[str, list[str]]]:
    """Code-enforced claim rules. Returns (valid claim dicts, errors by claim_id).

    Rejection rules: fact claim without evidence_ids; cited ID not in the
    ledger; cited card criterion != claim criterion without explicit
    "Weak link: ..." reasoning; inference without depends_on; unknown
    criterion; duplicate/wrong-side claim_id; depends_on unknown claim.
    """
    errors: dict[str, list[str]] = {}
    valid: list[dict] = []
    seen: set[str] = set()
    all_ids = {c.claim_id for c in output.claims}
    for claim in output.claims:
        errs: list[str] = []
        if claim.claim_id in seen:
            errs.append(f"duplicate claim_id {claim.claim_id}")
        seen.add(claim.claim_id)
        if side and not re.fullmatch(rf"{side}\d+", claim.claim_id):
            errs.append(f"claim_id {claim.claim_id} must look like {side}1, {side}2, ...")
        if criteria_ids and claim.criterion not in criteria_ids:
            errs.append(f"criterion {claim.criterion} is not one of {sorted(criteria_ids)}")
        if claim.type == "fact" and not claim.evidence_ids:
            errs.append("fact claim has no evidence_ids; cite a ledger card or move it to no_evidence_notes")
        weak = False
        for eid in claim.evidence_ids:
            card = (ledger or {}).get(eid)
            if card is None:
                errs.append(f"cited evidence {eid} does not exist in the ledger")
            elif card.get("criterion") != claim.criterion:
                if claim.reasoning.strip().casefold().startswith("weak link:"):
                    weak = True
                else:
                    errs.append(
                        f"cited card {eid} is for criterion {card.get('criterion')}, not "
                        f"{claim.criterion}; use a card for this criterion or start reasoning "
                        "with 'Weak link:' and explain the connection")
        if claim.type == "inference" and not claim.depends_on:
            errs.append("inference claim has no depends_on; list the claim_ids it follows from")
        for dep in claim.depends_on:
            if dep not in all_ids:
                errs.append(f"depends_on {dep} is not a claim in this output")
            if dep == claim.claim_id:
                errs.append("a claim cannot depend on itself")
        if errs:
            errors[claim.claim_id] = errs
        else:
            data = claim.model_dump()
            data["weak_link"] = weak
            data["side"] = side
            # Backward-compatible aliases for older UI/rendering code.
            data["text"] = claim.statement
            data["sources"] = list(claim.evidence_ids)
            valid.append(data)
    return valid, errors


def parse_advocate_output(raw) -> AdvocateOutput:
    data = parse_model_json(raw)
    try:
        return AdvocateOutput(**data)
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ValueError("advocate output failed schema validation: " + "; ".join(msgs)) from None


class RebuttalItem(BaseModel):
    target_claim_id: str
    attack_type: Literal["evidence", "reasoning", "relevance", "omission"]
    argument: str
    evidence_ids: list[str] = Field(default_factory=list)


class RebuttalOutput(BaseModel):
    rebuttals: list[RebuttalItem] = Field(default_factory=list)
    concessions: list[str] = Field(default_factory=list)
    no_evidence_notes: list[str] = Field(default_factory=list)


def parse_rebuttal_output(raw) -> RebuttalOutput:
    data = parse_model_json(raw)
    if "concessions" not in data:
        raise ValueError("rebuttal output must include a concessions list")
    try:
        return RebuttalOutput(**data)
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ValueError("rebuttal output failed schema validation: " + "; ".join(msgs)) from None


def validate_rebuttals(output: RebuttalOutput, opponent_claim_ids: set[str],
                       ledger: dict) -> tuple[list[dict], dict[str, list[str]]]:
    """Each rebuttal must target a real opponent claim; cited evidence must exist."""
    valid, errors = [], {}
    for i, item in enumerate(output.rebuttals, 1):
        errs = []
        if opponent_claim_ids and item.target_claim_id not in opponent_claim_ids:
            errs.append(f"target_claim_id {item.target_claim_id} is not an opponent claim")
        if not item.argument.strip():
            errs.append("argument must not be empty")
        for eid in item.evidence_ids:
            if eid not in (ledger or {}):
                errs.append(f"cited evidence {eid} does not exist in the ledger")
        if errs:
            errors[f"rebuttal_{i}"] = errs
        else:
            valid.append(item.model_dump())
    if opponent_claim_ids and not output.rebuttals:
        errors["rebuttals"] = ["at least one rebuttal targeting an opponent claim is required"]
    return valid, errors


class CriterionScore(BaseModel):
    criterion: str
    score_a: float = Field(ge=-5, le=10)
    score_b: float = Field(ge=-5, le=10)
    justification_a: str
    justification_b: str
    claim_ids: list[str] = Field(default_factory=list)


class DebateQuality(BaseModel):
    answered_strongest_point: float = Field(ge=0, le=10)
    conceded_fairly: float = Field(ge=0, le=10)
    fact_inference_separation: float = Field(ge=0, le=10)
    honest_missing_evidence: float = Field(ge=0, le=10)


class JudgeOutput(BaseModel):
    winner: Literal["A", "B", "draw"]
    confidence: Literal["low", "medium", "high"]
    headline: str = ""
    direct_answer: str
    summary: str = ""
    criterion_scores: list[CriterionScore]
    debate_quality: dict[str, DebateQuality]
    key_deciding_claims: list[str] = Field(default_factory=list)
    what_would_change_the_verdict: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def parse_judge_output(raw) -> JudgeOutput:
    data = parse_model_json(raw)
    try:
        return JudgeOutput(**data)
    except ValidationError as exc:
        msgs = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ValueError("judge output failed schema validation: " + "; ".join(msgs)) from None


_CREDIT = {"supported": 1.0, "partly_supported": 0.5, "partially_supported": 0.5,
           "unsupported": 0.0, "insufficient_evidence": 0.0, "contradicted": -1.0}


def adjust_scores(scores: list[dict], claims: list[dict], checks: list[dict]) -> list[dict]:
    """Enforce in code: unsupported claims count 0, contradicted count negative.

    Per side/criterion: if every checked claim is unsupported/contradicted the
    score becomes 0 (or negative, -2 per contradicted claim, floor -5).  With
    some supported claims, each contradicted claim subtracts 2 and a mostly
    unsupported set caps the score at 5.  No claims at all caps at 3
    (insufficient evidence).  The Judge's raw scores are kept for audit.
    """
    verdicts = {c.get("claim_id"): c.get("status", "") for c in checks or []}
    adjusted = []
    for row in scores or []:
        out = dict(row)
        for side, key in (("A", "score_a"), ("B", "score_b")):
            raw = float(row.get(key, 0))
            credits, contradicted = [], 0
            for claim in claims or []:
                if claim.get("side") != side or claim.get("criterion") != row.get("criterion"):
                    continue
                status = verdicts.get(claim.get("claim_id"))
                if status in _CREDIT:
                    credits.append(_CREDIT[status])
                    contradicted += status == "contradicted"
            if not credits:
                value = min(raw, 3.0)
                note = "capped at 3: no checked claims (insufficient evidence)"
            elif max(credits) <= 0:
                value = max(-5.0, -2.0 * contradicted)
                note = "unsupported claims count 0; contradicted claims count negative"
            else:
                value = raw - 2.0 * contradicted
                if sum(credits) / len(credits) < 0.5:
                    value = min(value, 5.0)
                note = "adjusted for contradicted/unsupported claims" if contradicted else ""
            out[key + "_raw"] = raw
            out[key] = round(max(-5.0, min(10.0, value)), 2)
            out[key + "_note"] = note
        adjusted.append(out)
    return adjusted


def weighted_totals(scores: list[dict], criteria: list[dict]) -> dict:
    """Weighted totals computed in code, never by the LLM."""
    weights = {c["id"]: float(c.get("weight", 0)) for c in criteria or []}
    total_weight = sum(weights.values()) or 1.0
    totals = {"A": 0.0, "B": 0.0}
    for row in scores or []:
        weight = weights.get(row.get("criterion"), 0.0) / total_weight
        totals["A"] += weight * float(row.get("score_a", 0))
        totals["B"] += weight * float(row.get("score_b", 0))
    return {side: round(value, 3) for side, value in totals.items()}


def decide_winner(totals: dict, draw_threshold: float = 0.5) -> tuple[str, float]:
    """Draw only below the configurable margin threshold; else pick a side."""
    margin = round(abs(totals.get("A", 0) - totals.get("B", 0)), 3)
    if margin < draw_threshold:
        return "draw", margin
    return ("A" if totals.get("A", 0) > totals.get("B", 0) else "B"), margin
