"""Evaluation runner for AI Debate Court.

Live mode (needs .env keys + internet):
    python eval/run_eval.py
Mock/dry mode (offline, deterministic fake LLM + fake research; NOT a live
quality measurement):
    python eval/run_eval.py --mock

Writes eval/report.json and prints the metrics.  Target: >=90% valid
citations; if below, investigate Steps 1-3 before touching the Judge.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import court  # noqa: E402
import fact_checker  # noqa: E402
from evidence import verify_quote  # noqa: E402


def compute_metrics(states: list[dict]) -> dict:
    fact_claims = [c for s in states for c in s.get("structured_claims", [])
                   if c.get("type") == "fact"]
    ledgers = [s.get("evidence_ledger") or {} for s in states]
    valid = sum(1 for s, ledger in zip(states, ledgers)
                for c in s.get("structured_claims", []) if c.get("type") == "fact"
                and c.get("evidence_ids")
                and all(e in ledger for e in c["evidence_ids"]))
    # Quote verifiability needs source page text keyed by evidence id.
    quote_total = quote_ok = 0
    for state in states:
        sources = {src.get("id"): src for src in state.get("sources", [])}
        for card in (state.get("evidence_ledger") or {}).values():
            source = sources.get(card.get("source_id"))
            if source is None:
                continue
            quote_total += 1
            quote_ok += bool(verify_quote(card["quote"], source.get("text", "")))
    checks = [c for s in states for c in s.get("checks", [])]
    judgments = [s.get("judgment") or {} for s in states if s.get("judgment")]
    justifications = [row for j in judgments for row in j.get("criterion_scores", [])]
    citing = sum(1 for row in justifications if row.get("claim_ids"))
    runtimes = [s.get("_runtime_seconds", 0) for s in states]
    tokens = [sum(r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
                  for r in s.get("run_log", [])) for s in states]

    def pct(num, den):
        return round(100.0 * num / den, 1) if den else None

    return {
        "runs": len(states),
        "fact_claims": len(fact_claims),
        "pct_fact_claims_valid_evidence_ids": pct(valid, len(fact_claims)),
        "pct_citations_quote_verified": pct(quote_ok, quote_total),
        "pct_claims_supported_or_partly": pct(
            sum(c.get("status") in {"supported", "partly_supported"} for c in checks), len(checks)),
        "pct_relevance_relevant": pct(
            sum(c.get("relevance") == "relevant" for c in checks), len(checks)),
        "judge_picked_side": sum(j.get("winner") in {"A", "B"} for j in judgments),
        "judge_draw": sum(j.get("winner") == "draw" for j in judgments),
        "pct_judge_justifications_citing_claim_ids": pct(citing, len(justifications)),
        "avg_runtime_seconds": round(sum(runtimes) / len(runtimes), 2) if runtimes else None,
        "avg_tokens_per_run": round(sum(tokens) / len(tokens), 1) if tokens else None,
        "target_valid_citations_pct": 90,
    }


# --------------------------------------------------------------------------
# Deterministic mock pipeline (offline smoke/eval plumbing only)
# --------------------------------------------------------------------------
def _mock_research(queries, max_sources=8, urls=None, per_query=2, region=None,
                   max_queries=6, query_meta=None):
    sources = []
    for i, query in enumerate(list(queries)[:max_queries]):
        meta = (query_meta or {}).get(query, {})
        sources.append({
            "id": f"S{i + 1}", "title": f"Mock source on {query}",
            "url": f"https://example{i}.gov/report",
            "domain": f"example{i}.gov", "query": query,
            "retrieved_at_utc": "", "publication_date": "2026-01-01",
            "search_snippet": "", "text_source": "page", "quality_tier": "official_data",
            "quality_score": 95, "quality_reason": "mock", "search_provider": "mock",
            "criterion": meta.get("criterion"), "side_relevance": meta.get("side_relevance"),
            "text": (f"Evidence about {query} shows measurable results in recent studies. "
                     f"Independent data on {query} confirms the trend across regions."),
        })
        if len(sources) >= max_sources:
            break
    return {"status": "sources_found", "sources": sources, "errors": [], "search_log": [],
            "search_failures": 0, "extraction_failures": 0}


def _mock_ask(role, task, language="English", json_mode=False, agent="general"):
    data = json.loads(task) if isinstance(task, str) and task.strip().startswith("{") else {}
    if "Clerk of an AI Debate Court" in role:
        question = data.get("question", "")
        concept = question.casefold().startswith(("what is", "how does", "look up"))
        return json.dumps({
            "mode": "direct" if concept else "debate",
            "question_type": "concept" if concept else "comparison",
            "intent": "explanation" if concept else "comparison",
            "issue": question, "side_a": "Option A", "side_b": "Option B",
            "criteria": [{"id": "c1", "name": "Results", "weight": 0.6,
                          "search_queries": {"A": ["option a results"], "B": ["option b results"]}},
                         {"id": "c2", "name": "Cost", "weight": 0.4,
                          "search_queries": {"A": ["option a cost"], "B": ["option b cost"]}}],
            "needs_research": True, "time_sensitive": False, "region": "",
            "research_queries": [question], "clarification": "", "capability_note": ""})
    if "relevance pass" in role:
        return json.dumps({"relevance": "relevant", "reason": "mock: same topic"})
    if "entailment pass" in role:
        return json.dumps({"entailment": "supported", "reason": "mock: quote supports claim"})
    if "rebuttal round" in role:
        side = "A" if "Advocate A" in role else "B"
        opponent = data.get("opponent_claims_with_verdicts") or [{}]
        target = opponent[0].get("claim_id", "B1" if side == "A" else "A1")
        cards = [c for rows in (data.get("evidence_by_criterion") or {}).values() for c in rows]
        return json.dumps({
            "rebuttals": [{"target_claim_id": target, "attack_type": "evidence",
                           "argument": "The cited evidence is narrower than the claim.",
                           "evidence_ids": [cards[0]["id"]] if cards else []}],
            "concessions": ["One point is conceded in the mock run."],
            "no_evidence_notes": []})
    if "You are Advocate" in role:
        side = "A" if "You are Advocate A" in role else "B"
        claims = []
        for i, crit in enumerate(data.get("criteria", []), 1):
            cards = (data.get("evidence_by_criterion") or {}).get(crit["id"], [])
            if cards:
                claims.append({"claim_id": f"{side}{i}", "criterion": crit["id"],
                               "type": "fact", "statement": f"Evidence supports side {side} on {crit['name']}.",
                               "evidence_ids": [cards[0]["id"]], "depends_on": [],
                               "reasoning": "The quote directly addresses this criterion."})
        return json.dumps({"claims": claims, "no_evidence_notes": [], "concessions": []})
    if "You are the Judge" in role:
        scores = []
        for crit in data.get("criteria", []):
            ids = [c["claim_id"] for c in data.get("claims_with_verdicts", [])
                   if c.get("criterion") == crit["id"]]
            scores.append({"criterion": crit["id"], "score_a": 7, "score_b": 6,
                           "justification_a": "Supported claims " + ", ".join(ids),
                           "justification_b": "Supported claims " + ", ".join(ids),
                           "claim_ids": ids})
        quality = {"answered_strongest_point": 7, "conceded_fairly": 7,
                   "fact_inference_separation": 8, "honest_missing_evidence": 7}
        return json.dumps({
            "winner": "A", "confidence": "medium", "headline": "Mock verdict",
            "direct_answer": "Mock direct answer.", "summary": "Mock summary.",
            "criterion_scores": scores,
            "debate_quality": {"A": quality, "B": quality},
            "key_deciding_claims": [c["claim_id"] for c in data.get("claims_with_verdicts", [])[:1]],
            "what_would_change_the_verdict": ["Stronger evidence"],
            "limitations": ["Mock run: not a live quality measurement"]})
    return "Mock explainer answer citing the evidence ledger [E1]."


def install_mock_pipeline():
    court.ask_llm = _mock_ask
    fact_checker.ask_llm = _mock_ask
    court.research = _mock_research


def run_one(question: str) -> dict:
    graph = court.build_court()
    initial = {"question": question, "request_mode": "Auto", "followup_done": False,
               "language": "English", "max_rounds": 2, "round_number": 0, "case": {},
               "sources": [], "research_errors": [], "transcript": [], "claims": [],
               "checks": [], "final": "", "region": "", "user_context": "",
               "max_sources": 8, "allow_followup": True, "allow_corrections": True,
               "evidence_ledger": {}, "structured_claims": [], "rebuttals": [],
               "concessions": {}, "run_log": [], "rebuttal_rounds_done": 0}
    started = time.time()
    state = graph.invoke(initial, config={"recursion_limit": 60})
    state["_runtime_seconds"] = round(time.time() - started, 3)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true",
                        help="offline deterministic mock run (not live quality)")
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    args = parser.parse_args()
    if args.mock:
        install_mock_pipeline()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    states, errors = [], []
    for item in questions:
        try:
            states.append(run_one(item["question"]))
        except Exception as exc:  # noqa: BLE001 - record, never fabricate a result
            errors.append({"id": item.get("id"), "error": f"{type(exc).__name__}: {exc}"})
    report = {"mode": "mock" if args.mock else "live",
              "metrics": compute_metrics(states), "errors": errors}
    out = Path(__file__).with_name("report.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
