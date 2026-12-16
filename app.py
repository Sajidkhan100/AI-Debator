import copy
import json
import time

import streamlit as st

from court import build_court
from llm import (LLMError, configured_providers, describe_config, reset_usage,
                 set_provider_override, usage_snapshot)

st.set_page_config(page_title="AI Debate Court", page_icon="⚖️", layout="wide")
st.title("⚖️ AI Debate Court")
st.caption("Research • Debate • Evidence checks • Reasoned conclusions")

EXAMPLES = ["What is Artificial Intelligence?", "AI vs SE", "Should I choose AI or Software Engineering?",
            "Is remote work better than office work?"]
STATUS = {"supported": "✅ Supported", "partly_supported": "🟡 Partly supported",
          "partially_supported": "🟡 Partly supported", "unsupported": "⚪ Unsupported",
          "contradicted": "❌ Contradicted", "insufficient_evidence": "⚪ Unverified (no evidence found)"}
CLAIM_TYPE = {"fact": "📎 fact", "inference": "🧠 inference", "opinion": "⚖️ opinion",
              "verified_fact": "📎 fact", "statistic": "🔢 statistic",
              "general_knowledge": "📚 general knowledge", "assumption": "📌 assumption",
              "value_judgment": "⚖️ value judgment"}
ERROR_HELP = {
    "search_unavailable": "Every search engine failed or was rate-limited. This does NOT mean no evidence exists.",
    "http_403": "The website blocked automated access (HTTP 403).",
    "http_404": "The page no longer exists (HTTP 404).",
    "http_429": "The website rate-limited the request.",
    "too_short": "The page had too little readable text.",
    "not_html": "The link is not a readable web page or PDF.",
    "pdf_unsupported": "PDF reading needs:  pip install pypdf",
    "pdf_failed": "The PDF text could not be extracted (it may be a scan).",
    "blocked_url": "The address is not a public web page.",
    "timeout": "The website took too long to respond.",
    "network": "A network error occurred while downloading.",
}


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Case settings")
    providers = configured_providers()
    options = ["Default (.env routing)"] + [p.title() for p, ok in providers.items() if ok]
    provider_choice = st.selectbox("LLM provider", options)
    if not any(providers.values()):
        st.error("No LLM key found. Add GROQ_API_KEY or the DeepSeek settings to your .env file.")
    language = st.selectbox("Language", ["English", "Roman Urdu"])
    request_mode = st.selectbox(
        "Response mode", ["Auto", "Direct answer", "Web research", "Full debate"],
        help="Auto: simple questions get a direct answer; comparisons and decisions get a full debate.")
    rounds = st.slider("Debate rounds", 1, 4, 2,
                       help="Round 1 = openings. Later rounds = rebuttals. The last round is the closing.")
    max_sources = st.slider("Max research sources", 3, 12, 8)
    region = st.text_input("Country / region (optional)", placeholder="e.g. Pakistan")
    about_user = st.text_area("About you (optional)", max_chars=500, height=90,
                              placeholder="Background, goals, constraints. Used only for personal decisions.")
    allow_followup = st.checkbox("Follow-up research for unverified claims", value=True)
    allow_corrections = st.checkbox("Advocates respond to fact-check corrections", value=True,
                                    help="Runs only if a claim was contradicted or a statistic is unverified.")
    st.caption("A full debate uses more model calls than before: the Fact-Checker makes "
               "2 calls per evidenced claim (relevance + entailment), capped by "
               "MAX_FACT_CHECK_CLAIMS. Simple questions use 1-2 calls.")


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
if "question_text" not in st.session_state:
    st.session_state["question_text"] = ""
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, use_container_width=True):
        st.session_state["question_text"] = example

with st.form("question_form"):
    question = st.text_area("Your question", key="question_text", max_chars=1500, placeholder=(
        "Ask anything: a definition, a comparison, or a decision - e.g. 'AI vs SE' or "
        "'Should universities allow AI tools in assignments?'"))
    submitted = st.form_submit_button("Submit", type="primary")


def slim(state):
    """Download copy: keep audit fields but cap huge page texts."""
    data = copy.deepcopy(state)
    for source in data.get("sources", []):
        if len(source.get("text", "")) > 12000:
            source["text"] = source["text"][:12000]
            source["text_truncated_in_download"] = True
    for check in data.get("checks", []):
        check.pop("searched_sources", None)
    return data


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        set_provider_override(None if provider_choice.startswith("Default") else provider_choice.lower())
        initial = {
            "question": question.strip(), "request_mode": request_mode, "followup_done": False,
            "language": language, "max_rounds": rounds, "round_number": 0, "case": {}, "sources": [],
            "research_errors": [], "transcript": [], "claims": [], "checks": [], "final": "",
            "region": region.strip(), "user_context": about_user.strip(), "max_sources": max_sources,
            "allow_followup": allow_followup, "allow_corrections": allow_corrections,
            "evidence_ledger": {}, "structured_claims": [], "rebuttals": [],
            "concessions": {}, "run_log": [], "rebuttal_rounds_done": 0,
        }
        latest, stage = dict(initial), "Clerk: understanding the question"
        st.session_state.pop("result", None)
        st.session_state.pop("partial_result", None)
        reset_usage()
        started = time.time()

        with st.status(stage, expanded=True) as progress:
            try:
                graph = build_court()
                for event in graph.stream(initial, config={"recursion_limit": 60}, stream_mode="updates"):
                    for node, update in event.items():
                        if isinstance(update, dict):
                            latest.update(update)
                        case = latest.get("case", {})
                        if node == "clerk":
                            if case.get("mode") == "debate":
                                st.write(f"**Debate:** {case.get('side_a')} **vs** {case.get('side_b')}")
                            else:
                                st.write(f"Direct answer ({case.get('intent') or 'question'}).")
                            if case.get("routing_note"):
                                st.caption(case["routing_note"])
                            stage = "Researcher: searching and reading sources" if case.get("needs_research") \
                                else "Writing the answer"
                        elif node == "researcher":
                            summary = latest.get("research_summary", {})
                            st.write(f"Research: {summary.get('n_sources', 0)} sources "
                                     f"({summary.get('n_full_pages', 0)} full pages) - evidence level "
                                     f"**{summary.get('evidence_level', 'none')}**.")
                            st.write(f"Evidence ledger: {summary.get('evidence_cards', 0)} verified quote cards.")
                            if summary.get("insufficient_criteria"):
                                st.write("⚠️ Insufficient evidence for some criteria - see Research quality.")
                            stage = "Advocates: opening claims" if case.get("mode") == "debate" else "Writing the answer"
                        elif node == "debate_round":
                            n = latest.get("round_number", 1)
                            st.write(f"Debate round {n} of {latest.get('max_rounds')} completed.")
                            stage = (f"Advocates: round {n + 1}" if n < latest.get("max_rounds", 1)
                                     else "Selecting claims to fact-check")
                        elif node == "extract_claims":
                            st.write(f"{len(latest.get('claims', []))} claims selected for fact-checking.")
                            stage = "Fact-Checker: verifying claims against sources"
                        elif node == "fact_checker":
                            st.write("Fact-check completed.")
                            stage = "Deciding whether more research is needed"
                        elif node == "followup_research":
                            st.write("Follow-up research for unverified claims completed.")
                        elif node == "rebuttal_round":
                            st.write("Rebuttal round completed (forced engagement + concessions).")
                            stage = "Fact-Checker: verifying rebuttal claims"
                        elif node == "corrections":
                            st.write("Advocates responded to the fact-check findings.")
                            stage = "Judge: writing the conclusion"
                        elif node == "judge":
                            st.write("Judge's conclusion completed.")
                        elif node == "direct_answer":
                            st.write("Answer completed.")
                        progress.update(label=stage)

                if not latest.get("final"):
                    raise ValueError("The workflow completed without an answer.")
                latest["usage"] = usage_snapshot()
                latest["elapsed_seconds"] = round(time.time() - started, 1)
                st.session_state["result"] = latest
                progress.update(label="Completed", state="complete", expanded=False)

            except LLMError as exc:
                progress.update(label="Model request failed", state="error")
                messages = {
                    "auth": "The provider rejected the API key. Check the key in .env and restart Streamlit.",
                    "config": str(exc),
                    "rate_limit": "The provider's rate limit was reached even after automatic retries. Wait a minute, "
                                  "use fewer rounds, or route some agents to the other provider in .env.",
                    "timeout": "The provider did not answer in time, even after retries.",
                    "connection": "Could not reach the provider. Check your internet connection / VPN / endpoint URL.",
                    "too_large": str(exc),
                    "length": str(exc),
                }
                st.error(messages.get(exc.kind, f"{exc} (kind: {exc.kind})"))
            except ValueError as exc:
                progress.update(label="Validation failed", state="error")
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                progress.update(label="Unexpected error", state="error")
                st.error(f"{type(exc).__name__}: {exc}")

            if "result" not in st.session_state:
                latest["usage"] = usage_snapshot()
                st.session_state["partial_result"] = latest
                st.caption(f"Stopped during: {stage}")


# --------------------------------------------------------------------------
# Display helpers
# --------------------------------------------------------------------------
def show_research_status(result):
    summary = result.get("research_summary")
    if not summary:
        return
    level = summary.get("evidence_level", "none")
    icon = {"strong": "🟢", "moderate": "🟡", "weak": "🟠", "none": "🔴"}.get(level, "⚪")
    st.markdown(f"**Research quality:** {icon} {level.title()} - {summary.get('n_sources', 0)} sources, "
                f"{summary.get('n_full_pages', 0)} full pages, {summary.get('n_high_quality', 0)} official/academic/research.")
    for note in summary.get("notes", []):
        st.warning(note, icon="⚠️")
    if summary.get("insufficient_criteria"):
        st.error("Insufficient evidence for criteria: "
                 + ", ".join(summary["insufficient_criteria"])
                 + ". Arguments for these criteria are not invented.", icon="🚫")


def show_sources(result):
    show_research_status(result)
    sources = result.get("sources", [])
    if not sources:
        st.info("No readable web sources were retrieved.")
    for source in sources:
        tier = source.get("quality_tier", "other").replace("_", " ")
        with st.expander(f"{source.get('id', 'S')} - {source.get('title') or source.get('url', 'Untitled')}  "
                         f"[{tier}]"):
            url = source.get("url", "")
            if url.startswith(("https://", "http://")):
                st.markdown(f"[Open source]({url})")
            bits = [f"Source type: {tier} ({source.get('quality_reason', '')})",
                    f"Text: {source.get('text_source', 'page').replace('_', ' ')}"]
            if source.get("publication_date"):
                bits.append(f"Published: {source['publication_date']}")
            if source.get("retrieved_at_utc"):
                bits.append(f"Retrieved: {source['retrieved_at_utc'][:19]}")
            if source.get("query"):
                bits.append(f"Found by: {source['query']}")
            st.caption(" | ".join(bits))
            st.text(source.get("text", "No extracted text available.")[:6000])
    errors = result.get("research_errors", [])
    if errors:
        with st.expander(f"Search and page-retrieval issues ({len(errors)})"):
            for kind in sorted({e.get("kind", "error") for e in errors}):
                items = [e for e in errors if e.get("kind", "error") == kind]
                st.markdown(f"**{kind.replace('_', ' ')}** x{len(items)} - {ERROR_HELP.get(kind, '')}")
                for e in items[:5]:
                    st.caption(e.get("url") or e.get("query") or "")
    log = (result.get("research_summary") or {}).get("search_log")
    if log:
        with st.expander("Search provider log"):
            st.json(log)


def show_claims(claims, unsupported, ledger=None):
    ledger = ledger or {}
    for claim in claims:
        chips = []
        for eid in claim.get("evidence_ids") or claim.get("sources") or []:
            card = ledger.get(eid)
            chips.append(f"[{eid}]({card['url']})" if card and card.get("url") else f"[{eid}]")
        label = CLAIM_TYPE.get(claim.get("type"), claim.get("type", ""))
        st.markdown(f"{label} **{claim.get('claim_id', '')}** "
                    f"{claim.get('statement') or claim.get('text', '')} {' '.join(chips)}")
        for eid in claim.get("evidence_ids") or []:
            card = ledger.get(eid)
            if card:
                with st.expander(f"{eid} quote - {card.get('publisher', '')} "
                                 f"({card.get('credibility', '')})"):
                    st.markdown("> " + str(card.get("quote", "")))
                    if card.get("url"):
                        st.markdown(f"[Open source]({card['url']})")
    if unsupported:
        st.warning("Figures with no support in any retrieved source: " + ", ".join(unsupported), icon="🔎")


def show_debate(result):
    transcript = result.get("transcript", [])
    if not transcript:
        st.info("No debate rounds are available.")
        return
    case = result.get("case", {})
    left_name, right_name = case.get("side_a", "Advocate A"), case.get("side_b", "Advocate B")
    for entry in transcript:
        label = entry.get("round")
        stage = entry.get("stage", "")
        st.subheader(f"Round {label} - {stage.title()}" if isinstance(label, int) else str(label))
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Advocate A - {left_name}**")
            st.markdown(entry.get("advocate_a", ""))
            if entry.get("answers_a"):
                st.caption(f"Answers opponent: {entry['answers_a']}")
            show_claims(entry.get("claims_a", []), entry.get("figures_unsupported_a"), result.get("evidence_ledger"))
        with right:
            st.markdown(f"**Advocate B - {right_name}**")
            st.markdown(entry.get("advocate_b", ""))
            if entry.get("answers_b"):
                st.caption(f"Answers opponent: {entry['answers_b']}")
            show_claims(entry.get("claims_b", []), entry.get("figures_unsupported_b"), result.get("evidence_ledger"))
        st.divider()


def show_checks(result):
    checks = result.get("checks", [])
    if not checks:
        st.info("No factual claims were checked for this request.")
        return
    st.caption("Only selected claims were checked. 'Unverified' means the sources did not settle the claim - "
               "it does not mean the claim is false.")
    for check in checks:
        st.markdown(f"**Claim {check.get('claim_id', '?')} (Advocate {check.get('side', '?')}): {check.get('claim', '')}**")
        badges = [STATUS.get(check.get('status'), 'Unresolved')]
        if check.get("relevance"):
            badges.append(f"relevance: {check['relevance']}")
        if check.get("credibility"):
            badges.append(f"credibility: {check['credibility']}")
        if check.get("stale"):
            badges.append("⚠️ stale evidence")
        if check.get("weak_link"):
            badges.append("weak link")
        st.write(" | ".join(badges)
                 + (f" - confidence {check.get('confidence')}" if check.get("quote_match") else ""))
        if check.get("quote_match") and check.get("quote"):
            st.markdown("> " + str(check["quote"]).replace("\n", "\n> "))
            url = check.get("source_url", "")
            label = f"{check.get('source_id', 'Source')} - {check.get('source_title', '')}"
            st.markdown(f"Source: [{label}]({url})" if url.startswith("http") else f"Source: {label}")
        else:
            st.caption("No validated supporting or contradicting quotation was found.")
        if check.get("unsupported_statistic"):
            st.warning("This statistic is not established by the retrieved sources.", icon="🔎")
        if check.get("explanation"):
            st.write(check["explanation"])
        if check.get("followup_query"):
            st.caption("Follow-up search: " + check["followup_query"])
        if check.get("reused"):
            st.caption("Result reused: no new relevant evidence appeared.")
        if check.get("searched_sources"):
            with st.expander("Passages examined for this claim"):
                for source in check["searched_sources"]:
                    st.markdown(f"[{source['id']}]({source['url']})")
                    st.text(source["excerpts"])
        st.divider()


def show_ledger(result):
    ledger = result.get("evidence_ledger") or {}
    if not ledger:
        st.info("No verified evidence cards. This means insufficient evidence was retrieved; "
                "no citations are invented to fill the gap.")
        return
    for card in ledger.values():
        with st.expander(f"[{card['id']}] {card.get('title') or card.get('url', '')} "
                         f"- {card.get('criterion', '')} / side {card.get('side_relevance', 'both')} "
                         f"/ {card.get('credibility', '')}"):
            st.markdown("> " + str(card.get("quote", "")))
            st.caption(f"{card.get('publisher', '')} | {card.get('source_type', '')} | "
                       f"date {card.get('date') or 'unknown'} | quote verified in page text")
            if card.get("url"):
                st.markdown(f"[Open source]({card['url']})")


def show_run_log(result):
    rows = result.get("run_log") or (result.get("usage") or {}).get("run_log") or []
    if not rows:
        return
    with st.expander("Run log (every LLM call)"):
        st.table([{"agent": r.get("agent"), "provider": r.get("provider"), "model": r.get("model"),
                   "tokens": (r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)),
                   "latency_s": r.get("latency_seconds"), "retries": r.get("retries"),
                   "finish": r.get("finish_reason") or r.get("error_kind")} for r in rows])


def show_criteria_table(result):
    case, judgment = result.get("case", {}), result.get("judgment", {})
    detail = case.get("criteria_detail") or []
    scores = {r.get("criterion"): r for r in judgment.get("criterion_scores", [])}
    if not detail:
        return
    st.markdown("**Criteria, weights and per-criterion scores**")
    st.table([{"criterion": c.get("name"), "weight": c.get("weight"),
               "score_a": scores.get(c.get("id"), {}).get("score_a"),
               "score_b": scores.get(c.get("id"), {}).get("score_b")} for c in detail])
    if judgment.get("weighted_totals"):
        st.caption(f"Weighted totals (computed in code): {judgment['weighted_totals']} "
                   f"| margin {judgment.get('margin')} | confidence {judgment.get('confidence')}")
    if judgment.get("what_would_change_the_verdict"):
        st.markdown("**What would change this verdict:** "
                    + "; ".join(judgment["what_would_change_the_verdict"]))
    if judgment.get("limitations"):
        st.markdown("**Limitations:** " + "; ".join(judgment["limitations"]))


def show_usage(result):
    usage = result.get("usage")
    if not usage:
        return
    with st.expander("API usage and timing"):
        a, b, c, d = st.columns(4)
        a.metric("Model calls", usage.get("llm_calls", 0))
        b.metric("Attempts (incl. retries)", usage.get("attempts", 0))
        c.metric("Tokens", usage.get("total_tokens", 0))
        d.metric("Total time (s)", result.get("elapsed_seconds", "-"))
        st.caption(f"Retries: {usage.get('retries', 0)} | failed attempts: {usage.get('failed_attempts', 0)} | "
                   f"by provider: {usage.get('by_provider')} | by agent: {usage.get('calls_by_agent')}")
        st.caption("Token counts are reported by the provider and may be missing for some endpoints.")


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------
result = st.session_state.get("result")
if result:
    st.header(result.get("question", "Result"))
    case = result.get("case", {})
    if case.get("mode", "direct") == "direct":
        if result.get("sources"):
            st.caption("Direct answer using retrieved sources. The debate and fact-check stages were not needed.")
        elif case.get("needs_research"):
            st.caption("Research was requested but no readable sources were retrieved; answered from general knowledge.")
        else:
            st.caption("Direct answer from general knowledge - no web research needed.")
        if case.get("routing_note"):
            st.caption(case["routing_note"])
        st.markdown(result.get("final", ""))
        if result.get("evidence_ledger"):
            with st.expander("Evidence Ledger"):
                show_ledger(result)
        if result.get("sources") or result.get("research_errors"):
            with st.expander("Research details"):
                show_sources(result)
    else:
        with st.expander("Clerk's case definition", expanded=False):
            st.write(f"**Intent:** {case.get('intent', 'debate')}")
            st.write(f"**Side A:** {case.get('side_a', '')}")
            st.write(f"**Side B:** {case.get('side_b', '')}")
            st.write(f"**Question type:** {case.get('question_type', '-')}")
            for crit in case.get("criteria_detail", []):
                st.write(f"- {crit.get('id')} {crit.get('name')} (weight {crit.get('weight')})")
            if case.get("region"):
                st.write(f"**Region:** {case['region']}")
            for query in case.get("research_queries", []):
                st.write(f"• {query}")

        judgment = result.get("judgment", {})
        mode = result.get("conclusion_mode", "provisional")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Verdict", {"A": "Side A", "B": "Side B", "draw": "Draw",
                              "balanced": "Depends", "neither": "Neither"}
                  .get(result.get("verdict", ""), "-"))
        m2.metric("Confidence", str(judgment.get("confidence", "-")).title())
        m3.metric("Conclusion", "Evidence-backed" if mode == "evidence_backed" else "Provisional")
        m4.metric("Claims supported", f"{sum(c['status'] in {'supported', 'partly_supported'} for c in result.get('checks', []))}"
                                      f"/{len(result.get('checks', []))}")

        conclusion_tab, debate_tab, checks_tab, ledger_tab, sources_tab = st.tabs(
            ["⚖️ Conclusion", "🗣️ Debate", "🔎 Fact checks", "🧾 Evidence Ledger", "📚 Sources"])
        with conclusion_tab:
            show_research_status(result)
            show_criteria_table(result)
            st.markdown(result.get("final", ""))
        with debate_tab:
            show_debate(result)
        with checks_tab:
            show_checks(result)
        with ledger_tab:
            show_ledger(result)
        with sources_tab:
            show_sources(result)

    show_run_log(result)
    show_usage(result)
    st.download_button("Download case JSON", data=json.dumps(slim(result), ensure_ascii=False, indent=2),
                       file_name="debate_case.json", mime="application/json", key="download_completed_case")

partial = st.session_state.get("partial_result")
if partial and not result:
    with st.expander("Completed work before the error", expanded=True):
        if partial.get("sources"):
            show_sources(partial)
        if partial.get("transcript"):
            show_debate(partial)
        if partial.get("checks"):
            show_checks(partial)
        if partial.get("evidence_ledger"):
            show_ledger(partial)
        show_run_log(partial)
        show_usage(partial)
        st.download_button("Download partial case JSON", data=json.dumps(slim(partial), ensure_ascii=False, indent=2),
                           file_name="partial_debate_case.json", mime="application/json", key="download_partial_case")
