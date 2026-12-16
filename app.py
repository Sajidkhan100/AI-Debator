"""AI Debate Court — Streamlit frontend.

Ana's court design (orbs, seam, scales, stepper, tabs) wired to the real
LangGraph pipeline in court.py. Presentation only: provider routing in llm.py
and all evidence/validation logic are unchanged. No sample data anywhere —
every tab renders the actual pipeline state, with empty/insufficient/partial
states when data is missing.
"""
import copy
import html
import json
import time

import streamlit as st

from court import build_court
from llm import (LLMError, configured_providers, reset_usage,
                 set_provider_override, usage_snapshot)

st.set_page_config(page_title="AI Debate Court", page_icon="⚖️", layout="wide",
                   initial_sidebar_state="collapsed")

# NOTE: no blank lines inside the <style> block, Markdown would break the HTML.
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,500;0,700;1,500&family=Instrument+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--a:#33C9BC;--a2:rgba(51,201,188,.14);--b:#E36FB4;--b2:rgba(227,111,180,.14);--gold:#D9AE55;--line:rgba(237,230,214,.14);--mute:#9A9686;--ok:#86C954;--warn:#EBBB3F;--bad:#F06363}
.stApp{font-family:'Instrument Sans',sans-serif}
h1,h2,h3,.serif{font-family:'Fraunces',serif!important;letter-spacing:-.01em}
header[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],footer,#MainMenu{display:none!important}
.block-container{max-width:1100px!important;padding-top:1.2rem!important;position:relative;z-index:1}
.bg{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.orb{position:absolute;top:20%;width:480px;height:480px;border-radius:50%;filter:blur(110px);opacity:.22}
.orb.a{left:-220px;background:var(--a);animation:da 16s ease-in-out infinite alternate}
.orb.b{right:-220px;background:var(--b);animation:db 16s ease-in-out infinite alternate}
@keyframes da{to{transform:translateX(140px)}}
@keyframes db{to{transform:translateX(-140px)}}
.seam{position:absolute;left:50%;top:0;bottom:0;border-left:1px dashed var(--gold);opacity:.22}
.dot{position:absolute;width:8px;height:8px;border-radius:50%}
.dot.a{left:0;background:var(--a);animation:toA 7s ease-in infinite}
.dot.b{right:0;background:var(--b);animation:toB 7s ease-in infinite}
@keyframes toA{0%{transform:translateX(0);opacity:0}15%{opacity:.8}100%{transform:translateX(50vw);opacity:0}}
@keyframes toB{0%{transform:translateX(0);opacity:0}15%{opacity:.8}100%{transform:translateX(-50vw);opacity:0}}
.brand{display:flex;align-items:center;gap:12px}
.brand .mk{width:40px;height:40px;border:1px solid var(--gold);border-radius:12px;display:grid;place-items:center;font-size:20px}
.brand b{font-family:'Fraunces',serif;font-size:21px}
.brand small{display:block;font:500 10px 'IBM Plex Mono',monospace;letter-spacing:.24em;color:var(--mute)}
.hero{text-align:center;padding:18px 0 6px}
.hero h1{font-size:clamp(32px,5vw,52px);line-height:1.05;margin:0}
.hero em{color:var(--gold);font-weight:500}
.hero p{color:var(--mute);margin:10px 0 0}
.lbl{font:500 11px 'IBM Plex Mono',monospace;letter-spacing:.16em;text-transform:uppercase;color:var(--gold)}
.mute{color:var(--mute)}
.pill{display:inline-block;font:500 11.5px 'IBM Plex Mono',monospace;padding:3px 10px;border-radius:999px;border:1px solid var(--line);margin:0 4px 4px 0}
.pill.ok{color:var(--ok);border-color:var(--ok)}.pill.warn{color:var(--warn);border-color:var(--warn)}.pill.bad{color:var(--bad);border-color:var(--bad)}.pill.grey{color:var(--mute)}
.cid{font:700 12px 'IBM Plex Mono',monospace;padding:2px 8px;border-radius:7px;margin-right:4px}
.cid.A{color:var(--a);background:var(--a2)}.cid.B{color:var(--b);background:var(--b2)}.cid.X{color:var(--gold);background:rgba(217,174,85,.14)}
.cite{font:500 11.5px 'IBM Plex Mono',monospace;color:var(--gold);border:1px solid rgba(217,174,85,.45);border-radius:7px;padding:2px 8px;margin:0 4px 4px 0;display:inline-block;text-decoration:none!important}
a.cite:hover{background:var(--gold);color:#1A1405}
.sidehead{display:flex;align-items:center;gap:10px;padding:2px 0 8px}
.sidehead i{width:28px;height:28px;border-radius:50%;display:grid;place-items:center;font:700 14px 'Fraunces',serif;font-style:normal;color:#0D0F13}
.sidehead.A i{background:var(--a)}.sidehead.B i{background:var(--b)}
.sidehead b{font-family:'Fraunces',serif;font-size:18px}
.sidehead.A b{color:var(--a)}.sidehead.B b{color:var(--b)}
.rail{display:flex;margin:6px 0 4px}
.node{flex:1;text-align:center;position:relative;font-size:12px;color:var(--mute)}
.node::before{content:"";position:absolute;top:17px;left:-50%;width:100%;height:2px;background:var(--line)}
.node:first-child::before{display:none}
.node.done::before,.node.run::before{background:var(--gold)}
.node i{position:relative;z-index:1;display:grid;place-items:center;width:36px;height:36px;margin:0 auto 6px;border-radius:50%;background:#13161C;border:2px solid var(--line);font:700 14px 'Fraunces',serif;font-style:normal}
.node.done i{background:var(--gold);border-color:var(--gold);color:#1A1405}
.node.run i{border-color:var(--gold);color:var(--gold);animation:pulse 1.5s infinite}
.node.fail i{background:var(--bad);border-color:var(--bad);color:#fff}
.node.run,.node.done{color:#EDE6D6}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(217,174,85,.6)}80%,100%{box-shadow:0 0 0 10px transparent}}
.bar{display:flex;align-items:center;gap:10px;font:500 12px 'IBM Plex Mono',monospace;margin:4px 0}
.bar span{flex:1;height:9px;border-radius:9px;background:rgba(127,127,127,.2);overflow:hidden}
.bar span i{display:block;height:100%;border-radius:9px;animation:grow 1s both}
.bar.A i{background:var(--a)}.bar.B i{background:var(--b)}.bar em{font-style:normal;min-width:30px;text-align:right}
@keyframes grow{from{width:0!important}}
.beam{transform-origin:120px 30px;animation:tilt 2s cubic-bezier(.3,1.6,.5,1) .3s both}
.pn{animation:untilt 2s cubic-bezier(.3,1.6,.5,1) .3s both}.pn.l{transform-origin:20px 30px}.pn.r{transform-origin:220px 30px}
@keyframes tilt{from{transform:rotate(0)}to{transform:rotate(var(--t))}}
@keyframes untilt{from{transform:rotate(0)}to{transform:rotate(calc(var(--t) * -1))}}
[data-baseweb="tab-list"]{gap:6px;padding:6px;border:1px solid var(--line);border-radius:16px;background:rgba(22,26,33,.7)}
[data-baseweb="tab"]{height:auto!important;padding:10px 18px!important;border-radius:11px;background:transparent!important}
[data-baseweb="tab"][aria-selected="true"]{background:rgba(217,174,85,.15)!important;color:var(--gold)!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none!important}
[data-testid="stRadio"] [role="radiogroup"]{gap:6px;flex-wrap:wrap}
[data-testid="stRadio"] label{border:1px solid var(--line);border-radius:999px;padding:4px 14px;margin:0;cursor:pointer}
[data-testid="stRadio"] label>div:first-child{display:none}
[data-testid="stRadio"] label:has(input:checked){background:var(--gold);border-color:var(--gold)}
[data-testid="stRadio"] label:has(input:checked) p{color:#1A1405;font-weight:600}
[data-testid="stMetric"]{border:1px solid var(--line);border-radius:14px;padding:14px 16px;background:rgba(22,26,33,.7)}
[data-testid="stMetricValue"]{font-family:'Fraunces',serif}
[data-testid="stExpander"]{border:1px solid var(--line)!important;border-radius:14px!important;background:rgba(22,26,33,.55)}
button[kind="primary"],button[kind="primaryFormSubmit"]{background:var(--gold)!important;color:#1A1405!important;border:0!important;font-weight:600}
button[kind="primary"]:hover,button[kind="primaryFormSubmit"]:hover{box-shadow:0 10px 26px rgba(217,174,85,.3);transform:translateY(-1px)}
[data-testid="stTextArea"] textarea{border-radius:14px}
blockquote{border-left:3px solid var(--gold)!important;font-family:'Fraunces',serif;font-style:italic}
.feed{list-style:none;margin:0;padding:0;font-size:13.5px}
.feed li{display:flex;gap:12px;padding:8px 0;border-top:1px solid var(--line)}
.feed li:first-child{border-top:0}
.feed b{min-width:110px;color:var(--gold)}
.feed li.bad b{color:var(--bad)}
@media(max-width:860px){.feed b{min-width:84px}.node{font-size:10.5px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>"""

EXAMPLES = ["What is Artificial Intelligence?", "AI vs SE",
            "Should I choose AI or Software Engineering?",
            "Is remote work better than office work?"]
AGENTS = {"Clerk": "Defines the case: sides, question type and 4 to 6 weighted criteria.",
          "Researcher": "Searches the web and keeps only quotes that code verifies in the page text.",
          "Advocate A": "Argues the strongest case for Side A. Fact claims must cite evidence.",
          "Advocate B": "Attacks A's weakest points first, then builds its own case.",
          "Fact checker": "Checks every claim against its cited quotes: relevance, then entailment.",
          "Judge": "Scores each criterion. Python computes the totals, not the model."}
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
# status -> (label, pill class); backend variants mapped onto Ana's pills
STATUS = {"supported": ("✅ Supported", "ok"),
          "partly_supported": ("🟡 Partly supported", "warn"),
          "partially_supported": ("🟡 Partly supported", "warn"),
          "unsupported": ("⚪ Unverified", "grey"),
          "insufficient_evidence": ("⚪ Unverified", "grey"),
          "contradicted": ("❌ Contradicted", "bad")}
CHECK_FILTERS = {"All": None, "Supported": {"supported"},
                 "Partly": {"partly_supported", "partially_supported"},
                 "Unverified": {"unsupported", "insufficient_evidence"},
                 "Contradicted": {"contradicted"}}
DEBATE_STAGES = ["Clerk", "Researcher", "Advocate A", "Advocate B",
                 "Fact checker", "Rebuttal", "Judge"]
DIRECT_STAGES = ["Clerk", "Researcher", "Writer"]

_DEFAULTS = {
    "q": "", "provider_label": "Default", "language": "English",
    "mode_label": "Auto", "rounds": 2, "max_sources": 8, "region": "",
    "about_user": "", "allow_followup": True, "allow_corrections": True,
    "result": None, "partial_result": None, "run_status": "idle",
    "run_error": "", "stage_names": [], "stage_states": [], "feed": [],
}
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


# --------------------------------------------------------------------------
# Small helpers (all model/user/source text is escaped before HTML)
# --------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value if value is not None else ""), quote=True)


def safe_url(url):
    url = str(url or "").strip()
    return url if url.startswith(("https://", "http://")) else ""


def pill(text, cls=""):
    return f'<span class="pill {cls}">{esc(text)}</span>' if text else ""


def cite_chips(evidence_ids, ledger):
    if not evidence_ids:
        return pill("no evidence cited", "grey")
    out = []
    for eid in evidence_ids:
        url = safe_url(((ledger or {}).get(eid) or {}).get("url"))
        out.append(f'<a class="cite" href="{esc(url)}" target="_blank" rel="noopener">{esc(eid)}</a>'
                   if url else f'<span class="cite">{esc(eid)}</span>')
    return "".join(out)


def slim(state):
    """Download copy: keep audit fields but cap huge page texts."""
    data = copy.deepcopy(state)
    for source in data.get("sources", []) or []:
        if len(source.get("text", "") or "") > 12000:
            source["text"] = source["text"][:12000]
            source["text_truncated_in_download"] = True
    for check in data.get("checks", []) or []:
        check.pop("searched_sources", None)
    return data


def download_button(result, key, partial=False):
    st.download_button("⬇ Download partial case JSON" if partial else "⬇ Download case JSON",
                       data=json.dumps(slim(result), ensure_ascii=False, indent=2),
                       file_name="partial_debate_case.json" if partial else "debate_case.json",
                       mime="application/json", key=key)


def current_result():
    return st.session_state.get("result") or st.session_state.get("partial_result")


def is_direct(result):
    return bool(result) and (result.get("case") or {}).get("mode", "direct") == "direct"


def bg():
    dots = "".join(f'<i class="dot {s}" style="top:{y}%;animation-delay:-{d}s"></i>'
                   for s, y, d in [("a", 18, 0), ("a", 42, 2), ("a", 70, 4),
                                   ("b", 28, 1), ("b", 55, 3), ("b", 82, 5)])
    return f'<div class="bg"><div class="orb a"></div><div class="orb b"></div><div class="seam"></div>{dots}</div>'


def scales(winner, margin=None):
    try:
        mag = min(8.0, 3.0 + abs(float(margin)) * 5) if margin is not None else 8.0
    except (TypeError, ValueError):
        mag = 8.0
    t = -mag if winner == "A" else mag if winner == "B" else 0
    return (f'<svg viewBox="0 0 240 140" width="100%" fill="none" stroke="#EDE6D6" stroke-width="3" stroke-linecap="round" '
            f'style="--t:{t:.1f}deg;overflow:visible"><path d="M120 30V122M80 126H160"/><g class="beam"><path d="M20 30H220"/>'
            '<circle cx="120" cy="30" r="6" fill="#D9AE55" stroke="none"/>'
            '<g class="pn l"><path d="M20 30L2 78M20 30L38 78" stroke-width="1.5" stroke="#33C9BC"/><path d="M0 78H40Q20 104 0 78Z" fill="#33C9BC" stroke="none"/></g>'
            '<g class="pn r"><path d="M220 30L202 78M220 30L238 78" stroke-width="1.5" stroke="#E36FB4"/><path d="M200 78H240Q220 104 200 78Z" fill="#E36FB4" stroke="none"/></g></g></svg>')


def stepper(states, names):
    mark = {"done": "✓", "fail": "✕"}
    nodes = "".join(f'<div class="node {esc(s)}"><i>{mark.get(s, n + 1)}</i>{esc(name)}</div>'
                    for n, (s, name) in enumerate(zip(states, names)))
    return f'<div class="rail">{nodes}</div>'


def bars(a, b):
    def width(v):
        try:
            return max(0.0, min(100.0, float(v) * 10))
        except (TypeError, ValueError):
            return 0.0
    return (f'<div class="bar A"><em>{esc(a if a is not None else "–")}</em>'
            f'<span><i style="width:{width(a):.0f}%"></i></span></div>'
            f'<div class="bar B"><em>{esc(b if b is not None else "–")}</em>'
            f'<span><i style="width:{width(b):.0f}%"></i></span></div>')


# --------------------------------------------------------------------------
# Pipeline run: same initial state, streaming and error handling as before.
# Streamed node updates drive Ana's stepper rail + event feed.
# --------------------------------------------------------------------------
def _set_stage(name, status):
    names = st.session_state["stage_names"]
    if name in names:
        st.session_state["stage_states"][names.index(name)] = status


def _feed(title, message, kind="ok"):
    st.session_state["feed"] = [[title, message, kind]] + st.session_state["feed"]


def _rail_html():
    names, states = st.session_state["stage_names"], st.session_state["stage_states"]
    if not names:
        return ""
    feed = "".join(f'<li class="{esc(kind)}"><b>{esc(title)}</b><span>{esc(msg)}</span></li>'
                   for title, msg, kind in st.session_state.get("feed", []))
    return (stepper(states, names)
            + (f'<ul class="feed">{feed}</ul>' if feed else ""))


def run_pipeline(slot):
    mode_map = {"Auto": "Auto", "Direct": "Direct answer",
                "Research": "Web research", "Debate": "Full debate"}
    provider_label = st.session_state["provider_label"]
    set_provider_override(None if provider_label == "Default" else provider_label.lower())
    initial = {
        "question": st.session_state["q"].strip(),
        "request_mode": mode_map[st.session_state["mode_label"]], "followup_done": False,
        "language": st.session_state["language"], "max_rounds": int(st.session_state["rounds"]),
        "round_number": 0, "case": {}, "sources": [], "research_errors": [], "transcript": [],
        "claims": [], "checks": [], "final": "", "region": st.session_state["region"].strip(),
        "user_context": st.session_state["about_user"].strip(),
        "max_sources": int(st.session_state["max_sources"]),
        "allow_followup": bool(st.session_state["allow_followup"]),
        "allow_corrections": bool(st.session_state["allow_corrections"]),
        "evidence_ledger": {}, "structured_claims": [], "rebuttals": [],
        "concessions": {}, "run_log": [], "rebuttal_rounds_done": 0,
    }
    direct_first = st.session_state["mode_label"] in ("Direct", "Research")
    names = DIRECT_STAGES if direct_first else DEBATE_STAGES
    st.session_state.update({
        "result": None, "partial_result": None, "run_status": "running",
        "run_error": "", "feed": [], "stage_names": list(names),
        "stage_states": ["run"] + ["wait"] * (len(names) - 1)})
    latest, stage_label = dict(initial), "Clerk: understanding the question"
    reset_usage()
    started = time.time()

    def refresh():
        slot.markdown(_rail_html(), unsafe_allow_html=True)

    refresh()
    try:
        graph = build_court()
        for event in graph.stream(initial, config={"recursion_limit": 60},
                                  stream_mode="updates"):
            for node, update in event.items():
                if isinstance(update, dict):
                    latest.update(update)
                case = latest.get("case", {}) or {}
                if node == "clerk":
                    # Clerk decides debate vs direct; reshape the rail to match.
                    want = DEBATE_STAGES if case.get("mode") == "debate" else DIRECT_STAGES
                    if st.session_state["stage_names"] != want:
                        st.session_state["stage_names"] = list(want)
                        st.session_state["stage_states"] = ["wait"] * len(want)
                    _set_stage("Clerk", "done")
                    if case.get("mode") == "debate":
                        _feed("Clerk", f"Debate: {case.get('side_a')} vs {case.get('side_b')}")
                        _set_stage("Researcher", "run")
                        stage_label = "Researcher: searching and reading sources"
                    else:
                        _feed("Clerk", f"Direct answer ({case.get('intent') or 'question'}).")
                        if case.get("needs_research"):
                            _set_stage("Researcher", "run")
                            stage_label = "Researcher: searching and reading sources"
                        else:
                            _set_stage("Researcher", "done")
                            _set_stage("Writer", "run")
                            stage_label = "Writing the answer"
                    if case.get("routing_note"):
                        _feed("Clerk", case["routing_note"])
                elif node == "researcher":
                    summary = latest.get("research_summary", {}) or {}
                    _set_stage("Researcher", "done")
                    _feed("Researcher",
                          f"{summary.get('n_sources', 0)} sources ({summary.get('n_full_pages', 0)} "
                          f"full pages) — evidence level {summary.get('evidence_level', 'none')}; "
                          f"{summary.get('evidence_cards', 0)} verified quote cards.")
                    if summary.get("insufficient_criteria"):
                        _feed("Researcher", "Insufficient evidence for some criteria — see Research quality.")
                    if case.get("mode") == "debate":
                        _set_stage("Advocate A", "run")
                        _set_stage("Advocate B", "run")
                        stage_label = "Advocates: opening claims"
                    else:
                        _set_stage("Writer", "run")
                        stage_label = "Writing the answer"
                elif node == "debate_round":
                    _set_stage("Advocate A", "done")
                    _set_stage("Advocate B", "done")
                    _feed("Advocates", f"Debate round {latest.get('round_number', 1)} of "
                                       f"{latest.get('max_rounds')} completed.")
                    _set_stage("Fact checker", "run")
                    stage_label = "Fact-Checker: verifying claims against sources"
                elif node == "extract_claims":
                    _feed("Fact checker", f"{len(latest.get('claims', []) or [])} claims "
                                          "selected for fact-checking.")
                    _set_stage("Fact checker", "run")
                    stage_label = "Fact-Checker: verifying claims against sources"
                elif node == "fact_checker":
                    _set_stage("Fact checker", "done")
                    _feed("Fact checker", "Fact-check completed.")
                    if int(latest.get("max_rounds", 2)) >= 2 and \
                            int(latest.get("rebuttal_rounds_done", 0)) < int(latest.get("max_rounds", 2)) - 1:
                        _set_stage("Rebuttal", "run")
                        stage_label = "Rebuttal round"
                    else:
                        _set_stage("Judge", "run")
                        stage_label = "Judge: writing the conclusion"
                elif node == "followup_research":
                    _feed("Researcher", "Follow-up research for unverified claims completed.")
                    _set_stage("Judge", "run")
                    stage_label = "Judge: writing the conclusion"
                elif node == "rebuttal_round":
                    _set_stage("Rebuttal", "done")
                    _feed("Rebuttal", "Rebuttal round completed (forced engagement + concessions).")
                    _set_stage("Fact checker", "run")
                    stage_label = "Fact-Checker: verifying rebuttal claims"
                elif node == "corrections":
                    _feed("Advocates", "Advocates responded to the fact-check findings.")
                    _set_stage("Judge", "run")
                    stage_label = "Judge: writing the conclusion"
                elif node == "judge":
                    _set_stage("Judge", "done")
                    _feed("Judge", "Judge's conclusion completed.")
                elif node == "direct_answer":
                    _set_stage("Writer", "done")
                    _feed("Writer", "Answer completed.")
                refresh()
        if not latest.get("final"):
            raise ValueError("The workflow completed without an answer.")
        latest["usage"] = usage_snapshot()
        latest["elapsed_seconds"] = round(time.time() - started, 1)
        st.session_state["result"] = latest
        st.session_state["run_status"] = "done"
    except LLMError as exc:
        messages = {
            "auth": "The provider rejected the API key. Check the key in .env and restart Streamlit.",
            "config": str(exc),
            "rate_limit": "The provider's rate limit was reached even after automatic retries. Wait a minute, "
                          "use fewer rounds, or route some agents to the other provider in .env.",
            "timeout": "The provider did not answer in time, even after retries.",
            "connection": "Could not reach the provider. Check your internet connection / VPN / endpoint URL.",
            "too_large": str(exc), "length": str(exc),
        }
        _fail_run(latest, stage_label, messages.get(exc.kind, f"{exc} (kind: {exc.kind})"))
    except ValueError as exc:
        _fail_run(latest, stage_label, str(exc))
    except Exception as exc:  # noqa: BLE001
        _fail_run(latest, stage_label, f"{type(exc).__name__}: {exc}")
    refresh()


def _fail_run(latest, stage_label, message):
    st.session_state["stage_states"] = [
        "fail" if s == "run" else s for s in st.session_state["stage_states"]]
    _feed("Error", f"Stopped during: {stage_label}. {message}", kind="bad")
    latest["usage"] = usage_snapshot()
    st.session_state["partial_result"] = latest
    st.session_state["run_status"] = "error"
    st.session_state["run_error"] = message


# --------------------------------------------------------------------------
# Shared result pieces
# --------------------------------------------------------------------------
def research_banner(result):
    summary = result.get("research_summary")
    if not summary:
        return
    level = str(summary.get("evidence_level", "none"))
    cls = {"strong": "ok", "moderate": "warn", "weak": "warn", "none": "bad"}.get(level, "grey")
    st.markdown(
        pill(f"Research quality: {level.title()}", cls)
        + f'<span class="mute" style="font-size:13.5px"> {esc(summary.get("n_sources", 0))} sources · '
        f'{esc(summary.get("n_full_pages", 0))} full pages · {esc(summary.get("n_high_quality", 0))} '
        f'official/academic/research</span>', unsafe_allow_html=True)
    for note in summary.get("notes", []) or []:
        st.warning(note, icon="⚠️")
    if summary.get("insufficient_criteria"):
        st.error("Insufficient evidence for criteria: "
                 + ", ".join(str(c) for c in summary["insufficient_criteria"])
                 + ". Arguments for these criteria are not invented.", icon="🚫")


# --------------------------------------------------------------------------
# Ruling / Answer tabs
# --------------------------------------------------------------------------
@st.dialog("Full ruling", width="large")
def full_ruling_dialog(result, judgment):
    if judgment.get("key_deciding_claims"):
        st.markdown("**Key deciding claims:** " + "".join(
            f'<span class="cid {"A" if str(c).startswith("A") else "B" if str(c).startswith("B") else "X"}">'
            f'{esc(c)}</span>' for c in judgment["key_deciding_claims"]),
            unsafe_allow_html=True)
    st.markdown(result.get("final", ""))
    if judgment.get("what_would_change_the_verdict"):
        st.markdown("**What would change this verdict**\n"
                    + "\n".join(f"- {x}" for x in judgment["what_would_change_the_verdict"]))
    if judgment.get("limitations"):
        st.markdown("**Limitations**\n"
                    + "\n".join(f"- {x}" for x in judgment["limitations"]))


def ruling_tab(result):
    case = result.get("case") or {}
    judgment = result.get("judgment") or {}
    if not judgment or not result.get("final"):
        st.warning("The run stopped before the Judge. Debate, evidence and sources "
                   "are still available in their tabs.")
        download_button(result, "dl_partial_ruling", partial=True)
        return
    winner = judgment.get("winner") or result.get("verdict", "")
    side_a, side_b = case.get("side_a", "Side A"), case.get("side_b", "Side B")
    headline = judgment.get("headline") or {
        "A": f"{side_a} edges it", "B": f"{side_b} edges it",
        "draw": "A draw — the margin is below the threshold"}.get(winner, "The Judge's ruling")
    summary = judgment.get("summary") or judgment.get("direct_answer", "")
    left, right = st.columns([1, 2.3], vertical_alignment="center")
    left.markdown(scales(winner, judgment.get("margin")), unsafe_allow_html=True)
    with right:
        st.markdown('<div class="lbl">The judge\'s ruling</div>', unsafe_allow_html=True)
        st.markdown(f'<h2 class="serif" style="margin:4px 0">{esc(headline)}</h2>',
                    unsafe_allow_html=True)
        if summary:
            st.write(summary)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Read full ruling", key="full_btn"):
                full_ruling_dialog(result, judgment)
        with c2:
            download_button(result, "dl_ruling")
    checks = result.get("checks", []) or []
    supported = sum(1 for c in checks if c.get("status") in
                    {"supported", "partly_supported", "partially_supported"})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verdict", {"A": "Side A", "B": "Side B", "draw": "Draw",
                          "balanced": "Depends", "neither": "Neither"}.get(winner, "–"))
    m2.metric("Confidence", str(judgment.get("confidence", "–")).title())
    m3.metric("Conclusion", "Evidence-backed"
              if result.get("conclusion_mode") == "evidence_backed" else "Provisional")
    m4.metric("Claims supported", f"{supported}/{len(checks)}")
    detail = case.get("criteria_detail") or []
    scores = {r.get("criterion"): r for r in judgment.get("criterion_scores", []) or []}
    totals = judgment.get("weighted_totals") or {}
    st.markdown(f'<div style="margin:14px 0 4px" class="lbl">Scorecard &nbsp;·&nbsp; '
                f'<span style="color:var(--a)">A {esc(totals.get("A", "–"))}</span> &nbsp;'
                f'<span style="color:var(--b)">B {esc(totals.get("B", "–"))}</span></div>',
                unsafe_allow_html=True)
    if not detail:
        st.info("No criteria were defined for this run.")
    for crit in detail:
        row = scores.get(crit.get("id"), {}) or {}
        try:
            weight_pct = f"{float(crit.get('weight', 0)) * 100:.0f}%"
        except (TypeError, ValueError):
            weight_pct = str(crit.get("weight", ""))
        with st.expander(f"{crit.get('name', crit.get('id', 'Criterion'))}  ·  weight {weight_pct}  ·  "
                         f"A {row.get('score_a', '–')} vs B {row.get('score_b', '–')}"):
            st.markdown(bars(row.get("score_a"), row.get("score_b")), unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown(f'<span class="cid A">A</span> {esc(row.get("justification_a", ""))}',
                        unsafe_allow_html=True)
            c2.markdown(f'<span class="cid B">B</span> {esc(row.get("justification_b", ""))}',
                        unsafe_allow_html=True)
            if row.get("claim_ids"):
                st.caption("Claims scored: " + ", ".join(str(c) for c in row["claim_ids"]))
    quality = judgment.get("debate_quality") or {}
    if quality:
        with st.expander("Debate quality, per side"):
            for key, label in [("answered_strongest_point", "Answered strongest point"),
                               ("conceded_fairly", "Conceded fairly"),
                               ("fact_inference_separation", "Separated fact and inference"),
                               ("honest_missing_evidence", "Honest about missing evidence")]:
                st.caption(label)
                st.markdown(bars((quality.get("A") or {}).get(key),
                                 (quality.get("B") or {}).get(key)), unsafe_allow_html=True)
    with st.expander("Clerk's case definition"):
        st.write(f"**Intent:** {case.get('intent', 'debate')}")
        st.write(f"**Question type:** {case.get('question_type', '-')}")
        st.write(f"**Side A:** {side_a}")
        st.write(f"**Side B:** {side_b}")
        for crit in detail:
            st.write(f"- {crit.get('id')} {crit.get('name')} (weight {crit.get('weight')})")
        if case.get("region"):
            st.write(f"**Region:** {case['region']}")
        for query in case.get("research_queries", []) or []:
            st.write(f"• {query}")
    research_banner(result)


def answer_tab(result):
    case = result.get("case") or {}
    ledger = result.get("evidence_ledger") or {}
    st.markdown(f'<h2 class="serif">{esc(result.get("question", "Answer"))}</h2>',
                unsafe_allow_html=True)
    if case.get("routing_note"):
        st.caption(case["routing_note"])
    st.markdown(result.get("final", ""))
    cited = [eid for eid in ledger if f"[{eid}]" in (result.get("final", "") or "")]
    if result.get("sources"):
        tags = pill("Researched answer") + pill("No debate needed")
    elif case.get("needs_research"):
        tags = pill("Research requested, no readable sources", "warn") + pill("General knowledge")
    else:
        tags = pill("Direct answer") + pill("No debate needed")
    st.markdown(cite_chips(cited, ledger) + tags if cited else tags, unsafe_allow_html=True)
    research_banner(result)
    download_button(result, "dl_direct")


# --------------------------------------------------------------------------
# Debate tab
# --------------------------------------------------------------------------
def claim_block(claim, side, ledger):
    cid = claim.get("claim_id", "")
    chips = cite_chips(claim.get("evidence_ids") or claim.get("sources") or [], ledger)
    weak = pill("weak link", "warn") if claim.get("weak_link") else ""
    st.markdown(f'<span class="cid {esc(side)}">{esc(cid)}</span>'
                f'{pill(claim.get("type", ""))}{weak}{chips}', unsafe_allow_html=True)
    st.write(claim.get("statement") or claim.get("text", ""))
    if claim.get("reasoning") or claim.get("depends_on") or claim.get("evidence_ids"):
        with st.expander("Why and evidence", expanded=False):
            if claim.get("reasoning"):
                st.caption(claim["reasoning"])
            if claim.get("depends_on"):
                st.caption("Depends on: " + ", ".join(str(d) for d in claim["depends_on"]))
            for eid in claim.get("evidence_ids") or []:
                card = ledger.get(eid) or {}
                if card.get("quote"):
                    st.markdown(f"<blockquote>{esc(card['quote'])}</blockquote>",
                                unsafe_allow_html=True)
                    st.caption(f"{eid} · {card.get('publisher', '')} · {card.get('credibility', '')}")


def debate_tab(result):
    case = result.get("case") or {}
    ledger = result.get("evidence_ledger") or {}
    transcript = result.get("transcript", []) or []
    if not transcript and not result.get("structured_claims"):
        st.info("No debate yet. Run a full debate and both sides will appear here.")
        return
    rnd = st.radio("Round", ["Opening", "Rebuttal", "Closing"], horizontal=True,
                   label_visibility="collapsed", key="rnd")
    cols = st.columns(2)
    if rnd == "Opening":
        entry = next((e for e in transcript if e.get("stage") == "opening"),
                     transcript[0] if transcript else {})
        for col, s, key, notes_key, fig_key in (
                (cols[0], "A", "claims_a", "no_evidence_a", "figures_unsupported_a"),
                (cols[1], "B", "claims_b", "no_evidence_b", "figures_unsupported_b")):
            with col, st.container(border=True):
                st.markdown(f'<div class="sidehead {s}"><i>{s}</i>'
                            f'<b>{esc(case.get("side_" + s.lower(), "Side " + s))}</b></div>',
                            unsafe_allow_html=True)
                claims = entry.get(key) or [c for c in result.get("structured_claims", []) or []
                                            if c.get("side") == s]
                if not claims:
                    st.caption("Insufficient evidence: no validated claims.")
                for c in claims:
                    claim_block(c, s, ledger)
                    st.divider()
                if entry.get(notes_key):
                    st.caption("No evidence found for: " + "; ".join(
                        str(x) for x in entry[notes_key]))
                if entry.get(fig_key):
                    st.warning("Figures with no support in any retrieved source: "
                               + ", ".join(str(x) for x in entry[fig_key]), icon="🔎")
    elif rnd == "Rebuttal":
        rebuttals = result.get("rebuttals") or []
        concessions = result.get("concessions") or {}
        if not rebuttals:
            st.info("No rebuttal round in this run. Use 2 or more debate rounds for rebuttals.")
        for col, s in zip(cols, ["A", "B"]):
            with col, st.container(border=True):
                st.markdown(f'<div class="sidehead {s}"><i>{s}</i>'
                            f'<b>{esc(case.get("side_" + s.lower(), "Side " + s))}</b></div>',
                            unsafe_allow_html=True)
                rows = [r for r in rebuttals if r.get("side") == s]
                if not rows:
                    st.caption("No validated rebuttals.")
                for r in rows:
                    opp = "B" if s == "A" else "A"
                    st.markdown(f'attacks <span class="cid {opp}">{esc(r.get("target_claim_id", ""))}</span>'
                                f'{pill(r.get("attack_type", ""))}'
                                f'{cite_chips(r.get("evidence_ids") or [], ledger)}',
                                unsafe_allow_html=True)
                    st.write(r.get("argument", ""))
                    st.divider()
                conc = concessions.get(s) or []
                with st.expander(f"Concessions ({len(conc)})"):
                    for x in conc:
                        st.write("• " + str(x))
                    if not conc:
                        st.caption("No concessions recorded.")
    else:
        closing = [e for e in transcript if e.get("stage") in ("closing", "corrections")]
        if not closing:
            st.info("No closing statements in this run. The rebuttal and ruling tabs carry the outcome.")
        for entry in closing:
            st.markdown(f'<div class="lbl">Round {esc(entry.get("round"))} · '
                        f'{esc(str(entry.get("stage", "")).title())}</div>',
                        unsafe_allow_html=True)
            c_left, c_right = st.columns(2)
            for col, s, key, conc_key in (
                    (c_left, "A", "advocate_a", "concessions_a"),
                    (c_right, "B", "advocate_b", "concessions_b")):
                with col, st.container(border=True):
                    st.markdown(f'<div class="sidehead {s}"><i>{s}</i>'
                                f'<b>{esc(case.get("side_" + s.lower(), "Side " + s))}</b></div>',
                                unsafe_allow_html=True)
                    st.markdown(entry.get(key, "") or "*No closing statement.*")
                    if entry.get(conc_key):
                        st.caption("Conceded: " + "; ".join(str(x) for x in entry[conc_key]))


# --------------------------------------------------------------------------
# Fact checks tab
# --------------------------------------------------------------------------
def checks_tab(result):
    checks = result.get("checks") or []
    ledger = result.get("evidence_ledger") or {}
    if not checks:
        st.info("No fact checks yet. Run a full debate and every checked claim will appear here.")
        return
    st.caption("Only selected claims are checked. Unverified means the sources did not "
               "settle the claim. It does not mean it is false.")
    options = [f"{name} ({len(checks) if wanted is None else sum(1 for c in checks if c.get('status') in wanted)})"
               for name, wanted in CHECK_FILTERS.items()]
    chosen = st.radio("Filter", options, horizontal=True,
                      label_visibility="collapsed", key="flt")
    wanted = CHECK_FILTERS[chosen.split(" (")[0]]
    shown = [c for c in checks if wanted is None or c.get("status") in wanted]
    if not shown:
        st.info("No claims match this filter.")
        return
    for check in shown:
        label, cls = STATUS.get(check.get("status"), ("⚪ Unresolved", "grey"))
        claim_text = str(check.get("claim", ""))
        with st.expander(f"{label}   {check.get('claim_id', '?')}   {claim_text[:140]}"):
            badges = "".join([
                pill(check.get("relevance", "")) if check.get("relevance") else "",
                pill(check.get("credibility", "")) if check.get("credibility") else "",
                pill(f"confidence {check.get('confidence')}") if check.get("confidence") else "",
                pill("stale evidence", "warn") if check.get("stale") else "",
                pill("weak link", "warn") if check.get("weak_link") else "",
            ])
            if badges:
                st.markdown(badges, unsafe_allow_html=True)
            if check.get("quote_match") and check.get("quote"):
                st.markdown(f"<blockquote>{esc(check['quote'])}</blockquote>",
                            unsafe_allow_html=True)
            else:
                st.caption("No validated supporting or contradicting quotation was found.")
            if check.get("source_id"):
                card = ledger.get(check["source_id"]) or {}
                st.markdown("Source: " + cite_chips([check["source_id"]], ledger)
                            + f'<span class="mute">{esc(card.get("publisher") or check.get("source_title", ""))}</span>',
                            unsafe_allow_html=True)
            if check.get("explanation"):
                st.write(check["explanation"])
            if check.get("unsupported_statistic"):
                st.warning("This statistic is not established by the retrieved sources.", icon="🔎")
            if check.get("followup_query"):
                st.caption(f"Follow-up search: {check['followup_query']}")
            if check.get("reused"):
                st.caption("Result reused: no new relevant evidence appeared.")
            if check.get("searched_sources"):
                with st.expander(f"Passages examined for {check.get('claim_id', 'claim')}"):
                    for source in check["searched_sources"]:
                        url = safe_url(source.get("url"))
                        st.markdown(f"[{source.get('id')}]({url})" if url
                                    else str(source.get("id", "")))
                        st.text(source.get("excerpts", ""))


# --------------------------------------------------------------------------
# Evidence tab
# --------------------------------------------------------------------------
def evidence_tab(result):
    ledger = result.get("evidence_ledger") or {}
    case = result.get("case") or {}
    criteria = case.get("criteria_detail") or []
    crit_names = {c.get("id"): c.get("name") for c in criteria}
    c1, c2 = st.columns(2)
    with c1:
        side = st.radio("Side", ["All sides", "Side A", "Side B"], horizontal=True,
                        label_visibility="collapsed", key="eside")
    with c2:
        crit_options = ["All criteria"] + [str(c.get("id")) for c in criteria]
        crit = st.selectbox("Criterion", crit_options, key="ecrit",
                            label_visibility="collapsed")
    if not ledger:
        st.info("No verified evidence cards. Insufficient evidence was retrieved; "
                "no citations are invented to fill the gap.")
        return
    items = [(k, v) for k, v in ledger.items()
             if (side == "All sides" or v.get("side_relevance") in (side[-1], "both"))
             and (crit == "All criteria" or v.get("criterion") == crit)]
    if not items:
        st.info("No verified evidence cards for this filter. "
                "Insufficient evidence — no citations are invented.")
        return
    cred_cls = {"primary": "ok", "reputable": "ok", "secondary": "warn", "weak": "bad"}
    for i in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (k, v) in zip(cols, items[i:i + 3]):
            with col, st.container(border=True):
                st.markdown(cite_chips([k], ledger)
                            + pill(v.get("credibility", ""),
                                   cred_cls.get(v.get("credibility"), "grey")),
                            unsafe_allow_html=True)
                st.markdown(f"**{esc(v.get('title') or v.get('url', ''))}**")
                side_label = {"A": "Side A", "B": "Side B"}.get(
                    v.get("side_relevance"), "Both sides")
                st.caption(f"{v.get('publisher', '')} · {v.get('source_type', '')} · "
                           f"{v.get('date') or 'date unknown'} · {side_label} · "
                           f"{v.get('criterion', '')} {crit_names.get(v.get('criterion'), '')}")
                if v.get("quote"):
                    st.caption(f"“{str(v['quote'])[:220]}”")
                with st.expander("Exact quote"):
                    st.markdown(f"<blockquote>{esc(v.get('quote', ''))}</blockquote>",
                                unsafe_allow_html=True)
                    st.caption("Quote verified in page text ✓")
                    url = safe_url(v.get("url"))
                    if url:
                        st.markdown(f"[Open source]({url})")


# --------------------------------------------------------------------------
# Under the hood tab
# --------------------------------------------------------------------------
def tech_tab(result):
    view = st.radio("View", ["Sources", "Issues", "Run log", "Usage"], horizontal=True,
                    label_visibility="collapsed", key="tech")
    if view == "Sources":
        research_banner(result)
        sources = result.get("sources") or []
        if not sources:
            st.info("No readable web sources were retrieved.")
        for source in sources:
            tier = str(source.get("quality_tier", "other")).replace("_", " ")
            with st.expander(f"{source.get('id', 'S')} · {source.get('title') or source.get('url', 'Untitled')} · {tier}"):
                url = safe_url(source.get("url"))
                if url:
                    st.markdown(f"[Open source]({url})")
                bits = [f"Source type: {tier} ({source.get('quality_reason', '')})",
                        f"Text: {str(source.get('text_source', 'page')).replace('_', ' ')}"]
                if source.get("publication_date"):
                    bits.append(f"Published: {source['publication_date']}")
                if source.get("retrieved_at_utc"):
                    bits.append(f"Retrieved: {str(source['retrieved_at_utc'])[:19]}")
                if source.get("query"):
                    bits.append(f"Found by: {source['query']}")
                st.caption(" | ".join(bits))
                st.text(str(source.get("text", "No extracted text available."))[:6000])
        log = (result.get("research_summary") or {}).get("search_log")
        if log:
            with st.expander("Search provider log"):
                st.json(log)
    elif view == "Issues":
        errors = result.get("research_errors") or []
        if not errors:
            st.success("No retrieval issues. Every search and page fetch worked.")
        for kind in sorted({e.get("kind", "error") for e in errors}):
            items = [e for e in errors if e.get("kind", "error") == kind]
            with st.expander(f"{str(kind).replace('_', ' ')} ×{len(items)}"):
                if ERROR_HELP.get(kind):
                    st.write(ERROR_HELP[kind])
                for e in items[:8]:
                    st.caption(str(e.get("url") or e.get("query") or ""))
        if errors:
            st.caption("Search engine failures do not mean no evidence exists.")
    elif view == "Run log":
        rows = result.get("run_log") or (result.get("usage") or {}).get("run_log") or []
        if not rows:
            st.info("No LLM calls were logged for this run.")
        else:
            st.dataframe([{"agent": r.get("agent"), "provider": r.get("provider"),
                           "model": r.get("model"),
                           "tokens": (r.get("prompt_tokens", 0) or 0)
                           + (r.get("completion_tokens", 0) or 0),
                           "seconds": r.get("latency_seconds"),
                           "retries": r.get("retries"),
                           "finish": r.get("finish_reason") or r.get("error_kind")}
                          for r in rows],
                         use_container_width=True, hide_index=True)
    else:
        usage = result.get("usage") or {}
        if not usage:
            st.info("No usage data for this run.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("Model calls", usage.get("llm_calls", 0))
            b.metric("Attempts", usage.get("attempts", 0))
            c.metric("Tokens", f"{usage['total_tokens']:,}"
                     if isinstance(usage.get("total_tokens"), int)
                     else usage.get("total_tokens", 0))
            d.metric("Total time", f"{result.get('elapsed_seconds', '–')} s")
            st.caption(f"Retries: {usage.get('retries', 0)} | failed attempts: "
                       f"{usage.get('failed_attempts', 0)} | by provider: "
                       f"{usage.get('by_provider')} | by agent: {usage.get('calls_by_agent')}")
            st.caption("Token counts are reported by the provider and may be missing "
                       "for some endpoints.")
    download_button(result, f"dl_tech_{view}",
                    partial=bool(st.session_state.get("partial_result")
                                 and not st.session_state.get("result")))


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
def main():
    st.markdown(CSS + bg(), unsafe_allow_html=True)
    providers = configured_providers()

    top_l, top_r = st.columns([4, 1], vertical_alignment="center")
    top_l.markdown('<div class="brand"><div class="mk">⚖️</div><div><b>AI Debate Court</b>'
                   '<small>INTELLIGENCE • REASONING • JUSTICE</small></div></div>',
                   unsafe_allow_html=True)
    with top_r.popover("⚙ Case settings", use_container_width=True):
        provider_options = ["Default"] + [p.title() for p, ok in providers.items() if ok]
        if st.session_state["provider_label"] not in provider_options:
            st.session_state["provider_label"] = "Default"
        st.caption("Model provider")
        st.radio("Model provider", provider_options, horizontal=True,
                 key="provider_label", label_visibility="collapsed")
        st.caption("Language")
        st.radio("Language", ["English", "Roman Urdu"], horizontal=True,
                 key="language", label_visibility="collapsed")
        st.caption("Response mode")
        st.radio("Response mode", ["Auto", "Direct", "Research", "Debate"],
                 horizontal=True, key="mode_label", label_visibility="collapsed")
        st.slider("Debate rounds", 1, 4, key="rounds",
                  help="Round 1 = openings. Later rounds = rebuttals. The last round closes.")
        st.slider("Research sources", 3, 12, key="max_sources")
        st.text_input("Country or region", key="region", placeholder="e.g. Pakistan")
        st.text_area("About you (optional)", key="about_user", max_chars=500, height=80,
                     placeholder="Background, goals, constraints. Used only for personal decisions.")
        st.checkbox("Follow-up research for unverified claims", key="allow_followup")
        st.checkbox("Advocates answer fact-check corrections", key="allow_corrections",
                    help="Runs only if a claim was contradicted or a statistic is unverified.")
        rounds = int(st.session_state["rounds"])
        st.caption(f"A full debate uses about {6 + 2 * rounds} to {10 + 2 * rounds} model calls.")

    st.markdown('<div class="hero"><h1>Put any question <em>on trial.</em></h1>'
                '<p>Two advocates argue. Every claim traces to verified evidence. '
                'A judge scores the case.</p></div>', unsafe_allow_html=True)

    if not any(providers.values()):
        st.error("**No model key found.** Add GROQ_API_KEY or the DeepSeek settings "
                 "to your .env file, then restart Streamlit.")

    # Example chips above the form. on_click runs before the form's text_area
    # widget is instantiated, so setting "q" there can never crash with
    # StreamlitWidgetAlreadyInstantiatedError.
    for col, ex in zip(st.columns(len(EXAMPLES)), EXAMPLES):
        col.button(ex, use_container_width=True, key="ex_" + ex,
                   on_click=lambda ex=ex: st.session_state.__setitem__("q", ex))

    with st.form("case"):
        st.markdown('<div class="lbl">The motion</div>', unsafe_allow_html=True)
        st.text_area("Your question", key="q", max_chars=1500, height=90,
                     label_visibility="collapsed",
                     placeholder="Ask anything: a definition, a comparison, or a decision, "
                                 "e.g. 'AI vs SE'")
        ask = st.form_submit_button("⚖️  Ask the court", type="primary")

    slot = st.empty()
    if ask:
        if not any(providers.values()):
            st.warning("No model key found. Add GROQ_API_KEY or the DeepSeek settings "
                       "to your .env file, then restart.")
        elif not st.session_state["q"].strip():
            st.warning("Enter a question first.")
        else:
            run_pipeline(slot)

    result = current_result()
    if st.session_state.get("stage_names"):
        slot.markdown(_rail_html(), unsafe_allow_html=True)
    if st.session_state.get("run_status") == "error" and result:
        st.error("The run stopped before finishing. Completed work is kept below. "
                 + st.session_state.get("run_error", ""))

    if result:
        if is_direct(result):
            t1, t2, t3 = st.tabs(["Answer", "Evidence", "Under the hood"])
            with t1:
                answer_tab(result)
            with t2:
                evidence_tab(result)
            with t3:
                tech_tab(result)
        else:
            t1, t2, t3, t4, t5 = st.tabs(
                ["⚖️ Ruling", "🗣️ Debate", "🔎 Fact checks", "📚 Evidence", "🛠 Under the hood"])
            with t1:
                ruling_tab(result)
            with t2:
                debate_tab(result)
            with t3:
                checks_tab(result)
            with t4:
                evidence_tab(result)
            with t5:
                tech_tab(result)
    else:
        st.markdown('<div class="lbl" style="margin:26px 0 8px;text-align:center">'
                    'The bench · tap an agent</div>', unsafe_allow_html=True)
        for col, (name, desc) in zip(st.columns(6), AGENTS.items()):
            with col.popover(name, use_container_width=True):
                st.write(desc)


main()
