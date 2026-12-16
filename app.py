"""AI Debate Court — Streamlit frontend.

Presentation layer only: the LangGraph pipeline in court.py, provider routing
in llm.py and all evidence/validation logic are unchanged.  The visual design
implements index.html (the court design reference kept in this repo).
"""
import copy
import html
import json
import time

import streamlit as st

from court import build_court
from llm import (LLMError, configured_providers, describe_config, reset_usage,
                 set_provider_override, usage_snapshot)

st.set_page_config(page_title="AI Debate Court", page_icon="⚖️", layout="wide",
                   initial_sidebar_state="collapsed")

EXAMPLES = ["What is Artificial Intelligence?", "AI vs SE",
            "Should I choose AI or Software Engineering?",
            "Is remote work better than office work?"]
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
AGENTS = [
    ("Clerk", "▤", "", "Defines the case: sides, question type, 4 to 6 weighted criteria.",
     "Understands short or broken questions such as “AI vs SE”. Classifies the question "
     "(comparison, concept, profile, technical, policy), sets Side A and Side B, and writes "
     "weighted criteria that sum to 1."),
    ("Researcher", "⌕", "", "Searches the web and builds the Evidence Ledger.",
     "Runs separate searches per criterion and side, plus one adversarial query per side. "
     "Fetches pages and PDFs safely, extracts verbatim quotes, and discards any quote that code "
     "cannot find in the page text. Criteria without cards are marked insufficient, never filled from memory."),
    ("Advocate A", "A", "sa", "Argues the strongest case for Side A.",
     "Makes structured claims only. Fact claims must cite evidence IDs, inference claims must "
     "list what they depend on, opinions are labelled. A code validator rejects invented "
     "citations and re-prompts."),
    ("Advocate B", "B", "sb", "Attacks A first, then builds its own case.",
     "Answers Advocate A's weakest points before presenting its own claims, under the same citation rules."),
    ("Fact checker", "⛨", "", "Checks every claim against its quotes.",
     "Two separate checks per claim, using only the claim and its cited quotes: relevance, then "
     "entailment. Records credibility, evidence date and a stale flag."),
    ("Judge", "⚖", "", "Scores each criterion; code computes totals.",
     "Sees only fact-checked claims, rebuttals, concessions and weights, never raw prose. "
     "Unsupported claims score 0 and contradicted claims go negative, enforced in code. "
     "A draw is declared only if the margin is under 0.5."),
]
PAGES = [("case", "Case", "Ask the court"), ("live", "Live court", "Watch it work"),
         ("ruling", "Ruling", "The verdict"), ("debate", "Debate", "Both sides"),
         ("checks", "Fact checks", "What held up"), ("evidence", "Evidence", "The ledger"),
         ("tech", "Under the hood", "Sources and logs")]

# --------------------------------------------------------------------------
# Session defaults (settings survive page/theme changes)
# --------------------------------------------------------------------------
_DEFAULTS = {
    "theme": "dark", "page": "case", "question_text": "",
    "provider_label": "Default", "language": "English", "mode_label": "Auto",
    "rounds": 2, "max_sources": 8, "region": "", "about_user": "",
    "allow_followup": True, "allow_corrections": True,
    "result": None, "partial_result": None, "feed": [], "stages": [],
    "run_status": "idle", "run_error": "", "pending_run": False,
    "selected_agent": None, "selected_evidence": None, "show_full_ruling": False,
    "debate_view": "Opening", "check_filter": "All", "evidence_side": "All sides",
    "evidence_criterion": "All criteria", "tech_view": "Sources", "ask_warning": "",
}
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# Streamlit deletes widget state for widgets not rendered in a run (e.g. the
# question box while on another tab), so back up Case-page widget values and
# restore them on return. Backups only happen on the Case page, where the
# widgets actually hold the user's values.
_WIDGET_KEYS = ("question_text", "rounds", "max_sources", "region", "about_user",
                "allow_followup", "allow_corrections")


def _backup_widgets():
    if st.session_state.get("page") != "case":
        return
    backup = st.session_state.setdefault("_widget_backup", {})
    for key in _WIDGET_KEYS:
        if key in st.session_state:
            backup[key] = st.session_state[key]


def _restore_widgets():
    backup = st.session_state.get("_widget_backup") or {}
    for key in _WIDGET_KEYS:
        if key in backup and st.session_state.get(key) == _DEFAULTS[key] \
                and backup[key] != _DEFAULTS[key]:
            st.session_state[key] = backup[key]

# --------------------------------------------------------------------------
# Theme / CSS (index.html court design, adapted to Streamlit)
# --------------------------------------------------------------------------
_THEMES = {
    "dark": dict(bg="#0D0F13", bg2="#13161C", panel="rgba(24,28,36,.78)",
                 line="rgba(237,230,214,.14)", seg="rgba(0,0,0,.30)", text="#EDE6D6",
                 mute="#9A9686", brass="#D9AE55", onbrass="#1A1405", a="#33C9BC",
                 abg="rgba(51,201,188,.13)", b="#E36FB4", bbg="rgba(227,111,180,.13)",
                 ok="#86C954", warn="#EBBB3F", bad="#F06363", grey="#8E929B",
                 brassbg="rgba(217,174,85,.12)", input="#10131A",
                 paper="rgba(237,230,214,.045)"),
    "light": dict(bg="#F3EEE3", bg2="#FBF8F1", panel="rgba(255,252,245,.86)",
                  line="rgba(27,26,23,.15)", seg="rgba(27,26,23,.07)", text="#1D1B17",
                  mute="#6C675A", brass="#9A6C10", onbrass="#FFF8E6", a="#0A7E77",
                  abg="rgba(10,126,119,.10)", b="#A62D7C", bbg="rgba(166,45,124,.09)",
                  ok="#3E8A1E", warn="#A87607", bad="#C23030", grey="#6F737C",
                  brassbg="rgba(154,108,16,.10)", input="#FFFDF7",
                  paper="rgba(27,26,23,.05)"),
}


def inject_css():
    t = _THEMES[st.session_state["theme"]]
    vars_css = ";".join(f"--{k}:{v}" for k, v in t.items())
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400..700;1,9..144,400..700&family=Instrument+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{{{vars_css}}}
html,body,.stApp{{background:var(--bg);color:var(--text);font-family:'Instrument Sans',system-ui,sans-serif}}
.stApp{{background:
 radial-gradient(520px 520px at -12% 24%, var(--abg), transparent 65%),
 radial-gradient(520px 520px at 112% 24%, var(--bbg), transparent 65%),
 var(--bg)}}
/* faint paper lines, masked to fade out like index.html (never full-strength rules) */
.stApp::after{{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.55;
 background-image:repeating-linear-gradient(180deg,transparent 0 31px,var(--paper) 31px 32px);
 -webkit-mask-image:radial-gradient(ellipse at 50% 0%,#000,transparent 70%);
 mask-image:radial-gradient(ellipse at 50% 0%,#000,transparent 70%)}}
.stApp::before{{content:"";position:fixed;left:50%;top:0;bottom:0;width:1px;z-index:0;pointer-events:none;
 background:repeating-linear-gradient(180deg,var(--brass) 0 6px,transparent 6px 16px);opacity:.10}}
[data-testid="stHeader"],[data-testid="stToolbar"],footer{{display:none!important}}
.block-container{{max-width:1120px;padding:1.2rem 1.2rem 5rem;position:relative;z-index:1}}
h1,h2,h3,.stMarkdown h1,.stMarkdown h2,.stMarkdown h3{{font-family:'Fraunces',Georgia,serif!important;
 font-weight:560!important;color:var(--text)}}
.adc-verdict-h{{font:560 clamp(22px,3.2vw,30px)/1.2 'Fraunces',Georgia,serif!important;margin:6px 0 10px}}
p,li,span,label,div{{color:inherit}}
a{{color:var(--brass)}}
.adc-brand{{display:flex;align-items:center;gap:12px}}
.adc-mark{{width:42px;height:42px;border-radius:12px;border:1px solid var(--brass);display:grid;place-items:center;
 color:var(--brass);background:rgba(217,174,85,.08);font-size:22px;flex:none}}
.adc-brand b{{font-family:'Fraunces',Georgia,serif;font-weight:600;font-size:21px;letter-spacing:.01em}}
.adc-brand small{{display:block;font:500 10px 'IBM Plex Mono',monospace;letter-spacing:.26em;color:var(--mute)}}
.adc-docket-wrap{{display:flex;justify-content:flex-end;align-items:center;height:100%;min-height:42px}}
.adc-docket{{display:inline-block;width:fit-content;white-space:nowrap;
 font:500 11px 'IBM Plex Mono',monospace;color:var(--mute);border:1px dashed var(--line);
 border-radius:999px;padding:6px 12px;text-align:center}}
.adc-lbl{{font:500 11px 'IBM Plex Mono',monospace;letter-spacing:.16em;text-transform:uppercase;
 color:var(--brass);margin:2px 0 12px}}
.adc-mute{{color:var(--mute)}} .adc-mono{{font-family:'IBM Plex Mono',monospace}}
.adc-hero{{text-align:center;padding:26px 0 26px}}
.adc-hero .tag{{font:500 11px 'IBM Plex Mono',monospace;letter-spacing:.34em;color:var(--mute);margin-bottom:14px}}
.stMarkdown .adc-hero h1,.adc-hero h1{{font-family:'Fraunces',Georgia,serif!important;font-weight:560!important;
 font-size:clamp(34px,6vw,62px);line-height:1.04;margin:0;letter-spacing:-.02em}}
.adc-hero h1 em{{color:var(--brass);font-weight:500;font-style:italic}}
.adc-hero p{{max-width:680px;margin:14px auto 0;color:var(--mute);font-size:16px;line-height:1.55;
 text-wrap:balance}}
.adc-card{{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:20px;margin-bottom:14px;
 backdrop-filter:blur(12px)}}
.adc-frame{{position:relative}} .adc-frame::before{{content:"";position:absolute;inset:5px;border:1px solid var(--line);
 border-radius:15px;pointer-events:none}}
[data-testid="stVerticalBlockBorderWrapper"]{{background:var(--panel);border:1px solid var(--line)!important;
 border-radius:20px!important;backdrop-filter:blur(12px);padding:20px 22px 16px!important}}
.stButton>button,.stDownloadButton>button{{border-radius:12px;border:1px solid var(--line);background:var(--panel);
 color:var(--text);font-weight:500;transition:.2s;white-space:normal;height:auto;min-height:40px;
 padding:8px 14px;line-height:1.35}}
/* Streamlit truncates button/segmented/expander label text with nowrap+ellipsis; undo it everywhere */
.stButton>button *,.stDownloadButton>button *,
[data-testid="stSegmentedControl"] button *,[data-testid="stExpander"] summary *,
label p{{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;
 overflow-wrap:break-word}}
.stButton>button:hover,.stDownloadButton>button:hover{{border-color:var(--brass);color:var(--brass)}}
.stButton>button[kind="primary"]{{background:var(--brass);color:var(--onbrass);border-color:var(--brass);font-weight:600}}
.stButton>button[kind="primary"]:hover{{color:var(--onbrass);transform:translateY(-1px);
 box-shadow:0 10px 26px rgba(217,174,85,.30)}}
.st-key-theme_toggle button *,.st-key-ask_court button *{{white-space:nowrap!important}}
[data-testid="stSegmentedControl"] button{{height:auto;min-height:36px;font-size:13px}}
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[aria-pressed="true"]{{background:var(--brass)!important;
 color:var(--onbrass)!important;font-weight:600}}
[data-testid="stSlider"] [role="slider"]{{background:var(--brass)!important;border-color:var(--brass)!important}}
/* nav pills: two lines like index.html — bold title, mono subtitle (CSS ::after per page key) */
.st-key-adc-nav{{background:var(--panel);border:1px solid var(--line);border-radius:20px;padding:8px;
 position:sticky;top:8px;z-index:30;backdrop-filter:blur(16px);margin:16px 0 24px}}
.st-key-adc-nav [data-testid="stHorizontalBlock"]{{flex-wrap:nowrap;overflow-x:auto;gap:6px;
 scrollbar-width:none}}
.st-key-adc-nav [data-testid="stColumn"]{{flex:1 0 118px;min-width:118px}}
.st-key-adc-nav .stButton>button{{width:100%;min-height:58px;height:100%;display:flex;flex-direction:column;
 align-items:flex-start;justify-content:center;gap:3px;text-align:left;padding:10px 14px;
 border:1px solid transparent;background:transparent;color:var(--text);
 font-weight:600;font-size:14px;border-radius:13px}}
.st-key-adc-nav .stButton>button::after{{font:400 10.5px 'IBM Plex Mono',monospace;
 letter-spacing:.04em;color:var(--mute);white-space:nowrap}}
.st-key-nav_case button::after{{content:"Ask the court"}}
.st-key-nav_live button::after{{content:"Watch it work"}}
.st-key-nav_ruling button::after{{content:"The verdict"}}
.st-key-nav_debate button::after{{content:"Both sides"}}
.st-key-nav_checks button::after{{content:"What held up"}}
.st-key-nav_evidence button::after{{content:"The ledger"}}
.st-key-nav_tech button::after{{content:"Sources and logs"}}
.st-key-adc-nav .stButton>button:hover{{border-color:var(--line);background:rgba(127,127,127,.07);color:var(--text)}}
.st-key-adc-nav .stButton>button[kind="primary"]{{background:var(--brassbg);border-color:var(--brass);
 color:var(--brass);box-shadow:none;transform:none}}
.st-key-adc-nav .stButton>button[kind="primary"]:hover{{color:var(--brass);transform:none;box-shadow:none}}
/* example chips: pill shape, full text wraps, never ellipsis */
.st-key-adc-examples{{margin-top:4px}}
.st-key-adc-examples .stButton>button{{border-radius:999px;padding:7px 13px;min-height:36px;
 font-size:13px;background:rgba(127,127,127,.06)}}
.st-key-adc-examples .stButton>button:hover{{transform:translateY(-2px)}}
[data-baseweb="textarea"],[data-baseweb="input"]{{background:var(--input)!important;
 border:1px solid var(--line)!important;border-radius:14px!important}}
[data-baseweb="textarea"]:focus-within,[data-baseweb="input"]:focus-within{{border-color:var(--brass)!important;
 box-shadow:0 0 0 4px rgba(217,174,85,.15)!important}}
textarea,input[type="text"]{{background:transparent!important;border:none!important;
 border-radius:14px!important;color:var(--text)!important;font-family:'Instrument Sans',system-ui,sans-serif}}
textarea::placeholder,input::placeholder{{color:var(--mute)!important;opacity:.85}}
[data-testid="stExpander"]{{background:var(--panel);border:1px solid var(--line);border-radius:16px;margin-bottom:10px}}
[data-testid="stExpander"] summary{{font-weight:600}}
.adc-pill{{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;
 font:500 11.5px 'IBM Plex Mono',monospace;border:1px solid var(--line);margin:2px 4px 2px 0;
 white-space:normal;overflow-wrap:break-word;text-align:left}}
.adc-pill.ok{{color:var(--ok);border-color:currentColor}} .adc-pill.warn{{color:var(--warn);border-color:currentColor}}
.adc-pill.bad{{color:var(--bad);border-color:currentColor}} .adc-pill.grey{{color:var(--grey);border-color:currentColor}}
.adc-pill.sa{{color:var(--a);background:var(--abg);border-color:transparent}}
.adc-pill.sb{{color:var(--b);background:var(--bbg);border-color:transparent}}
.adc-cite{{font:500 11.5px 'IBM Plex Mono',monospace;color:var(--brass)!important;background:rgba(217,174,85,.10);
 border:1px solid rgba(217,174,85,.45);border-radius:7px;padding:2px 8px;text-decoration:none!important;
 display:inline-block;margin:2px 3px 2px 0}}
.adc-cite:hover{{background:var(--brass);color:var(--onbrass)!important}}
.adc-tile{{padding:16px 18px;border-radius:16px;border:1px solid var(--line);background:var(--panel);height:100%}}
.adc-tile .adc-lbl{{color:var(--mute);font-size:10px;margin:0}}
.adc-tile b{{display:block;font:600 24px 'Fraunces',Georgia,serif;margin:6px 0 2px;overflow-wrap:break-word}}
.adc-tile span{{overflow-wrap:break-word}}
.adc-tile.sa b{{color:var(--a)}} .adc-tile.sb b{{color:var(--b)}}
.adc-side{{border:1px solid var(--line);border-radius:20px;background:var(--panel);overflow:hidden;margin-bottom:14px}}
.adc-side>header{{display:flex;align-items:center;gap:10px;padding:14px 18px;border-bottom:1px solid var(--line)}}
.adc-side.sa>header{{background:var(--abg)}} .adc-side.sb>header{{background:var(--bbg)}}
.adc-side>header i{{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;font:700 14px 'Fraunces',serif;font-style:normal;color:var(--bg);flex:none}}
.adc-side.sa>header i{{background:var(--a)}} .adc-side.sb>header i{{background:var(--b)}}
.adc-side>header b{{font-family:'Fraunces',serif;font-size:17px}}
.adc-side.sa>header b{{color:var(--a)}} .adc-side.sb>header b{{color:var(--b)}}
.adc-claim{{padding:14px 18px;border-top:1px solid var(--line);border-left:3px solid transparent}}
.adc-claim:first-of-type{{border-top:0}}
.adc-side.sa .adc-claim:hover{{border-left-color:var(--a);background:var(--abg)}}
.adc-side.sb .adc-claim:hover{{border-left-color:var(--b);background:var(--bbg)}}
.adc-cid{{font:700 12px 'IBM Plex Mono',monospace;padding:2px 8px;border-radius:7px}}
.adc-cid.sa{{color:var(--a);background:var(--abg)}} .adc-cid.sb{{color:var(--b);background:var(--bbg)}}
.adc-cid.brass{{color:var(--brass);background:rgba(217,174,85,.12)}}
.adc-claim details,.adc-crit details{{margin-top:8px}} .adc-claim summary,.adc-crit summary{{color:var(--brass);cursor:pointer;font-size:13px}}
.adc-quote{{margin:10px 0;padding:12px 16px;border-left:3px solid var(--brass);background:rgba(217,174,85,.07);
 font:italic 500 15px/1.55 'Fraunces',serif;border-radius:0 12px 12px 0}}
.adc-bar{{display:flex;align-items:center;gap:10px;font:500 12px 'IBM Plex Mono',monospace;margin:4px 0}}
.adc-bar .track{{flex:1;height:9px;border-radius:9px;background:var(--seg);overflow:hidden}}
.adc-bar .fill{{display:block;height:100%;border-radius:9px}}
.adc-bar.sa .fill{{background:var(--a)}} .adc-bar.sb .fill{{background:var(--b)}}
.adc-bar em{{font-style:normal;min-width:30px;text-align:right}}
.adc-bar.sa em{{color:var(--a)}} .adc-bar.sb em{{color:var(--b)}}
.adc-crit{{padding:14px 0;border-top:1px solid var(--line)}} .adc-crit:first-of-type{{border-top:0}}
.adc-just{{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding-top:10px;font-size:13.5px}}
.adc-just div{{padding:12px 14px;border-radius:12px}}
.adc-just .sa{{background:var(--abg);border-left:3px solid var(--a)}}
.adc-just .sb{{background:var(--bbg);border-left:3px solid var(--b)}}
.adc-rail{{display:flex;gap:4px;position:relative;padding:8px 0 2px;overflow-x:auto}}
.adc-node{{flex:1;min-width:96px;text-align:center;font-size:12.5px;color:var(--mute);position:relative;padding-top:2px}}
.adc-node i{{display:grid;place-items:center;width:54px;height:54px;border-radius:50%;margin:0 auto 8px;
 background:var(--bg2);border:2px solid var(--line);font-style:normal;font:700 17px 'Fraunces',serif}}
.adc-node.run i{{border-color:var(--brass);color:var(--brass);animation:adc-pulse 1.5s infinite}}
.adc-node.done i{{background:var(--brass);border-color:var(--brass);color:var(--onbrass)}}
.adc-node.fail i{{background:var(--bad);border-color:var(--bad);color:#fff}}
.adc-node.run,.adc-node.done{{color:var(--text)}}
@keyframes adc-pulse{{0%{{box-shadow:0 0 0 0 rgba(217,174,85,.55)}}80%,100%{{box-shadow:0 0 0 11px transparent}}}}
.adc-progress{{height:3px;border-radius:3px;background:var(--seg);margin:12px 4% 4px;overflow:hidden}}
.adc-progress i{{display:block;height:100%;background:var(--brass);transition:width .8s}}
.adc-feed{{list-style:none;margin:0;padding:0}}
.adc-feed li{{display:flex;gap:12px;padding:11px 0;border-top:1px solid var(--line);font-size:13.5px}}
.adc-feed li:first-child{{border-top:0}} .adc-feed b{{min-width:110px;color:var(--brass)}}
.adc-feed li.bad b{{color:var(--bad)}}
.adc-spin{{width:22px;height:22px;border-radius:50%;border:3px solid var(--line);border-top-color:var(--brass);
 animation:adc-sp 1s linear infinite;flex:none;display:inline-block;vertical-align:middle}}
@keyframes adc-sp{{to{{transform:rotate(360deg)}}}}
.adc-alert{{padding:14px 16px;border-radius:14px;border:1px solid currentColor;margin-bottom:14px}}
.adc-alert.bad{{color:var(--bad);background:rgba(240,99,99,.08)}}
.adc-alert.warn{{color:var(--warn);background:rgba(235,187,63,.08)}}
.adc-alert div{{color:var(--text)}}
.adc-empty{{text-align:center;padding:40px 20px;color:var(--mute)}}
.adc-empty b{{display:block;font:600 20px 'Fraunces',serif;color:var(--text);margin-bottom:6px}}
.adc-evquote{{font-style:italic;color:var(--mute);font-size:13.5px;display:-webkit-box;-webkit-line-clamp:4;
 -webkit-box-orient:vertical;overflow:hidden}}
@media(max-width:860px){{.adc-just{{grid-template-columns:1fr}} .adc-docket{{display:none}}
 .adc-feed b{{min-width:84px}} .block-container{{padding:.8rem .7rem 4rem}}}}
@media(prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def esc(value):
    return html.escape(str(value if value is not None else ""), quote=True)


def safe_url(url):
    url = str(url or "").strip()
    return url if url.startswith(("https://", "http://")) else ""


def pill(text, cls=""):
    return f'<span class="adc-pill {cls}">{esc(text)}</span>'


def chips_html(evidence_ids, ledger):
    if not evidence_ids:
        return pill("no evidence cited", "grey")
    out = []
    for eid in evidence_ids:
        card = (ledger or {}).get(eid) or {}
        url = safe_url(card.get("url"))
        out.append(f'<a class="adc-cite" href="{esc(url)}" target="_blank" rel="noopener">{esc(eid)}</a>'
                   if url else f'<span class="adc-cite">{esc(eid)}</span>')
    return " ".join(out)


def segmented(label, options, state_key):
    """Segmented control with radio fallback; value persists in session_state."""
    current = st.session_state.get(state_key)
    if current not in options:
        current = options[0]
        st.session_state[state_key] = current
    if hasattr(st, "segmented_control"):
        value = st.segmented_control(label, options, default=current,
                                     key=f"seg_{state_key}", label_visibility="collapsed")
        if value in options:
            st.session_state[state_key] = value
            return value
        return current
    value = st.radio(label, options, index=options.index(current), horizontal=True,
                     key=f"seg_{state_key}", label_visibility="collapsed")
    st.session_state[state_key] = value
    return value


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


def current_result():
    return st.session_state.get("result") or st.session_state.get("partial_result")


def is_direct(result):
    return bool(result) and (result.get("case") or {}).get("mode", "direct") == "direct"


def go(page):
    st.session_state["page"] = page
    st.rerun()


def download_button(result, key, partial=False):
    st.download_button("⬇ Partial JSON" if partial else "⬇ Case JSON",
                       data=json.dumps(slim(result), ensure_ascii=False, indent=2),
                       file_name="partial_debate_case.json" if partial else "debate_case.json",
                       mime="application/json", key=key)


# --------------------------------------------------------------------------
# Header + navigation
# --------------------------------------------------------------------------
def render_header():
    result = current_result()
    case = (result or {}).get("case") or {}
    docket = ("EVIDENCE-GROUNDED DEBATE" if not case else
              f"{str(case.get('question_type') or case.get('mode') or 'case').upper()} · "
              f"{'DIRECT ANSWER' if is_direct(result) else 'FULL DEBATE'}")
    left, mid, right = st.columns([5, 2.4, 1.1])
    with left:
        st.markdown('<div class="adc-brand"><div class="adc-mark">⚖</div><div>'
                    '<b>AI Debate Court</b><small>INTELLIGENCE • REASONING • JUSTICE</small>'
                    '</div></div>', unsafe_allow_html=True)
    with mid:
        st.markdown(f'<div class="adc-docket-wrap"><span class="adc-docket">{esc(docket)}</span></div>',
                    unsafe_allow_html=True)
    with right:
        dark = st.session_state["theme"] == "dark"
        if st.button("☀ Light" if dark else "☾ Dark", key="theme_toggle",
                     help="Toggle light or dark theme", use_container_width=True):
            _backup_widgets()
            st.session_state["theme"] = "light" if dark else "dark"
            st.rerun()


def render_nav():
    result = current_result()
    direct = is_direct(result)
    page = st.session_state["page"]
    if direct and page in ("debate", "checks"):
        page = st.session_state["page"] = "ruling"
    pages = [(k, ("Answer" if k == "ruling" and direct else n), s)
             for k, n, s in PAGES if not (direct and k in ("debate", "checks"))]
    with st.container(key="adc-nav"):
        cols = st.columns(len(pages))
        for col, (key, name, sub) in zip(cols, pages):
            with col:
                # subtitle is rendered by CSS ::after (two-line pill like index.html);
                # a "\n" in a Streamlit button label collapses to one truncated line
                if st.button(name, key=f"nav_{key}", use_container_width=True,
                             help=f"{name} — {sub}",
                             type="primary" if page == key else "secondary"):
                    _backup_widgets()
                    st.session_state["page"] = key
                    st.rerun()


# --------------------------------------------------------------------------
# Case page
# --------------------------------------------------------------------------
def render_case():
    providers = configured_providers()
    if not any(providers.values()):
        st.markdown('<div class="adc-alert bad"><div><b>No model key found.</b><br>'
                    '<span class="adc-mute">Add GROQ_API_KEY or the DeepSeek settings to your '
                    '.env file, then restart.</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="adc-hero"><div class="tag">THE COURT IS IN SESSION</div>'
                '<h1>Put any question <em>on trial.</em></h1>'
                '<p>Two advocates argue. Every claim must trace to verified evidence. '
                'A judge scores the case.</p></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="adc-lbl">The motion</div>', unsafe_allow_html=True)
        st.text_area("Your question", key="question_text", max_chars=1500, height=110,
                     label_visibility="collapsed",
                     placeholder="Ask anything: a definition, a comparison, or a decision, "
                                 "e.g. 'AI vs SE' or 'Should universities allow AI tools in assignments?'")
        with st.container(key="adc-examples"):
            # column widths follow chip text length so full questions fit without truncation
            cols = st.columns([1.15, 0.55, 1.45, 1.4])
            for col, example in zip(cols, EXAMPLES):
                with col:
                    if st.button(example, key=f"ex_{example}", use_container_width=True):
                        st.session_state["question_text"] = example
                        st.rerun()
        st.markdown(f'<div class="adc-mono adc-mute" style="text-align:right;font-size:11px">'
                    f'{len(st.session_state["question_text"])} / 1500</div>', unsafe_allow_html=True)
        if st.session_state.get("ask_warning"):
            st.warning(st.session_state["ask_warning"])

    engine, depth, context = st.columns(3)
    with engine:
        with st.container(border=True):
            st.markdown('<div class="adc-lbl">Engine</div>', unsafe_allow_html=True)
            st.caption("Model provider")
            provider_options = ["Default"] + [p.title() for p, ok in providers.items() if ok]
            if st.session_state["provider_label"] not in provider_options:
                st.session_state["provider_label"] = "Default"
            segmented("Model provider", provider_options, "provider_label")
            st.caption("Language")
            segmented("Language", ["English", "Roman Urdu"], "language")
            st.caption("Response mode")
            segmented("Response mode", ["Auto", "Direct", "Research", "Debate"], "mode_label")
    with depth:
        with st.container(border=True):
            st.markdown('<div class="adc-lbl">Depth</div>', unsafe_allow_html=True)
            st.slider("Debate rounds · 1 opens, later rounds rebut, last closes",
                      1, 4, key="rounds",
                      help="Round 1 = openings. Later rounds = rebuttals. The last round is the closing.")
            st.slider("Research sources", 3, 12, key="max_sources")
            rounds = int(st.session_state["rounds"])
            st.markdown(f'<div class="adc-mono" style="color:var(--brass);font-size:12.5px">'
                        f'≈ {6 + 2 * rounds} to {10 + 2 * rounds} model calls for a full debate</div>',
                        unsafe_allow_html=True)
    with context:
        with st.container(border=True):
            st.markdown('<div class="adc-lbl">Context</div>', unsafe_allow_html=True)
            st.text_input("Country or region", key="region", placeholder="e.g. Pakistan")
            with st.expander("Add details about you"):
                st.text_area("About you", key="about_user", max_chars=500, height=90,
                             label_visibility="collapsed",
                             placeholder="Background, goals, constraints. Used only for personal decisions.")
            toggle = st.toggle if hasattr(st, "toggle") else st.checkbox
            toggle("Follow-up research for unverified claims", key="allow_followup")
            toggle("Advocates answer fact-check corrections", key="allow_corrections",
                   help="Runs only if a claim was contradicted or a statistic is unverified.")

    _, centre, _ = st.columns([1, 2, 1])
    with centre:
        asked = st.button("⚖ Ask the court", key="ask_court", type="primary", use_container_width=True)
    st.markdown('<div class="adc-mute" style="text-align:center;font-size:13px">A full debate makes many '
                'model calls. Simple questions use one or two.</div>', unsafe_allow_html=True)
    if asked:
        if not any(providers.values()):
            st.session_state["ask_warning"] = ("No model key found. Add GROQ_API_KEY or the "
                                              "DeepSeek settings to your .env file, then restart.")
            st.rerun()
        if not st.session_state["question_text"].strip():
            st.session_state["ask_warning"] = "Enter a question first."
            st.rerun()
        st.session_state["ask_warning"] = ""
        start_run()

    st.markdown('<div class="adc-lbl" style="text-align:center;margin-top:26px">The bench · tap an agent</div>',
                unsafe_allow_html=True)
    cols = st.columns(len(AGENTS))
    for col, (name, icon, cls, short, _long) in zip(cols, AGENTS):
        with col:
            if st.button(f"{icon} {name}", key=f"agent_{name}", use_container_width=True,
                         help=short):
                st.session_state["selected_agent"] = (
                    None if st.session_state["selected_agent"] == name else name)
                st.rerun()
            st.markdown(f'<div class="adc-mute" style="text-align:center;font-size:11.5px">'
                        f'{esc(short)}</div>', unsafe_allow_html=True)
    selected = st.session_state.get("selected_agent")
    if selected:
        for name, icon, cls, short, long in AGENTS:
            if name == selected:
                with st.expander(f"{icon} {name} — how it works", expanded=True):
                    st.write(short)
                    st.write(long)


# --------------------------------------------------------------------------
# Live court + pipeline run (backend wiring unchanged)
# --------------------------------------------------------------------------
_DEBATE_STAGES = [("clerk", "Clerk", "▤"), ("researcher", "Researcher", "⌕"),
                  ("advocate_a", "Advocate A", "A"), ("advocate_b", "Advocate B", "B"),
                  ("fact_checker", "Fact checker", "⛨"), ("rebuttal", "Rebuttal", "⇄"),
                  ("judge", "Judge", "⚖")]
_DIRECT_STAGES = [("clerk", "Clerk", "▤"), ("researcher", "Researcher", "⌕"),
                  ("writer", "Writer", "✎")]


def _set_stage(key, status):
    for stage in st.session_state["stages"]:
        if stage["key"] == key:
            stage["status"] = status


def _feed(title, message, kind="ok"):
    st.session_state["feed"] = [[title, message, kind]] + st.session_state["feed"]


def start_run():
    mode_label = st.session_state["mode_label"]
    direct = mode_label in ("Direct", "Research")
    stages = _DIRECT_STAGES if direct else _DEBATE_STAGES
    st.session_state["stages"] = [{"key": k, "name": n, "icon": i,
                                   "status": "run" if idx == 0 else "wait"}
                                  for idx, (k, n, i) in enumerate(stages)]
    st.session_state.update({"feed": [], "result": None, "partial_result": None,
                             "run_status": "running", "run_error": "",
                             "pending_run": True, "page": "live",
                             "show_full_ruling": False, "selected_evidence": None})
    st.rerun()


def live_html():
    stages = st.session_state.get("stages") or []
    if not stages:
        return ('<div class="adc-empty"><b>The court is not in session yet</b>'
                'Ask a question on the Case tab and watch the agents work here.</div>')
    done = sum(1 for s in stages if s["status"] == "done")
    pct = int(100 * done / max(1, len(stages)))
    status_label = {"wait": "waiting", "run": "working…", "done": "done", "fail": "failed"}
    node_parts = []
    for s in stages:
        icon = "✓" if s["status"] == "done" else "✕" if s["status"] == "fail" else esc(s["icon"])
        node_parts.append(
            f'<div class="adc-node {esc(s["status"])}"><i>{icon}</i>'
            f'<div><b>{esc(s["name"])}</b><br>'
            f'<span class="adc-mono" style="font-size:10.5px">'
            f'{esc(status_label.get(s["status"], s["status"]))}</span></div></div>')
    nodes = "".join(node_parts)
    feed = "".join(f'<li class="{esc(kind)}"><b>{esc(title)}</b><span>{esc(msg)}</span></li>'
                   for title, msg, kind in st.session_state.get("feed", []))
    return (f'<div class="adc-card"><div class="adc-lbl">Court timeline</div>'
            f'<div class="adc-rail">{nodes}</div>'
            f'<div class="adc-progress"><i style="width:{pct}%"></i></div></div>'
            f'<div class="adc-card"><div class="adc-lbl">Event feed</div>'
            f'<ul class="adc-feed">{feed or "<li><span>Waiting to start…</span></li>"}</ul></div>')


def render_live():
    result, partial = st.session_state.get("result"), st.session_state.get("partial_result")
    if partial and not result:
        st.markdown('<div class="adc-alert warn"><div><b>Completed work before the error.</b><br>'
                    '<span class="adc-mute">Debate, evidence and sources in the other tabs are partial.</span>'
                    '</div></div>', unsafe_allow_html=True)
        download_button(partial, "download_partial_live", partial=True)
    if st.session_state.get("run_error"):
        st.error(st.session_state["run_error"])
    placeholder = st.empty()
    placeholder.markdown(live_html(), unsafe_allow_html=True)
    if st.session_state.get("pending_run"):
        run_pipeline(placeholder)
        placeholder.markdown(live_html(), unsafe_allow_html=True)
        result, partial = st.session_state.get("result"), st.session_state.get("partial_result")
        if st.session_state.get("run_error"):
            st.error(st.session_state["run_error"])
    status = st.session_state.get("run_status")
    if status == "done" and result:
        direct = is_direct(result)
        st.markdown(f'<div class="adc-card"><b style="font-family:Fraunces,serif;font-size:19px">'
                    f'{"✓ The answer is ready" if direct else "✓ The court has ruled"}</b></div>',
                    unsafe_allow_html=True)
        if st.button("Read answer →" if direct else "Open ruling →", key="live_to_ruling",
                     type="primary"):
            go("ruling")
    elif status == "error":
        st.markdown('<div class="adc-card"><b style="font-family:Fraunces,serif;font-size:19px">'
                    'The run stopped</b><div class="adc-mute">Everything finished so far is kept '
                    'and still readable in the other tabs.</div></div>', unsafe_allow_html=True)
    elif status == "idle":
        if st.button("Ask a question →", key="live_to_case", type="primary"):
            go("case")


def run_pipeline(placeholder):
    """Same initial state, streaming and error handling as the original app."""
    st.session_state["pending_run"] = False
    mode_map = {"Auto": "Auto", "Direct": "Direct answer",
                "Research": "Web research", "Debate": "Full debate"}
    provider_label = st.session_state["provider_label"]
    set_provider_override(None if provider_label == "Default" else provider_label.lower())
    initial = {
        "question": st.session_state["question_text"].strip(),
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
    latest, stage_label = dict(initial), "Clerk: understanding the question"
    reset_usage()
    started = time.time()

    def refresh():
        placeholder.markdown(live_html(), unsafe_allow_html=True)

    try:
        graph = build_court()
        for event in graph.stream(initial, config={"recursion_limit": 60}, stream_mode="updates"):
            for node, update in event.items():
                if isinstance(update, dict):
                    latest.update(update)
                case = latest.get("case", {})
                if node == "clerk":
                    _set_stage("clerk", "done")
                    if case.get("mode") == "debate":
                        _feed("Clerk", f"Debate: {case.get('side_a')} vs {case.get('side_b')}")
                        _set_stage("researcher", "run")
                        stage_label = "Researcher: searching and reading sources"
                    else:
                        _feed("Clerk", f"Direct answer ({case.get('intent') or 'question'}).")
                        # Switch timeline to the direct-answer stages.
                        keep = {s["key"]: s["status"] for s in st.session_state["stages"]}
                        st.session_state["stages"] = [
                            {"key": k, "name": n, "icon": i,
                             "status": keep.get(k, "wait")} for k, n, i in _DIRECT_STAGES]
                        _set_stage("clerk", "done")
                        if case.get("needs_research"):
                            _set_stage("researcher", "run")
                            stage_label = "Researcher: searching and reading sources"
                        else:
                            _set_stage("researcher", "done")
                            _set_stage("writer", "run")
                            stage_label = "Writing the answer"
                    if case.get("routing_note"):
                        _feed("Clerk", case["routing_note"])
                elif node == "researcher":
                    summary = latest.get("research_summary", {})
                    _set_stage("researcher", "done")
                    _feed("Researcher",
                          f"{summary.get('n_sources', 0)} sources ({summary.get('n_full_pages', 0)} "
                          f"full pages) — evidence level {summary.get('evidence_level', 'none')}; "
                          f"{summary.get('evidence_cards', 0)} verified quote cards.")
                    if summary.get("insufficient_criteria"):
                        _feed("Researcher", "Insufficient evidence for some criteria — see Research quality.")
                    if case.get("mode") == "debate":
                        _set_stage("advocate_a", "run"); _set_stage("advocate_b", "run")
                        stage_label = "Advocates: opening claims"
                    else:
                        _set_stage("writer", "run"); stage_label = "Writing the answer"
                elif node == "debate_round":
                    n = latest.get("round_number", 1)
                    _set_stage("advocate_a", "done"); _set_stage("advocate_b", "done")
                    _feed("Advocates", f"Debate round {n} of {latest.get('max_rounds')} completed.")
                    _set_stage("fact_checker", "run")
                    stage_label = "Fact-Checker: verifying claims against sources"
                elif node == "extract_claims":
                    _feed("Fact checker", f"{len(latest.get('claims', []))} claims selected for fact-checking.")
                    _set_stage("fact_checker", "run")
                    stage_label = "Fact-Checker: verifying claims against sources"
                elif node == "fact_checker":
                    _set_stage("fact_checker", "done")
                    _feed("Fact checker", "Fact-check completed.")
                    if int(latest.get("max_rounds", 2)) >= 2 and \
                            int(latest.get("rebuttal_rounds_done", 0)) < int(latest.get("max_rounds", 2)) - 1:
                        _set_stage("rebuttal", "run"); stage_label = "Rebuttal round"
                    else:
                        _set_stage("judge", "run"); stage_label = "Judge: writing the conclusion"
                elif node == "followup_research":
                    _feed("Researcher", "Follow-up research for unverified claims completed.")
                    _set_stage("judge", "run"); stage_label = "Judge: writing the conclusion"
                elif node == "rebuttal_round":
                    _set_stage("rebuttal", "done")
                    _feed("Rebuttal", "Rebuttal round completed (forced engagement + concessions).")
                    _set_stage("fact_checker", "run")
                    stage_label = "Fact-Checker: verifying rebuttal claims"
                elif node == "corrections":
                    _feed("Advocates", "Advocates responded to the fact-check findings.")
                    _set_stage("judge", "run"); stage_label = "Judge: writing the conclusion"
                elif node == "judge":
                    _set_stage("judge", "done")
                    _feed("Judge", "Judge's conclusion completed.")
                elif node == "direct_answer":
                    _set_stage("writer", "done")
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
    for stage in st.session_state["stages"]:
        if stage["status"] == "run":
            stage["status"] = "fail"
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
    left, right = st.columns([5, 1])
    with left:
        st.markdown(
            f'<div class="adc-card" style="margin-bottom:6px">{pill(f"Research quality: {level.title()}", cls)}'
            f'<span class="adc-mute" style="font-size:13.5px"> {summary.get("n_sources", 0)} sources · '
            f'{summary.get("n_full_pages", 0)} full pages · {summary.get("n_high_quality", 0)} '
            f'official/academic/research</span></div>', unsafe_allow_html=True)
    with right:
        if st.button("Details →", key="banner_to_tech", use_container_width=True):
            st.session_state["tech_view"] = "Sources"
            go("tech")
    for note in summary.get("notes", []):
        st.warning(note, icon="⚠️")
    if summary.get("insufficient_criteria"):
        st.error("Insufficient evidence for criteria: "
                 + ", ".join(str(c) for c in summary["insufficient_criteria"])
                 + ". Arguments for these criteria are not invented.", icon="🚫")


def empty_state(title, text, button_label="Ask a question →", page="case", key="empty_btn"):
    st.markdown(f'<div class="adc-card adc-empty"><b>{esc(title)}</b>{esc(text)}</div>',
                unsafe_allow_html=True)
    if st.button(button_label, key=key, type="primary"):
        go(page)


def bar_html(side, score):
    try:
        value = float(score)
    except (TypeError, ValueError):
        value = 0.0
    width = max(0.0, min(100.0, value * 10))
    return (f'<div class="adc-bar {side}"><em>{esc(score if score is not None else "–")}</em>'
            f'<span class="track"><i class="fill" style="width:{width:.0f}%"></i></span></div>')


# --------------------------------------------------------------------------
# Ruling / Answer page
# --------------------------------------------------------------------------
def scales_svg(winner, margin):
    try:
        tilt = max(-9.0, min(9.0, float(margin or 0) * 6))
    except (TypeError, ValueError):
        tilt = 0.0
    if winner == "A":
        tilt = -abs(tilt) if tilt else -6
    elif winner == "B":
        tilt = abs(tilt) if tilt else 6
    else:
        tilt = 0
    return f"""
<svg viewBox="0 0 240 140" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round"
 style="width:100%;max-width:230px;height:auto;color:var(--text)" role="img" aria-label="Scales of justice">
 <path d="M120 30V122M80 126H160"/>
 <g transform="rotate({tilt:.1f} 120 30)"><path d="M20 30H220"/>
  <circle cx="120" cy="30" r="6" fill="var(--brass)" stroke="none"/>
  <g transform="rotate({-tilt:.1f} 20 30)"><path d="M20 30L2 78M20 30L38 78" stroke-width="1.5" stroke="var(--a)"/>
   <path d="M0 78H40Q20 104 0 78Z" fill="var(--a)" stroke="none"/></g>
  <g transform="rotate({-tilt:.1f} 220 30)"><path d="M220 30L202 78M220 30L238 78" stroke-width="1.5" stroke="var(--b)"/>
   <path d="M200 78H240Q220 104 200 78Z" fill="var(--b)" stroke="none"/></g></g></svg>"""


def render_ruling():
    result = current_result()
    if not result:
        empty_state("No ruling yet", "Ask a question and the Judge's verdict will appear here.",
                    key="ruling_empty")
        return
    case = result.get("case") or {}
    if is_direct(result):
        render_direct(result, case)
        return
    judgment = result.get("judgment") or {}
    if not judgment or not result.get("final"):
        st.markdown('<div class="adc-card adc-empty"><b>No verdict yet</b>'
                    'The run stopped before the Judge. Debate, evidence and sources are still '
                    'available in their tabs.</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        with cols[0]:
            if st.button("View debate", key="noview_debate", use_container_width=True):
                go("debate")
        with cols[1]:
            download_button(result, "download_partial_ruling", partial=True)
        return

    winner = judgment.get("winner") or result.get("verdict", "")
    side_a, side_b = case.get("side_a", "Side A"), case.get("side_b", "Side B")
    headline = judgment.get("headline") or {
        "A": f"{side_a} edges it", "B": f"{side_b} edges it",
        "draw": "A draw — the margin is below the threshold"}.get(winner, "The Judge's ruling")
    summary = judgment.get("summary") or judgment.get("direct_answer", "")
    left, right = st.columns([1, 3])
    with left:
        st.markdown(f'<div class="adc-card adc-frame" style="text-align:center">'
                    f'{scales_svg(winner, judgment.get("margin"))}</div>', unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown(f'<div class="adc-lbl">The judge\'s ruling</div>'
                        f'<h2 class="adc-verdict-h">{esc(headline)}</h2>'
                        f'<div class="adc-mute">{esc(summary)}</div>', unsafe_allow_html=True)
            cols = st.columns(2)
            with cols[0]:
                if st.button("▤ Read full ruling", key="toggle_full_ruling", use_container_width=True):
                    st.session_state["show_full_ruling"] = not st.session_state["show_full_ruling"]
                    st.rerun()
            with cols[1]:
                download_button(result, "download_ruling")
    if st.session_state.get("show_full_ruling"):
        with st.expander("Full ruling", expanded=True):
            if judgment.get("key_deciding_claims"):
                st.markdown("**Key deciding claims:** " + " ".join(
                    f'<span class="adc-cid {"sa" if str(c).startswith("A") else "sb"}">{esc(c)}</span>'
                    for c in judgment["key_deciding_claims"]), unsafe_allow_html=True)
            st.markdown(result.get("final", ""))
            if judgment.get("what_would_change_the_verdict"):
                st.markdown("**What would change this verdict:**\n"
                            + "\n".join(f"- {x}" for x in judgment["what_would_change_the_verdict"]))
            if judgment.get("limitations"):
                st.markdown("**Limitations:**\n"
                            + "\n".join(f"- {x}" for x in judgment["limitations"]))

    checks = result.get("checks", [])
    supported = sum(1 for c in checks if c.get("status") in {"supported", "partly_supported",
                                                              "partially_supported"})
    verdict_label = {"A": "Side A", "B": "Side B", "draw": "Draw",
                     "balanced": "Depends", "neither": "Neither"}.get(winner, "–")
    verdict_sub = {"A": side_a, "B": side_b}.get(winner, "margin below threshold" if winner == "draw" else "")
    tiles = [("Verdict", verdict_label, verdict_sub, "sa" if winner == "A" else "sb" if winner == "B" else ""),
             ("Confidence", str(judgment.get("confidence", "–")).title(),
              f"margin {judgment.get('margin', '–')}", ""),
             ("Conclusion", "Evidence-backed" if result.get("conclusion_mode") == "evidence_backed"
              else "Provisional", "not provisional" if result.get("conclusion_mode") == "evidence_backed"
              else "treat with care", ""),
             ("Claims supported", f"{supported}/{len(checks)}", "fact-checked", "")]
    cols = st.columns(4)
    for col, (label, value, sub, cls) in zip(cols, tiles):
        with col:
            st.markdown(f'<div class="adc-tile {cls}"><div class="adc-lbl">{esc(label)}</div>'
                        f'<b>{esc(value)}</b><span class="adc-mute" style="font-size:12.5px">'
                        f'{esc(sub)}</span></div>', unsafe_allow_html=True)
    st.write("")

    with st.expander("Clerk's case definition"):
        st.write(f"**Intent:** {case.get('intent', 'debate')}")
        st.write(f"**Question type:** {case.get('question_type', '-')}")
        st.write(f"**Side A:** {side_a}")
        st.write(f"**Side B:** {side_b}")
        for crit in case.get("criteria_detail", []):
            st.write(f"- {crit.get('id')} {crit.get('name')} (weight {crit.get('weight')})")
        if case.get("region"):
            st.write(f"**Region:** {case['region']}")
        for query in case.get("research_queries", []):
            st.write(f"• {query}")

    detail = case.get("criteria_detail") or []
    scores = {r.get("criterion"): r for r in judgment.get("criterion_scores", [])}
    totals = judgment.get("weighted_totals") or {}
    if detail:
        rows = []
        for crit in detail:
            row = scores.get(crit.get("id"), {})
            try:
                weight_pct = f"{float(crit.get('weight', 0)) * 100:.0f}%"
            except (TypeError, ValueError):
                weight_pct = str(crit.get("weight", ""))
            rows.append(
                f'<div class="adc-crit"><details><summary><b>{esc(crit.get("name"))}</b> '
                f'<span class="adc-mono adc-mute" style="font-size:11px">weight {esc(weight_pct)}</span>'
                f'</summary>{bar_html("sa", row.get("score_a"))}{bar_html("sb", row.get("score_b"))}'
                f'<div class="adc-just"><div class="sa">{esc(row.get("justification_a", ""))}</div>'
                f'<div class="sb">{esc(row.get("justification_b", ""))}</div></div></details></div>')
        st.markdown(
            f'<div class="adc-card"><div class="adc-lbl">Scorecard</div>'
            f'<div class="adc-mute" style="font-size:13px;margin:4px 0 6px">Tap a row for the '
            f'judge\'s reasoning. Totals are computed in code. '
            f'<span class="adc-mono"><span style="color:var(--a)">A {esc(totals.get("A", "–"))}</span> · '
            f'<span style="color:var(--b)">B {esc(totals.get("B", "–"))}</span></span></div>'
            + "".join(rows) + "</div>", unsafe_allow_html=True)

    quality = judgment.get("debate_quality") or {}
    if quality:
        labels = [("answered_strongest_point", "Answered strongest point"),
                  ("conceded_fairly", "Conceded fairly"),
                  ("fact_inference_separation", "Separated fact and inference"),
                  ("honest_missing_evidence", "Honest about missing evidence")]
        body = "".join(
            f'<div style="margin:10px 0"><div class="adc-mute" style="font-size:12.5px">{esc(label)}</div>'
            f'{bar_html("sa", (quality.get("A") or {}).get(key))}'
            f'{bar_html("sb", (quality.get("B") or {}).get(key))}</div>' for key, label in labels)
        st.markdown(f'<div class="adc-card"><details><summary style="color:var(--brass);cursor:pointer">'
                    f'Debate quality, per side</summary>{body}</details></div>', unsafe_allow_html=True)
    research_banner(result)


def render_direct(result, case):
    if result.get("sources"):
        caption = "Direct answer using retrieved sources. The debate and fact-check stages were not needed."
    elif case.get("needs_research"):
        caption = "Research was requested but no readable sources were retrieved; answered from general knowledge."
    else:
        caption = "Direct answer from general knowledge — no web research needed."
    with st.container(border=True):
        st.markdown(f'<div class="adc-lbl">Direct answer</div>'
                    f'<h2 class="adc-verdict-h">{esc(result.get("question", "Answer"))}</h2>'
                    f'<div class="adc-mute" style="font-size:13px">{esc(caption)}</div>',
                    unsafe_allow_html=True)
        if case.get("routing_note"):
            st.caption(case["routing_note"])
        st.markdown(result.get("final", ""))
        cols = st.columns(3)
        with cols[0]:
            if st.button("🧾 Evidence Ledger", key="direct_to_evidence", use_container_width=True):
                go("evidence")
        with cols[1]:
            if st.button("📚 Sources", key="direct_to_tech", use_container_width=True):
                st.session_state["tech_view"] = "Sources"
                go("tech")
        with cols[2]:
            download_button(result, "download_direct")
    research_banner(result)


# --------------------------------------------------------------------------
# Debate page
# --------------------------------------------------------------------------
def claim_html(claim, side, ledger):
    cls = "sa" if side == "A" else "sb"
    weak = pill("weak link", "warn") if claim.get("weak_link") else ""
    why = ""
    if claim.get("reasoning") or claim.get("depends_on"):
        dep = (f'<br><span class="adc-mono" style="color:var(--brass);font-size:12px">'
               f'depends on {esc(", ".join(claim.get("depends_on") or []))}</span>'
               if claim.get("depends_on") else "")
        why = (f'<details><summary>Why</summary><div class="adc-mute" style="font-size:13px">'
               f'{esc(claim.get("reasoning", ""))}{dep}</div></details>')
    return (f'<div class="adc-claim"><span class="adc-cid {cls}">{esc(claim.get("claim_id", ""))}</span> '
            f'{pill(claim.get("type", ""))}{weak}'
            f'<p style="margin:7px 0">{esc(claim.get("statement") or claim.get("text", ""))}</p>'
            f'<div>{chips_html(claim.get("evidence_ids") or claim.get("sources") or [], ledger)}</div>'
            f'{why}</div>')


def side_panel(side, name, inner_html):
    cls = "sa" if side == "A" else "sb"
    st.markdown(f'<div class="adc-side {cls}"><header><i>{side}</i><b>{esc(name)}</b></header>'
                f'{inner_html}</div>', unsafe_allow_html=True)


def render_debate():
    result = current_result()
    if not result or not result.get("transcript"):
        empty_state("No debate yet", "Run a full debate and both sides will appear here.",
                    key="debate_empty")
        return
    case = result.get("case") or {}
    side_a, side_b = case.get("side_a", "Advocate A"), case.get("side_b", "Advocate B")
    ledger = result.get("evidence_ledger") or {}
    view = segmented("Debate view", ["Opening", "Rebuttal", "Closing"], "debate_view")
    notes = {"Opening": "Round 1 · each side files claims",
             "Rebuttal": "Each attack names a real opponent claim",
             "Closing": "Final statements"}
    st.markdown(f'<div class="adc-mute" style="font-size:13px;margin:4px 0 12px">{esc(notes[view])}</div>',
                unsafe_allow_html=True)
    transcript = result.get("transcript", [])
    left, right = st.columns(2)

    if view == "Opening":
        entry = next((e for e in transcript if e.get("stage") == "opening"), transcript[0])
        for col, side, name, key, notes_key, fig_key in (
                (left, "A", side_a, "claims_a", "no_evidence_a", "figures_unsupported_a"),
                (right, "B", side_b, "claims_b", "no_evidence_b", "figures_unsupported_b")):
            with col:
                claims = entry.get(key) or []
                inner = "".join(claim_html(c, side, ledger) for c in claims) or \
                    '<div class="adc-claim adc-mute">Insufficient evidence: no validated claims.</div>'
                if entry.get(notes_key):
                    inner += (f'<div class="adc-claim adc-mute" style="font-size:13px">'
                              f'No evidence found for: {esc("; ".join(entry[notes_key]))}</div>')
                side_panel(side, name, inner)
                if entry.get(fig_key):
                    st.warning("Figures with no support in any retrieved source: "
                               + ", ".join(entry[fig_key]), icon="🔎")
    elif view == "Rebuttal":
        rebuttals = result.get("rebuttals") or []
        concessions = result.get("concessions") or {}
        if not rebuttals:
            st.info("No rebuttal round in this run. Use 2 or more debate rounds for rebuttals.")
        for col, side, name in ((left, "A", side_a), (right, "B", side_b)):
            with col:
                rows = [r for r in rebuttals if r.get("side") == side]
                opp = "sb" if side == "A" else "sa"
                inner = "".join(
                    f'<div class="adc-claim"><span class="adc-mono" style="color:var(--brass);'
                    f'font-size:12px">attacks</span> <span class="adc-cid {opp}">'
                    f'{esc(r.get("target_claim_id", ""))}</span> {pill(r.get("attack_type", ""))}'
                    f'<p style="margin:7px 0">{esc(r.get("argument", ""))}</p>'
                    f'<div>{chips_html(r.get("evidence_ids") or [], ledger)}</div></div>'
                    for r in rows) or '<div class="adc-claim adc-mute">No validated rebuttals.</div>'
                conc = concessions.get(side) or []
                inner += (f'<div class="adc-claim"><details><summary>Concessions ({len(conc)})</summary>'
                          f'<ul style="font-size:13.5px">' +
                          "".join(f"<li>{esc(c)}</li>" for c in conc) +
                          "</ul></details></div>")
                side_panel(side, name, inner)
    else:
        closing = [e for e in transcript if e.get("stage") in ("closing", "corrections")]
        if not closing:
            st.info("No closing statements in this run. The rebuttal and ruling tabs carry the outcome.")
        for entry in closing:
            st.markdown(f'<div class="adc-lbl">Round {esc(entry.get("round"))} · '
                        f'{esc(str(entry.get("stage", "")).title())}</div>', unsafe_allow_html=True)
            c_left, c_right = st.columns(2)
            for col, side, name, key, conc_key in (
                    (c_left, "A", side_a, "advocate_a", "concessions_a"),
                    (c_right, "B", side_b, "advocate_b", "concessions_b")):
                with col:
                    with st.container(border=True):
                        st.markdown(f'<span class="adc-cid {"sa" if side == "A" else "sb"}">{side}</span> '
                                    f'<b>{esc(name)}</b>', unsafe_allow_html=True)
                        st.markdown(entry.get(key, "") or "*No closing statement.*")
                        if entry.get(conc_key):
                            st.caption("Conceded: " + "; ".join(entry[conc_key]))


# --------------------------------------------------------------------------
# Fact checks page
# --------------------------------------------------------------------------
_STATUS = {
    "supported": ("Supported", "ok", "✓"),
    "partly_supported": ("Partly supported", "warn", "!"),
    "partially_supported": ("Partly supported", "warn", "!"),
    "unsupported": ("Unsupported", "grey", "•"),
    "insufficient_evidence": ("Unverified", "grey", "•"),
    "contradicted": ("Contradicted", "bad", "✕"),
}
_FILTERS = {"All": None, "Supported": {"supported"},
            "Partly": {"partly_supported", "partially_supported"},
            "Unverified": {"unsupported", "insufficient_evidence"},
            "Contradicted": {"contradicted"}}


def render_checks():
    result = current_result()
    checks = (result or {}).get("checks") or []
    if not checks:
        empty_state("No fact checks yet",
                    "Run a full debate and every checked claim will appear here.",
                    key="checks_empty")
        return
    options = [f"{name} · {len(checks) if wanted is None else sum(1 for c in checks if c.get('status') in wanted)}"
               for name, wanted in _FILTERS.items()]
    # Keep the stored filter name stable while labels carry counts.
    current = st.session_state["check_filter"]
    if current not in _FILTERS:
        current = st.session_state["check_filter"] = "All"
    # segmented() persists by label; map through a dedicated key:
    st.session_state.setdefault("check_filter_label", options[list(_FILTERS).index(current)])
    if st.session_state["check_filter_label"] not in options:
        st.session_state["check_filter_label"] = options[0]
    chosen = segmented("Fact-check filter", options, "check_filter_label")
    filter_name = chosen.split(" · ")[0]
    st.session_state["check_filter"] = filter_name
    with st.expander("ⓘ What does unverified mean?"):
        st.write("The sources did not settle the claim. It does not mean the claim is false. "
                 "Only selected claims were checked.")
    wanted = _FILTERS[filter_name]
    shown = [c for c in checks if wanted is None or c.get("status") in wanted]
    if not shown:
        st.markdown('<div class="adc-card adc-empty"><b>Nothing here</b>'
                    'No claims match this filter.</div>', unsafe_allow_html=True)
        return
    ledger = result.get("evidence_ledger") or {}
    for check in shown:
        label_text, cls, icon = _STATUS.get(check.get("status"), ("Unresolved", "grey", "•"))
        side = check.get("side", "?")
        side_cls = "sa" if side == "A" else "sb" if side == "B" else "brass"
        badges = "".join([
            pill(check.get("relevance", "")) if check.get("relevance") else "",
            pill(check.get("credibility", "")) if check.get("credibility") else "",
            pill(f"confidence {check.get('confidence')}") if check.get("confidence") else "",
            pill("stale evidence", "warn") if check.get("stale") else "",
            pill("weak link", "warn") if check.get("weak_link") else "",
        ])
        quote = (f'<div class="adc-quote">{esc(check.get("quote"))}</div>'
                 if check.get("quote_match") and check.get("quote")
                 else '<div class="adc-mute" style="font-size:13px">No validated supporting or '
                      'contradicting quotation was found.</div>')
        source_line = ""
        if check.get("source_id"):
            card = ledger.get(check["source_id"]) or {}
            source_line = (f'<div class="adc-mute" style="font-size:13px;margin-top:6px">Source: '
                           f'{chips_html([check["source_id"]], ledger)} '
                           f'{esc(card.get("publisher") or check.get("source_title", ""))}</div>')
        extra = ""
        if check.get("unsupported_statistic"):
            extra += '<div style="color:var(--warn);font-size:13px;margin-top:6px">🔎 This statistic is not established by the retrieved sources.</div>'
        if check.get("followup_query"):
            extra += f'<div class="adc-mute" style="font-size:13px">Follow-up search: {esc(check["followup_query"])}</div>'
        if check.get("reused"):
            extra += '<div class="adc-mute" style="font-size:13px">Result reused: no new relevant evidence appeared.</div>'
        st.markdown(
            f'<div class="adc-card" style="padding:16px 18px"><details>'
            f'<summary><span style="color:var(--{cls});font-weight:700">{icon}</span> '
            f'<span class="adc-cid {side_cls}">{esc(check.get("claim_id", "?"))}</span> '
            f'{esc(check.get("claim", ""))} {pill(label_text, cls)}</summary>'
            f'<div style="margin-top:10px">{badges}{quote}{source_line}'
            f'<p style="margin-top:10px">{esc(check.get("explanation", ""))}</p>{extra}</div>'
            f'</details></div>', unsafe_allow_html=True)
        if check.get("searched_sources"):
            with st.expander(f"Passages examined for {check.get('claim_id', 'claim')}"):
                for source in check["searched_sources"]:
                    url = safe_url(source.get("url"))
                    st.markdown(f"[{source.get('id')}]({url})" if url else str(source.get("id")))
                    st.text(source.get("excerpts", ""))


# --------------------------------------------------------------------------
# Evidence page
# --------------------------------------------------------------------------
def render_evidence():
    result = current_result()
    ledger = (result or {}).get("evidence_ledger") or {}
    case = (result or {}).get("case") or {}
    criteria = case.get("criteria_detail") or []
    crit_names = {c.get("id"): c.get("name") for c in criteria}
    cols = st.columns(2)
    with cols[0]:
        side_filter = segmented("Evidence side", ["All sides", "Side A", "Side B"], "evidence_side")
    with cols[1]:
        crit_options = ["All criteria"] + [str(c.get("id")) for c in criteria]
        if st.session_state["evidence_criterion"] not in crit_options:
            st.session_state["evidence_criterion"] = "All criteria"
        crit_filter = segmented("Evidence criterion", crit_options, "evidence_criterion")
    if not ledger:
        st.markdown('<div class="adc-card adc-empty"><b>No verified evidence cards</b>'
                    'Insufficient evidence was retrieved; no citations are invented to fill the gap.</div>',
                    unsafe_allow_html=True)
        return
    wanted_side = {"All sides": None, "Side A": "A", "Side B": "B"}[side_filter]
    cards = [card for card in ledger.values()
             if (wanted_side is None or card.get("side_relevance") in (wanted_side, "both"))
             and (crit_filter == "All criteria" or card.get("criterion") == crit_filter)]
    selected = st.session_state.get("selected_evidence")
    if selected and selected in ledger:
        card = ledger[selected]
        with st.expander(f"[{selected}] {card.get('title') or card.get('url', '')}", expanded=True):
            st.markdown(pill("✓ quote verified in page text", "ok")
                        + pill(card.get("credibility", ""))
                        + pill(card.get("source_type", "")), unsafe_allow_html=True)
            st.markdown(f'<div class="adc-quote">{esc(card.get("quote", ""))}</div>',
                        unsafe_allow_html=True)
            st.table([{"Field": "Publisher", "Value": card.get("publisher", "")},
                      {"Field": "Date", "Value": card.get("date") or "unknown"},
                      {"Field": "Criterion",
                       "Value": f"{card.get('criterion', '')} · {crit_names.get(card.get('criterion'), '')}"},
                      {"Field": "Relevant to",
                       "Value": {"A": "Side A", "B": "Side B"}.get(card.get("side_relevance"), "Both sides")}])
            url = safe_url(card.get("url"))
            if url:
                st.markdown(f"[Open source]({url})")
    if not cards:
        st.markdown('<div class="adc-card adc-empty"><b>No verified evidence cards</b>'
                    'Insufficient evidence for this filter. No citations are invented.</div>',
                    unsafe_allow_html=True)
        return
    cred_cls = {"primary": "ok", "reputable": "ok", "secondary": "warn", "weak": "bad"}
    for start in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, card in zip(cols, cards[start:start + 3]):
            with col:
                side = card.get("side_relevance", "both")
                side_pill = pill("both sides" if side == "both" else f"Side {side}",
                                 "sa" if side == "A" else "sb" if side == "B" else "")
                with st.container(border=True):
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;align-items:center">'
                        f'<span class="adc-mono" style="color:var(--brass);font-weight:700">'
                        f'[{esc(card.get("id", ""))}]</span>'
                        f'{pill(card.get("credibility", ""), cred_cls.get(card.get("credibility"), "grey"))}</div>'
                        f'<h3 style="font-family:Instrument Sans,sans-serif;font-size:15px;margin:8px 0">'
                        f'{esc(card.get("title") or card.get("url", ""))}</h3>'
                        f'<div class="adc-evquote">{esc(card.get("quote", ""))}</div>'
                        f'<div style="margin-top:10px">{side_pill}{pill(card.get("source_type", ""))}'
                        f'{pill(card.get("criterion", ""))}</div>', unsafe_allow_html=True)
                    if st.button("Open card", key=f"ev_{card.get('id')}", use_container_width=True):
                        st.session_state["selected_evidence"] = (
                            None if selected == card.get("id") else card.get("id"))
                        st.rerun()


# --------------------------------------------------------------------------
# Under the hood page
# --------------------------------------------------------------------------
def render_tech():
    result = current_result()
    view = segmented("Under the hood view", ["Sources", "Issues", "Run log", "Usage"], "tech_view")
    if not result:
        empty_state("Nothing under the hood yet",
                    "Run a case and its sources, issues, run log and usage will appear here.",
                    key="tech_empty")
        return
    if view == "Sources":
        research_banner(result)
        sources = result.get("sources") or []
        if not sources:
            st.info("No readable web sources were retrieved.")
        for source in sources:
            tier = str(source.get("quality_tier", "other")).replace("_", " ")
            with st.expander(f"{source.get('id', 'S')} — {source.get('title') or source.get('url', 'Untitled')} [{tier}]"):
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
            st.markdown('<div class="adc-card adc-empty"><b>No retrieval issues</b>'
                        'Every search and page fetch worked.</div>', unsafe_allow_html=True)
        for kind in sorted({e.get("kind", "error") for e in errors}):
            items = [e for e in errors if e.get("kind", "error") == kind]
            urls = "".join(f'<div class="adc-mono adc-mute" style="font-size:12px">'
                           f'{esc(e.get("url") or e.get("query") or "")}</div>' for e in items[:8])
            st.markdown(f'<div class="adc-card">{pill(str(kind).replace("_", " "), "bad")} '
                        f'<b>×{len(items)}</b><p class="adc-mute" style="margin:8px 0">'
                        f'{esc(ERROR_HELP.get(kind, ""))}</p>{urls}</div>', unsafe_allow_html=True)
        if errors:
            st.caption("Search engine failures do not mean no evidence exists.")
    elif view == "Run log":
        rows = result.get("run_log") or (result.get("usage") or {}).get("run_log") or []
        if not rows:
            st.info("No LLM calls were logged for this run.")
        else:
            st.table([{"Agent": r.get("agent"), "Provider": r.get("provider"),
                       "Model": r.get("model"),
                       "Tokens": (r.get("prompt_tokens", 0) or 0) + (r.get("completion_tokens", 0) or 0),
                       "Seconds": r.get("latency_seconds"), "Retries": r.get("retries"),
                       "Finish": r.get("finish_reason") or r.get("error_kind")} for r in rows])
    else:
        usage = result.get("usage") or {}
        if not usage:
            st.info("No usage data for this run.")
        else:
            tiles = [("Model calls", usage.get("llm_calls", 0)),
                     ("Attempts", usage.get("attempts", 0)),
                     ("Tokens", f"{usage.get('total_tokens', 0):,}"
                      if isinstance(usage.get("total_tokens"), int) else usage.get("total_tokens", 0)),
                     ("Total time", f"{result.get('elapsed_seconds', '–')} s")]
            cols = st.columns(4)
            for col, (label, value) in zip(cols, tiles):
                with col:
                    st.markdown(f'<div class="adc-tile"><div class="adc-lbl">{esc(label)}</div>'
                                f'<b>{esc(value)}</b></div>', unsafe_allow_html=True)
            st.caption(f"Retries: {usage.get('retries', 0)} | failed attempts: "
                       f"{usage.get('failed_attempts', 0)} | by provider: {usage.get('by_provider')} | "
                       f"by agent: {usage.get('calls_by_agent')}")
            st.caption("Token counts are reported by the provider and may be missing for some endpoints.")
    st.write("")
    download_button(result, f"download_tech_{view}",
                    partial=bool(st.session_state.get("partial_result")
                                 and not st.session_state.get("result")))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    _restore_widgets()
    inject_css()
    render_header()
    render_nav()
    page = st.session_state["page"]
    if page == "case":
        render_case()
    elif page == "live":
        render_live()
    elif page == "ruling":
        render_ruling()
    elif page == "debate":
        render_debate()
    elif page == "checks":
        render_checks()
    elif page == "evidence":
        render_evidence()
    else:
        render_tech()
    _backup_widgets()


main()
