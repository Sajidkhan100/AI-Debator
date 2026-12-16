"""Central, editable settings for AI Debate Court.

Values can be overridden in .env (see .env.example).  API keys never live here.
Model names are configurable: GROQ_MODEL defaults to openai/gpt-oss-120b and
DEEPSEEK_MODEL defaults to deepseek-chat (both read in llm.py).
"""
from __future__ import annotations

import os

# --- Evidence / research caps (guard against call explosion) ---------------
MAX_SEARCH_QUERIES = int(os.getenv("MAX_SEARCH_QUERIES", "14"))
MAX_EVIDENCE_CARDS = int(os.getenv("MAX_EVIDENCE_CARDS", "40"))
MAX_CARDS_PER_DOMAIN_CRITERION = int(os.getenv("MAX_CARDS_PER_DOMAIN_CRITERION", "2"))
MAX_CARDS_PER_SOURCE = int(os.getenv("MAX_CARDS_PER_SOURCE", "2"))
QUOTE_FUZZY_THRESHOLD = float(os.getenv("QUOTE_FUZZY_THRESHOLD", "0.9"))

# --- Fact checker ------------------------------------------------------------
MAX_FACT_CHECK_CLAIMS = int(os.getenv("MAX_FACT_CHECK_CLAIMS", "12"))
# Evidence older than this is flagged stale.  Fast-moving tech topics use the
# default; override per deployment with STALE_EVIDENCE_MONTHS.
STALE_EVIDENCE_MONTHS = int(os.getenv("STALE_EVIDENCE_MONTHS", "12"))

# --- Rebuttal / Judge ---------------------------------------------------------
SECOND_RESEARCH_QUERIES_PER_SIDE = int(os.getenv("SECOND_RESEARCH_QUERIES_PER_SIDE", "3"))
DRAW_MARGIN_THRESHOLD = float(os.getenv("DRAW_MARGIN_THRESHOLD", "0.5"))

# --- Per-agent model settings -------------------------------------------------
# max_tokens, temperature, Groq reasoning_effort (gpt-oss only; ignored safely
# for other providers/models).  GPT-OSS-120B is a reasoning model and its
# reasoning tokens count toward max_tokens, so limits are generous.
# MAX_TOKENS_<AGENT> in .env still overrides max_tokens (see llm.py).
AGENT_SETTINGS = {
    "clerk":        {"max_tokens": 2000, "temperature": 0.2, "reasoning_effort": "low"},
    "advocate":     {"max_tokens": 6000, "temperature": 0.6, "reasoning_effort": "medium"},
    "fact_checker": {"max_tokens": 4000, "temperature": 0.1, "reasoning_effort": "medium"},
    "judge":        {"max_tokens": 6000, "temperature": 0.1, "reasoning_effort": "high"},
    "direct":       {"max_tokens": 4000, "temperature": 0.5, "reasoning_effort": "low"},
    "general":      {"max_tokens": 4000, "temperature": 0.4, "reasoning_effort": "low"},
}

# Preferred provider per agent when nothing in .env / the UI says otherwise.
# Judge defaults to DeepSeek and advocates to Groq (GPT-OSS-120B) to reduce
# self-preference bias.  Explicit PROVIDER_<AGENT>, LLM_PROVIDER, or the UI
# override always win; an unconfigured preferred provider falls back to the
# configured one (see llm.provider_for).
PREFERRED_PROVIDER = {
    "judge": "deepseek",
    "advocate": "groq",
}
