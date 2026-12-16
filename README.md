# AI Debate Court

A Python + Streamlit + LangGraph multi-agent debate system. Six agents:
**Clerk → Researcher → Advocate A / Advocate B → Fact Checker → Judge**
(with a rebuttal round between opening claims and the final fact check).

The core idea: **every argument must be traceable to verified evidence,
enforced in code, not just in prompts.** Advocates output structured claims
that cite evidence cards; code rejects claims with missing or invented
citations; the Fact Checker checks each claim against only its cited quotes;
the Judge scores per criterion and code computes the weighted total.

## Quick start (Windows / PowerShell)

```powershell
git fetch origin
git checkout feature/evidence-grounded-debate
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then edit .env with YOUR keys (never commit .env)
python check_setup.py
streamlit run app.py
```


## Frontend

`app.py` is the Streamlit frontend. It implements the court design in
`index.html` (kept in the repo as the design reference only — it contains
sample data and is not the running app): dark/light courtroom theme, brass
accents, teal Advocate A / pink Advocate B, and Case / Live court / Ruling /
Debate / Fact checks / Evidence / Under the hood pages wired to the real
pipeline state. The design's preview-state dock and sample data were not
carried into the real app.

## Models and .env

- **Groq default model is `openai/gpt-oss-120b`.** Set this line in your
  local `.env` yourself: `GROQ_MODEL=openai/gpt-oss-120b`
  (the old `openai/gpt-oss-20b` is no longer the default). It stays
  configurable through `GROQ_MODEL`; nothing is hardcoded in prompts.
- **Judge defaults to DeepSeek** (`DEEPSEEK_MODEL=deepseek-chat`,
  `DEEPSEEK_BASE_URL=https://api.deepseek.com`), advocates default to Groq.
  This split reduces self-preference bias. `PROVIDER_<AGENT>` or
  `LLM_PROVIDER` in `.env`, or the sidebar override, always win. If a
  preferred provider is not configured, the configured one is used.
- Token limits are generous because GPT-OSS-120B is a reasoning model and
  reasoning tokens count toward `max_tokens`: advocates 6000, Judge 6000,
  Fact Checker 4000 (see `settings.py`). **If your old `.env` contains
  `MAX_TOKENS_JUDGE=3200`, update it to `6000` or delete the line** —
  otherwise it overrides the new default down.
- Temperatures: advocates 0.6, Fact Checker and Judge 0.1, Clerk 0.2.
  Reasoning effort (Groq gpt-oss only): Clerk low, advocates/Fact Checker
  medium, Judge high.
- No API keys are in this repo and none should ever be committed.

## How it works

1. **Clerk** (`prompts/clerk.txt`) classifies the question
   (`comparison | concept | profile_lookup | technical | policy`), sets the
   sides, and produces 4–6 weighted criteria (weights sum to 1) with
   per-side search queries. Non-debate types take an explainer path that
   still uses the Evidence Ledger and citations.
2. **Researcher** runs separate searches per criterion per side plus one
   adversarial query per side ("<side> weaknesses limitations"), capped by
   `MAX_SEARCH_QUERIES` (default 14). Pages/PDFs are fetched SSRF-safely
   (DDGS, optional Tavily, Wikipedia fallback; Trafilatura + pypdf).
3. **Evidence Ledger** (`evidence.py`): deterministic verbatim quote
   sentences become cards `{id: E7, url, title, publisher, date, source_type,
   quote, criterion, side_relevance, credibility}`. A quote must verify
   against the extracted page text (normalised/fuzzy ≥ 0.9) or the card is
   discarded. Credibility comes from the editable
   `config/domain_rules.json`. Max 2 cards per domain per criterion.
   Criteria with no cards are surfaced as **insufficient evidence** — never
   filled from LLM memory.
4. **Advocates** (`prompts/advocate_a.txt`, `advocate_b.txt`) return
   Pydantic-validated structured claims per criterion. Code rejects and
   re-prompts (max 2 retries, exact errors listed) when a fact claim has no
   `evidence_ids`, a cited ID is not in the ledger, a cited card's criterion
   mismatches without explicit `Weak link:` reasoning, or an inference has
   no `depends_on`. The debate prose you see is **rendered** from the claims
   with `[E7]` citation chips linked to sources.
5. **Fact Checker**: per claim, two separate LLM calls — relevance
   (`relevant|tangential|irrelevant`) and entailment
   (`supported|partly_supported|unsupported|contradicted`) — sending only the
   claim and its cited quotes. Code caps verdicts (irrelevant ⇒ unsupported,
   tangential/number-mismatch ⇒ at most partly supported) and records
   evidence date, staleness (`STALE_EVIDENCE_MONTHS`, default 12) and
   credibility. **Cost: 2 LLM calls per evidenced claim**, capped by
   `MAX_FACT_CHECK_CLAIMS` (default 12).
6. **Rebuttal round**: each side must target real opponent claim IDs
   (`attack_type: evidence|reasoning|relevance|omission`), with a limited
   second research pass (max 3 queries/side) and a required `concessions`
   list.
7. **Judge** (`prompts/judge.txt`) sees only claims with verdicts, rebuttals,
   concessions and criteria weights — never raw advocate prose. It scores
   each side per criterion (0–10, justification citing claim IDs) plus
   separate debate-quality scores. Code enforces unsupported = 0 and
   contradicted = negative, computes weighted totals, and allows `draw`
   only when the margin is below `DRAW_MARGIN_THRESHOLD` (default 0.5).
8. **UI** shows citation chips with quote expanders, fact-check badges,
   the criteria/weights/scores table, verdict + confidence + "what would
   change this verdict" + limitations, an Evidence Ledger tab, and a run-log
   view (agent, provider, model, tokens, latency, retries, finish reason).

Agent prompts live in `prompts/` (one file per agent) so they are easy to
tune. Caps and per-agent settings live in `settings.py`.

## Tests and evaluation

Offline unit tests (mocked LLM/network, no keys needed):

```powershell
python -m pytest tests -q
```

Evaluation over 12 questions (`eval/questions.json`):

```powershell
python eval/run_eval.py --mock   # offline plumbing check, NOT live quality
python eval/run_eval.py          # live run, needs .env keys + internet
```

The report (`eval/report.json`) includes % of fact claims with valid
evidence IDs, % of citations whose quote verifiably exists in the page, %
supported/partly supported, % relevance = relevant, Judge side-vs-draw,
% of Judge justifications citing claim IDs, and average runtime/tokens.
Target: **≥ 90% valid citations**. If below, investigate Steps 1–3
(ledger/clerk/advocates) before touching the Judge.

## Known limitations

- Quote extraction is deterministic sentence selection, so cards are always
  verbatim but may miss nuance a human would pick; advocates can only argue
  from what the ledger contains.
- Per-criterion search (up to ~14 queries) and 2 fact-check calls per claim
  cost more quota than the old shared-pack design; caps are configurable in
  `settings.py` / `.env`.
- Search/fetch failures (timeouts, paywalls, blocked pages) reduce the
  ledger; affected criteria are labelled insufficient evidence rather than
  silently dropped.
- Debate rounds above 2 repeat the rebuttal loop; the second research pass
  runs only before the first rebuttal round to bound cost.
- The corrections step (advocates responding to fact-check findings) is kept
  from the original app; its prose is shown in the transcript but is not
  given to the Judge.
