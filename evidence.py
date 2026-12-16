"""Evidence Ledger: verified quote cards, enforced in code.

Every card's quote is extracted verbatim from fetched page text and then
re-verified here.  A quote that cannot be found in the page text (allowing
whitespace/punctuation normalisation, or a fuzzy token match >= threshold)
is discarded -- never repaired from LLM memory.
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

import settings

_RULES_PATH = Path(__file__).resolve().parent / "config" / "domain_rules.json"
_rules_cache: dict | None = None

_STOP = {"the", "a", "an", "is", "are", "was", "were", "has", "have", "had", "in", "on", "at",
         "of", "for", "and", "to", "with", "than", "while", "by", "as", "that", "this", "it",
         "be", "or", "vs", "versus", "which", "what", "how", "why", "better", "best"}
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", "−": "-", " ": " "})


def load_domain_rules() -> dict:
    global _rules_cache
    if _rules_cache is None:
        try:
            _rules_cache = json.loads(_RULES_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _rules_cache = {"suffix_rules": [], "groups": [],
                            "default": {"credibility": "secondary", "source_type": "other"}}
    return _rules_cache


def classify_domain(url: str) -> dict:
    """Return {credibility, source_type} from the editable domain rules."""
    host = (urlparse(url or "").hostname or "").lower()
    rules = load_domain_rules()
    for rule in rules.get("suffix_rules", []):
        if any(host.endswith(sfx) for sfx in rule.get("suffixes", [])):
            return {"credibility": rule["credibility"], "source_type": rule["source_type"]}
    for group in rules.get("groups", []):
        if any(host == d or host.endswith("." + d) for d in group.get("domains", [])):
            return {"credibility": group["credibility"], "source_type": group["source_type"]}
    if "blog" in host:
        return {"credibility": "weak", "source_type": "blog"}
    if "forum" in host or "community" in host:
        return {"credibility": "weak", "source_type": "forum"}
    default = rules.get("default", {})
    return {"credibility": default.get("credibility", "secondary"),
            "source_type": default.get("source_type", "other")}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).translate(_QUOTES)
    return " ".join(text.casefold().split())


def loose_text(text: str) -> str:
    """Normalised form ignoring punctuation, for quote matching."""
    return " ".join(re.sub(r"[^\w%$]+", " ", normalize_text(text)).split())


def quote_match_score(quote: str, page_text: str) -> float:
    """1.0 for a normalised verbatim hit; else best fuzzy token-window ratio."""
    needle, hay = loose_text(quote), loose_text(page_text)
    if not needle or not hay:
        return 0.0
    if needle in hay:
        return 1.0
    n_words, h_words = needle.split(), hay.split()
    if len(n_words) < 3 or len(h_words) < len(n_words):
        return SequenceMatcher(None, needle, hay).ratio()
    # Sliding window of the same word count; step keeps this fast on long pages.
    best, width = 0.0, len(n_words)
    step = max(1, width // 3)
    for start in range(0, len(h_words) - width + 1, step):
        ratio = SequenceMatcher(None, n_words, h_words[start:start + width]).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.99:
                break
    return best


def verify_quote(quote: str, page_text: str,
                 threshold: float | None = None) -> bool:
    threshold = settings.QUOTE_FUZZY_THRESHOLD if threshold is None else threshold
    if len(loose_text(quote).split()) < 3:
        return False
    return quote_match_score(quote, page_text) >= threshold


def split_sentences(text: str) -> list[str]:
    """Sentence-ish chunks that remain substrings of the original text."""
    flat = re.sub(r"\s+", " ", str(text or "")).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", flat)
    return [p.strip() for p in parts if p.strip()]


def _terms(value: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]+", normalize_text(value)) if w not in _STOP and len(w) > 2}


def select_quotes(text: str, focus: str, limit: int | None = None) -> list[str]:
    """Pick the most on-topic verbatim sentences (1-2 sentences each)."""
    limit = settings.MAX_CARDS_PER_SOURCE if limit is None else limit
    focus_terms = _terms(focus)
    scored = []
    for sentence in split_sentences(text):
        if not 40 <= len(sentence) <= 420:
            continue
        words = _terms(sentence)
        overlap = len(focus_terms & words)
        score = overlap * 3
        if re.search(r"\d", sentence):
            score += 1  # concrete figures make checkable evidence
        if 80 <= len(sentence) <= 260:
            score += 1
        scored.append((score, sentence))
    scored.sort(key=lambda item: -item[0])
    chosen, seen = [], set()
    for _, sentence in scored:
        key = loose_text(sentence)[:80]
        if key in seen:
            continue
        seen.add(key)
        chosen.append(sentence)
        if len(chosen) >= limit:
            break
    return chosen


def publisher_of(url: str, title: str = "") -> str:
    host = (urlparse(url or "").hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def build_ledger(sources: list[dict], criteria: list[dict] | None = None,
                 start_id: int = 1, existing: dict | None = None) -> dict:
    """Build evidence cards {E1: card, ...} from fetched sources.

    Each source may carry `criterion` and `side_relevance` (set from the
    search plan); otherwise the best-matching criterion is chosen by term
    overlap, or "general" for explainer questions.  Rules enforced here:
    quote verifies verbatim, max cards per domain per criterion, total cap.
    IDs are stable: existing cards keep theirs, new cards continue numbering.
    """
    ledger: dict[str, dict] = dict(existing or {})
    criteria = criteria or []
    crit_names = {c.get("id"): c.get("name", "") for c in criteria if isinstance(c, dict)}
    next_num = max([start_id] + [int(k[1:]) + 1 for k in ledger if re.fullmatch(r"E\d+", k)])
    domain_counts: dict[tuple[str, str], int] = {}
    for card in ledger.values():
        key = (publisher_of(card.get("url", "")), card.get("criterion", "general"))
        domain_counts[key] = domain_counts.get(key, 0) + 1
    known_quotes = {loose_text(c.get("quote", "")) for c in ledger.values()}

    for source in sources or []:
        if len(ledger) >= settings.MAX_EVIDENCE_CARDS:
            break
        text = source.get("text", "")
        if not text.strip():
            continue
        criterion = source.get("criterion") or _best_criterion(source, criteria)
        side = source.get("side_relevance") or "both"
        if side not in {"A", "B", "both"}:
            side = "both"
        domain = publisher_of(source.get("url", ""))
        focus = " ".join(filter(None, [crit_names.get(criterion, criterion),
                                       source.get("query") or "", source.get("title", "")]))
        cls = classify_domain(source.get("url", ""))
        for quote in select_quotes(text, focus):
            if len(ledger) >= settings.MAX_EVIDENCE_CARDS:
                break
            if domain_counts.get((domain, criterion), 0) >= settings.MAX_CARDS_PER_DOMAIN_CRITERION:
                break
            if loose_text(quote) in known_quotes:
                continue
            if not verify_quote(quote, text):
                continue  # code-enforced: unverifiable quote => no card
            card_id = f"E{next_num}"
            next_num += 1
            ledger[card_id] = {
                "id": card_id,
                "url": source.get("url", ""),
                "title": (source.get("title") or "Untitled source").strip(),
                "publisher": domain,
                "date": source.get("publication_date") or "",
                "source_type": cls["source_type"],
                "quote": quote,
                "criterion": criterion,
                "side_relevance": side,
                "credibility": cls["credibility"],
                "source_id": source.get("id", ""),
                "text_source": source.get("text_source", "page"),
                "quote_verified": True,
            }
            known_quotes.add(loose_text(quote))
            domain_counts[(domain, criterion)] = domain_counts.get((domain, criterion), 0) + 1
    return ledger


def _best_criterion(source: dict, criteria: list[dict]) -> str:
    if not criteria:
        return "general"
    hay = _terms((source.get("query") or "") + " " + source.get("title", ""))
    best, best_score = criteria[0].get("id", "general"), -1
    for crit in criteria:
        score = len(hay & _terms(crit.get("name", "")))
        if score > best_score:
            best, best_score = crit.get("id", "general"), score
    return best


def cards_for_criterion(ledger: dict, criterion: str) -> list[dict]:
    return [c for c in (ledger or {}).values() if c.get("criterion") == criterion]


def insufficient_criteria(ledger: dict, criteria: list[dict]) -> list[str]:
    """Criterion ids with no evidence cards (surfaced, never filled from memory)."""
    have = {c.get("criterion") for c in (ledger or {}).values()}
    return [c.get("id") for c in (criteria or []) if c.get("id") not in have]


def ledger_for_prompt(ledger: dict, criterion: str | None = None) -> list[dict]:
    cards = cards_for_criterion(ledger, criterion) if criterion else list((ledger or {}).values())
    return [{k: c.get(k) for k in ("id", "quote", "criterion", "side_relevance",
                                    "credibility", "source_type", "publisher", "date", "url")}
            for c in cards]
