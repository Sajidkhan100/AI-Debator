"""Research layer for AI Debate Court.

Search chain (first provider that returns results wins, failures are logged):
    1. Tavily      (only if TAVILY_API_KEY is in .env - optional, free tier available)
    2. DDGS        (several backends, retried with back-off)
    3. Wikipedia   (stable public API; last resort for general / definitional topics)

Page reading handles HTML and PDF, retries HTTP 403 with a browser-style
request, falls back to the search snippet (clearly labelled) and keeps every
failure in a typed error list so the UI can tell "search failed" apart from
"page unreadable" apart from "no evidence exists".
Downloading a page never verifies its claims - that is the Fact-Checker's job.
"""
from __future__ import annotations

import hashlib
import io
import ipaddress
import re
import socket
import time
from datetime import datetime, timezone
from urllib.parse import parse_qsl, quote_plus, urldefrag, urlencode, urljoin, urlparse, urlunparse

import requests
import trafilatura
from ddgs import DDGS

try:  # optional: PDF text extraction
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

BOT_UA = "AI-Debate-Court-Research/1.0 (+university project)"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
            "gclid", "fbclid", "ref", "ref_src", "mc_cid", "mc_eid"}
CACHE_TTL = 3600
MAX_HTML_BYTES = 5_000_000
MAX_PDF_BYTES = 12_000_000
MAX_TEXT_CHARS = 250_000

_search_cache: dict = {}
_page_cache: dict = {}

REGIONS = {  # country word -> DDGS region code
    "pakistan": "pk-en", "india": "in-en", "usa": "us-en", "united states": "us-en",
    "america": "us-en", "uk": "uk-en", "united kingdom": "uk-en", "canada": "ca-en",
    "australia": "au-en", "germany": "de-en", "uae": "xa-en", "saudi arabia": "xa-en",
    "singapore": "sg-en", "malaysia": "my-en", "ireland": "ie-en",
}


class FetchError(Exception):
    """Page-level failure with a machine-readable kind."""

    def __init__(self, kind, message=""):
        super().__init__(message or kind)
        self.kind = kind


# --------------------------------------------------------------------------
# URL helpers
# --------------------------------------------------------------------------
def extract_urls(text):
    return list(dict.fromkeys(
        url.rstrip(".,;:!?)]}\"'")
        for url in re.findall(r'https?://[^\s<>"\']+', text)
    ))[:4]


def validate_url(url):
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Invalid public webpage URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not supported.")
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443)
    if not addresses or any(
        not ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in addresses
    ):
        raise ValueError("Only public internet webpages are supported.")


def canonical_url(url):
    """Normalise a URL so the same page is never stored twice."""
    url = urldefrag(url or "")[0].strip()
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    query = urlencode([(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in TRACKING])
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower(), host, path, "", query, ""))


# --------------------------------------------------------------------------
# Source quality
# --------------------------------------------------------------------------
_OFFICIAL = ("who.int", "un.org", "oecd.org", "worldbank.org", "imf.org", "europa.eu", "ilo.org",
             "bls.gov", "census.gov", "nih.gov", "nist.gov", "itu.int", "unesco.org", "pbs.gov.pk")
_ACADEMIC = ("nature.com", "science.org", "arxiv.org", "ieee.org", "acm.org", "springer.com",
             "sciencedirect.com", "jstor.org", "pnas.org", "plos.org", "researchgate.net", "ssrn.com",
             "mit.edu", "stanford.edu", "oecd-ilibrary.org")
_RESEARCH = ("pewresearch.org", "brookings.edu", "rand.org", "mckinsey.com", "gartner.com",
             "weforum.org", "bcg.com", "deloitte.com", "stackoverflow.co", "survey.stackoverflow.co",
             "stanford.edu", "hai.stanford.edu", "ourworldindata.org", "statista.com", "hbr.org")
_REFERENCE = ("wikipedia.org", "britannica.com", "ibm.com", "oracle.com", "aws.amazon.com", "cloud.google.com",
              "learn.microsoft.com", "developer.mozilla.org", "geeksforgeeks.org")
_NEWS = ("reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com", "wsj.com", "bloomberg.com",
         "ft.com", "theguardian.com", "cnbc.com", "forbes.com", "techcrunch.com", "wired.com",
         "technologyreview.com", "dawn.com", "tribune.com.pk", "thenews.com.pk")
_INDUSTRY = ("glassdoor.com", "indeed.com", "linkedin.com", "payscale.com", "levels.fyi", "coursera.org",
             "roberthalf.com", "hired.com", "dice.com", "rozee.pk")
_LOW = ("medium.com", "quora.com", "reddit.com", "blogspot.", "wordpress.com", "pinterest.", "facebook.com",
        "tiktok.com", "instagram.com", "substack.com", "scribd.com")


def classify_source(url, title=""):
    host = (urlparse(url).hostname or "").lower()
    tld_official = bool(re.search(r"\.(gov|mil)(\.[a-z]{2})?$", host))
    tld_academic = bool(re.search(r"\.(edu|ac)(\.[a-z]{2})?$", host))
    hit = lambda names: any(host == n or host.endswith("." + n) or n in host for n in names)  # noqa: E731
    if tld_official or hit(_OFFICIAL):
        return {"tier": "official_data", "score": 95, "reason": "Government / intergovernmental source"}
    if tld_academic or hit(_ACADEMIC):
        return {"tier": "academic", "score": 90, "reason": "University or academic publisher"}
    if hit(_RESEARCH):
        return {"tier": "research_org", "score": 80, "reason": "Recognised research or survey organisation"}
    if hit(_REFERENCE):
        return {"tier": "reference", "score": 65, "reason": "Reference or technical documentation"}
    if hit(_NEWS):
        return {"tier": "news", "score": 65, "reason": "Established news outlet"}
    if hit(_INDUSTRY):
        return {"tier": "industry", "score": 55, "reason": "Industry / job-market platform"}
    if hit(_LOW):
        return {"tier": "low", "score": 25, "reason": "User-generated or low-editorial-control site"}
    return {"tier": "other", "score": 45, "reason": "Unclassified website"}


# --------------------------------------------------------------------------
# Search providers
# --------------------------------------------------------------------------
def _config():
    try:
        from llm import _config as cfg
        return cfg()
    except Exception:  # pragma: no cover
        return {}


def _classify_exception(error):
    name = type(error).__name__.lower()
    text = str(error).lower()
    if "ratelimit" in name or "429" in text or "rate" in text and "limit" in text:
        return "rate_limited"
    if "timeout" in name or "timed out" in text:
        return "timeout"
    return "search_error"


def _search_tavily(query, limit, key):
    response = requests.post(
        "https://api.tavily.com/search",
        json={"api_key": key, "query": query, "max_results": limit, "search_depth": "basic"},
        timeout=20,
    )
    response.raise_for_status()
    return [
        {"href": item.get("url", ""), "title": item.get("title", ""), "body": item.get("content", "")}
        for item in response.json().get("results", [])
    ]


def _search_ddgs(query, limit, region):
    last_error = None
    # "auto" twice (transient failures), then other engines once each
    for backend in ("auto", "auto", "duckduckgo", "bing", "brave", "mojeek"):
        try:
            results = DDGS(timeout=12).text(
                query, region=region or "wt-wt", safesearch="moderate",
                max_results=limit, backend=backend,
            )
            if results:
                return results
        except Exception as error:  # DDGSException, RatelimitException, TimeoutException ...
            last_error = error
            time.sleep(0.8)
    if last_error:
        raise last_error
    return []


def _search_wikipedia(query, limit):
    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query, "srlimit": limit,
                "format": "json", "utf8": 1},
        headers={"User-Agent": BOT_UA}, timeout=15,
    )
    response.raise_for_status()
    results = []
    for item in response.json().get("query", {}).get("search", []):
        title = item["title"]
        snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
        results.append({"href": f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'), safe='_()')}",
                        "title": f"{title} - Wikipedia", "body": snippet})
    return results


def search(query, limit=6, region=None):
    """Return (results, log). Never raises; the log records each provider attempt."""
    key = (query, limit, region)
    cached = _search_cache.get(key)
    if cached and time.time() - cached[0] < CACHE_TTL:
        return cached[1], cached[2] + [{"provider": "cache", "status": "hit"}]

    cfg = _config()
    providers = []
    if cfg.get("TAVILY_API_KEY"):
        providers.append(("tavily", lambda: _search_tavily(query, limit, cfg["TAVILY_API_KEY"])))
    providers.append(("ddgs", lambda: _search_ddgs(query, limit, region)))
    providers.append(("wikipedia", lambda: _search_wikipedia(query, min(limit, 3))))

    log = []
    for name, call in providers:
        try:
            results = [r for r in call() if r.get("href")]
        except Exception as error:
            log.append({"provider": name, "status": "failed", "kind": _classify_exception(error),
                        "reason": type(error).__name__})
            continue
        if results:
            for item in results:
                item["_provider"] = name
            log.append({"provider": name, "status": "ok", "results": len(results)})
            _search_cache[key] = (time.time(), results, log)
            return results, log
        log.append({"provider": name, "status": "empty"})
    return [], log


# --------------------------------------------------------------------------
# Page reading
# --------------------------------------------------------------------------
def _download(url, max_bytes, user_agent):
    final_url = url
    for _ in range(6):
        validate_url(final_url)
        with requests.get(
            final_url, timeout=(10, 20), stream=True, allow_redirects=False,
            headers={"User-Agent": user_agent, "Accept": "text/html,application/pdf,*/*;q=0.8",
                     "Accept-Language": "en-US,en;q=0.9"},
        ) as response:
            if response.status_code in {301, 302, 303, 307, 308}:
                final_url = urljoin(final_url, response.headers.get("Location", ""))
                continue
            if response.status_code in {401, 402, 403, 406, 429}:
                raise FetchError("http_403" if response.status_code != 429 else "http_429",
                                 f"HTTP {response.status_code}")
            if response.status_code >= 400:
                raise FetchError(f"http_{response.status_code}", f"HTTP {response.status_code}")
            content_type = response.headers.get("Content-Type", "").lower()
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=32768):
                size += len(chunk)
                if size > max_bytes:
                    raise FetchError("too_large", "Download limit exceeded.")
                chunks.append(chunk)
            return final_url, content_type, b"".join(chunks)
    raise FetchError("redirects", "Too many webpage redirects.")


def _pdf_text(data):
    if PdfReader is None:
        raise FetchError("pdf_unsupported", "Install pypdf to read PDF sources (pip install pypdf).")
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages[:40]]
    except Exception as exc:
        raise FetchError("pdf_failed", f"PDF extraction failed ({type(exc).__name__}).") from exc
    return "\n\n".join(p.strip() for p in pages if p.strip())


def read_document(url):
    """Fetch one URL -> dict(url, text, date, text_source). Raises FetchError."""
    cached = _page_cache.get(url)
    if cached and time.time() - cached[0] < CACHE_TTL:
        return cached[1]
    try:
        final_url, ctype, data = _download(url, MAX_PDF_BYTES, BOT_UA)
    except FetchError as first:
        if first.kind not in {"http_403", "http_429"}:
            raise
        final_url, ctype, data = _download(url, MAX_PDF_BYTES, BROWSER_UA)  # second try, browser-style

    published = None
    if "pdf" in ctype or final_url.lower().split("?")[0].endswith(".pdf"):
        text, source = _pdf_text(data), "pdf"
    elif any(t in ctype for t in ("html", "xml")) or not ctype:
        if len(data) > MAX_HTML_BYTES:
            raise FetchError("too_large", "Webpage exceeds the 5 MB download limit.")
        text = trafilatura.extract(data, url=final_url, include_comments=False, include_tables=True)
        source = "page"
        try:
            meta = trafilatura.extract_metadata(data, default_url=final_url)
            published = getattr(meta, "date", None)
        except Exception:
            published = None
    else:
        raise FetchError("not_html", f"Unsupported content type: {ctype[:40]}")

    if not text or len(text.strip()) < 200:
        raise FetchError("too_short", "Could not extract enough readable text.")
    result = {"url": final_url, "text": text.strip()[:MAX_TEXT_CHARS],
              "full_length": len(text), "date": published, "text_source": source}
    _page_cache[url] = (time.time(), result)
    return result


def read_page(url):
    """Backward-compatible wrapper: returns (final_url, text)."""
    doc = read_document(url)
    return doc["url"], doc["text"]


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def region_code(region_text):
    text = (region_text or "").casefold()
    return next((code for word, code in REGIONS.items() if word in text), None)


def build_search_plan(criteria, side_a="", side_b="", question=""):
    """Separate searches per criterion per side + one adversarial query per side.

    criteria: list of dicts {id, name, search_queries: {A: [...], B: [...]}} or
    plain names.  Returns [{query, criterion, side_relevance}, ...] capped by
    settings.MAX_SEARCH_QUERIES.  Adversarial queries look for weaknesses of
    each side so the ledger is not one-sided by construction.
    """
    import settings as _settings

    plan, seen = [], set()

    def add(query, criterion, side):
        query = " ".join(str(query or "").split()).strip()
        if query and query.casefold() not in seen:
            seen.add(query.casefold())
            plan.append({"query": query, "criterion": criterion, "side_relevance": side})

    sides = [("A", side_a), ("B", side_b)] if side_a and side_b else [("both", side_a or question)]
    for crit in criteria or []:
        if isinstance(crit, dict):
            cid, name = crit.get("id") or "general", crit.get("name") or crit.get("id") or ""
            queries = crit.get("search_queries") or {}
        else:
            cid, name, queries = str(crit), str(crit), {}
        for side_key, side_name in sides:
            supplied = []
            if isinstance(queries, dict):
                supplied = queries.get(side_key) or queries.get(side_key.lower()) or []
            elif isinstance(queries, list):
                supplied = queries
            if supplied:
                for q in supplied[:1]:
                    add(q, cid, side_key if side_key in {"A", "B"} else "both")
            elif side_name:
                add(f"{side_name} {name}", cid, side_key if side_key in {"A", "B"} else "both")
    for side_key, side_name in sides:
        if side_name and side_key in {"A", "B"}:
            add(f"{side_name} weaknesses limitations", "adversarial", side_key)
    return plan[:_settings.MAX_SEARCH_QUERIES]


def research(queries, max_sources=4, urls=None, per_query=2, region=None,
             max_queries=6, query_meta=None):
    """Collect candidate evidence. Signature stays compatible with the old version.

    query_meta optionally maps a query string to {criterion, side_relevance}
    (from build_search_plan); those tags travel onto each fetched source so
    evidence cards keep their criterion/side link.
    Returns {status, sources, errors, search_log, search_failures, extraction_failures}.
    """
    if not 1 <= max_sources <= 16:
        raise ValueError("max_sources must be between 1 and 16.")

    sources, errors, search_log = [], [], []
    seen_urls, seen_hashes, snippet_pool = set(), set(), []
    attempted, search_failures, extraction_failures = 0, 0, 0
    max_attempts = max(10, max_sources * 3)

    def add_source(result, doc, query):
        canonical = canonical_url(doc["url"])
        digest = hashlib.md5(doc["text"][:2000].encode("utf-8", "ignore")).hexdigest()
        if canonical in seen_urls or digest in seen_hashes:
            return False
        seen_urls.add(canonical)
        seen_hashes.add(digest)
        quality = classify_source(doc["url"], result.get("title", ""))
        sources.append({
            "id": f"S{len(sources) + 1}",
            "title": (result.get("title") or "Untitled source").strip(),
            "url": doc["url"],
            "domain": urlparse(doc["url"]).hostname,
            "query": query,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "publication_date": doc.get("date"),
            "search_snippet": result.get("body", ""),
            "text": doc["text"],
            "extracted_characters": doc.get("full_length", len(doc["text"])),
            "excerpt_truncated": doc.get("full_length", 0) > len(doc["text"]),
            "verification_status": "not_checked",
            "text_source": doc.get("text_source", "page"),
            "quality_tier": quality["tier"],
            "quality_score": quality["score"],
            "quality_reason": quality["reason"],
            "search_provider": result.get("_provider", "direct_url"),
            "criterion": (query_meta or {}).get(query, {}).get("criterion"),
            "side_relevance": (query_meta or {}).get(query, {}).get("side_relevance"),
        })
        return True

    plan = [None] if urls else list(queries)[:max_queries]
    for position, query in enumerate(plan):
        if len(sources) >= max_sources or attempted >= max_attempts:
            break
        if urls:
            results = [{"href": u, "title": u, "_provider": "direct_url"} for u in urls]
        else:
            if position:
                time.sleep(0.4)  # be gentle: avoids search-engine rate limiting
            results, log = search(query, limit=6, region=region)
            search_log.append({"query": query, "attempts": log})
            if not results:
                search_failures += 1
                errors.append({"stage": "search", "query": query, "kind": "search_unavailable",
                               "reason": "; ".join(f"{a['provider']}:{a.get('kind') or a['status']}" for a in log)})
                continue
            # best sources first (official/academic before blogs), keep engine order as tie-break
            results = sorted(results, key=lambda r: -classify_source(r["href"], r.get("title", ""))["score"])

        got = 0
        for result in results:
            if got >= per_query and not urls or len(sources) >= max_sources or attempted >= max_attempts:
                break
            url = urldefrag(result.get("href", ""))[0]
            if not url or canonical_url(url) in seen_urls:
                continue
            attempted += 1
            try:
                doc = read_document(url)
                if add_source(result, doc, query):
                    got += 1
            except (FetchError, ValueError, requests.RequestException, OSError) as error:
                extraction_failures += 1
                kind = error.kind if isinstance(error, FetchError) else (
                    "blocked_url" if isinstance(error, ValueError) else "network")
                errors.append({"stage": "page_extraction", "url": url, "kind": kind, "reason": str(error)[:180]})
                snippet = (result.get("body") or "").strip()
                if len(snippet) >= 120 and not urls:
                    snippet_pool.append((result, snippet, query))
            except Exception as error:  # parser bugs must not crash the case
                extraction_failures += 1
                errors.append({"stage": "page_extraction", "url": url, "kind": "parser_error",
                               "reason": type(error).__name__})

    # Pages that were blocked (e.g. HTTP 403) still have a search snippet. Use it only
    # to fill free slots and label it clearly: a snippet is weaker than a full page.
    for result, snippet, query in snippet_pool:
        if len(sources) >= max_sources:
            break
        add_source(result, {"url": result["href"], "text": snippet, "text_source": "search_snippet",
                            "full_length": len(snippet)}, query)

    page_sources = [s for s in sources if s["text_source"] != "search_snippet"]
    if page_sources:
        status = "sources_found"
    elif sources:
        status = "snippets_only"
    elif search_failures and not extraction_failures:
        status = "search_failed"
    else:
        status = "no_readable_sources"
    return {"status": status, "sources": sources, "errors": errors, "search_log": search_log,
            "search_failures": search_failures, "extraction_failures": extraction_failures}
