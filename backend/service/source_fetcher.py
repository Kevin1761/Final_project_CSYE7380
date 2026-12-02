"""
Go back to the original web page behind an evidence URL.

Why: in the current pipeline the LLM both searches and *writes* the evidence
text. Verifying a claim against that text means checking AI output with AI
output. This module fetches the real page, measures how faithful the LLM's
quote is to it, and returns original passages for the NLI model to use.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from backend.service.doc_parsing import pdf_pages
from backend.service.text_utils import char_windows, split_sentences

try:  # better main-text extraction if installed
    import trafilatura
except ImportError:  # pragma: no cover
    trafilatura = None

log = logging.getLogger(__name__)

FETCH_TIMEOUT = float(os.getenv("SOURCE_FETCH_TIMEOUT", "10"))
USER_AGENT = os.getenv(
    "SOURCE_FETCH_UA", "Mozilla/5.0 (compatible; VerityFactCheck/0.1; course project)"
)
MAX_PAGE_CHARS = 300_000
MAX_PDF_BYTES = 15_000_000
MAX_PDF_PAGES = 40
MAX_WINDOWS = 3000  # cap work on very long pages


@dataclass
class SourceMatch:
    fetched: bool                         # did we get readable page text
    quote_match: Optional[float] = None   # 0-1, how closely the LLM quote matches the page
    best_quote_passage: Optional[str] = None
    candidates: List[str] = field(default_factory=list)  # original passages for NLI

    def to_dict(self) -> Dict:
        return asdict(self)


def _extract_main_text(html: str) -> str:
    if trafilatura is not None:
        text = trafilatura.extract(html, include_comments=False, include_tables=True)
        if text and len(text) > 200:
            return text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    return soup.get_text("\n")


@lru_cache(maxsize=256)
def fetch_page_text(url: str) -> Optional[str]:
    """Readable text of a web page, or None if it can't be fetched."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=FETCH_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.info("Fetch failed for %s: %s", url, exc)
        return None

    ctype = resp.headers.get("content-type", "").lower()
    if "pdf" in ctype or url.lower().split("#")[0].split("?")[0].endswith(".pdf"):
        if len(resp.content) > MAX_PDF_BYTES:
            log.info("Skipping large PDF source %s", url)
            return None
        try:
            pages = pdf_pages(resp.content, max_pages=MAX_PDF_PAGES)
        except Exception as exc:
            log.info("Could not read PDF source %s: %s", url, exc)
            return None
        text = "\n".join(t for _, t in pages).strip()
        return text[:MAX_PAGE_CHARS] or None
    if "html" not in ctype and "text/plain" not in ctype:
        log.info("Skipping unsupported source %s (%s)", url, ctype)
        return None
    if resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding  # common mis-detection on Chinese pages

    text = _extract_main_text(resp.text) if "html" in ctype else resp.text
    text = (text or "").strip()
    return text[:MAX_PAGE_CHARS] or None


def _similarity(query: str, passage: str) -> float:
    """How well `passage` covers `query`, 0-1.

    partial_ratio handles verbatim quotes and Chinese; token_set_ratio handles
    reordered English paraphrases. Both give a perfect score to a short passage
    that merely appears inside the query (a lone "." or "1991" scores 100), so
    the score is scaled by how much of the query the passage could cover.
    """
    if not query or not passage:
        return 0.0
    raw = max(fuzz.partial_ratio(query, passage), fuzz.token_set_ratio(query, passage)) / 100.0
    coverage = min(1.0, len(passage) / len(query))
    return raw * coverage


def match_source(claim: str, evidence_text: str, url: Optional[str], top_k: int = 2) -> SourceMatch:
    """Fetch the page at `url` and find the passages most relevant to the quote and the claim."""
    page = fetch_page_text(url) if url else None
    if not page:
        return SourceMatch(fetched=False)

    sentences = split_sentences(page)
    # Windows long enough to contain the quote with some context around it.
    target_chars = int(min(600, max(120, 1.5 * len(evidence_text or claim))))
    step = max(1, len(sentences) // MAX_WINDOWS)
    windows = char_windows(sentences, min_chars=target_chars, step=step)
    if not windows:
        return SourceMatch(fetched=False)

    quote_scores = [_similarity(evidence_text, w) for w in windows] if evidence_text else [0.0] * len(windows)
    claim_scores = [_similarity(claim, w) for w in windows]

    by_quote = sorted(range(len(windows)), key=lambda i: quote_scores[i], reverse=True)
    by_claim = sorted(range(len(windows)), key=lambda i: claim_scores[i], reverse=True)

    picked: List[int] = []
    for i in by_quote[:top_k] + by_claim[:top_k]:
        if i not in picked:
            picked.append(i)

    best = by_quote[0]
    return SourceMatch(
        fetched=True,
        quote_match=round(quote_scores[best], 4),
        best_quote_passage=windows[best],
        candidates=[windows[i] for i in picked],
    )