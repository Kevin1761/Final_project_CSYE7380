"""
Evidence retrieval with OpenAI web search.

Changes from the original version:
- The prompt asked for multiple sources and "an empty list when nothing is
  found", but the output schema was a single evidence object. When the model
  wanted to return a list (or nothing) it had nowhere to put it, producing rows
  like source_title="EVIDENCE_LIST" with every other field empty. The schema
  is now a list.
- evidence_text must be copied word for word from the page, so the
  verification layer can check it against the real source (quote_match).
- retrieved_at is no longer asked of the model: it cannot know the actual
  retrieval time and would make one up. evidence_search sets it instead.

Config: EVIDENCE_MODEL (default gpt-5-mini), MAX_EVIDENCE (default 3).
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, List, Literal, Optional

from openai import OpenAI
from pydantic import BaseModel

from backend.service.llm_config import llm_call

log = logging.getLogger(__name__)

MODEL = os.getenv("EVIDENCE_MODEL", "gpt-5-mini")
MAX_EVIDENCE = int(os.getenv("MAX_EVIDENCE", "3"))


class EvidenceItem(BaseModel):
    source_title: str
    source_url: str
    evidence_text: str
    relation: Literal["supports", "contradicts", "neutral"]


class EvidenceList(BaseModel):
    evidences: List[EvidenceItem]


INSTRUCTIONS = f"""You are an evidence retrieval assistant for a fact-checking system.
Search the web for evidence about the claim you are given, then return up to {MAX_EVIDENCE} sources.

For each source:
- source_title: the title of the page.
- source_url: the exact URL of the page you read. Never invent or guess a URL.
- evidence_text: 1 to 3 sentences copied word for word from that page: the passage most relevant to the claim, including the specific names, numbers and dates it states. Do not paraphrase, summarize or translate.
- relation: "supports" if the passage confirms the claim, "contradicts" if it shows the claim is wrong, "neutral" if it is related but does not settle it.

Rules:
- Prefer official sources, reference works, academic and reputable news sites.
- Use only what the search results actually say, never your own knowledge.
- Each source must be a different page.
- If you find no reliable evidence, return an empty list."""

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # reads OPENAI_API_KEY
    return _client


def retrieve_evidence(
    claim_text: str,
    query: Optional[str] = None,
    exclude_urls: Iterable[str] = (),
) -> List[EvidenceItem]:
    """Search the web for evidence on one claim. Returns 0 to MAX_EVIDENCE items.

    query:        a different search angle chosen by the re-retrieval agent.
                  The evidence is still judged against claim_text.
    exclude_urls: pages already found in earlier rounds; they are asked to be
                  avoided and dropped from the results.
    """
    exclude = {u.strip() for u in exclude_urls if u}
    prompt = f"Claim to fact-check: {claim_text}"
    if query and query.strip() and query.strip() != claim_text.strip():
        prompt += f"\nSearch focus: {query.strip()}"
    if exclude:
        prompt += "\nThese pages were already checked; find different ones:\n" + "\n".join(sorted(exclude))

    response = llm_call(
        _get_client().responses.parse,
        model=MODEL,
        tools=[{"type": "web_search"}],
        tool_choice="required",
        input=prompt,
        instructions=INSTRUCTIONS,
        text_format=EvidenceList,
    )
    parsed = response.output_parsed
    if parsed is None:
        log.warning("No parsable evidence returned for claim %r", claim_text)
        return []

    items: List[EvidenceItem] = []
    seen = set()
    for ev in parsed.evidences:
        text, url = ev.evidence_text.strip(), ev.source_url.strip()
        if not text or (url, text) in seen or url in exclude:
            continue
        seen.add((url, text))
        items.append(EvidenceItem(
            source_title=ev.source_title.strip()[:255],  # DB column is VARCHAR(255)
            source_url=url,
            evidence_text=text,
            relation=ev.relation,
        ))
        if len(items) >= MAX_EVIDENCE:
            break
    return items


if __name__ == "__main__":
    # Manual test: python -m backend.service.llm_websearch
    for item in retrieve_evidence("Python was first released in 1999."):
        print(item.model_dump())