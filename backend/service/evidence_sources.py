"""
Where evidence comes from: the web (LLM search) or an uploaded document (RAG).

Both return the same item dicts, so the rest of the pipeline does not care
where an item came from:
    {"kind": "web" | "document", "source_title", "source_url", "evidence_text",
     "relation", "chunk_id", "page"}

Items with empty text are never returned, which keeps evidence lists aligned
one-to-one with their verification signals.

query and exclude_* let the re-retrieval agent search again from a different
angle without getting the same sources back.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

MAX_DOC_EVIDENCE = int(os.getenv("MAX_DOC_EVIDENCE", "3"))


def web_items(claim_text: str, query: Optional[str] = None, exclude_urls: Iterable[str] = ()) -> List[Dict]:
    from backend.service.llm_websearch import retrieve_evidence  # lazy: needs the OpenAI SDK

    return [
        {"kind": "web", "source_title": ev.source_title, "source_url": ev.source_url,
         "evidence_text": ev.evidence_text, "relation": ev.relation, "chunk_id": None, "page": None}
        for ev in retrieve_evidence(claim_text, query=query, exclude_urls=exclude_urls)
        if ev.evidence_text.strip()
    ]


def document_items(document_id: int, query: str, exclude_chunk_ids: Iterable[int] = ()) -> List[Dict]:
    from backend.service import doc_store  # lazy: loads embedding models on first use

    exclude = set(exclude_chunk_ids)
    hits = doc_store.search(document_id, query, top_k=MAX_DOC_EVIDENCE + len(exclude))
    items = []
    for hit in hits:
        if hit["chunk_id"] in exclude or not hit["text"].strip():
            continue
        title = f"{hit['filename']}, page {hit['page']}" if hit["page"] else hit["filename"]
        items.append({"kind": "document", "source_title": title[:255], "source_url": None,
                      "evidence_text": hit["text"], "relation": None,
                      "chunk_id": hit["chunk_id"], "page": hit["page"]})
        if len(items) >= MAX_DOC_EVIDENCE:
            break
    return items


def find_evidence(
    claim_text: str,
    document_id: Optional[int],
    query: Optional[str] = None,
    seen: Iterable[Dict] = (),
) -> List[Dict]:
    """New evidence for a claim, skipping the sources in `seen`."""
    seen = list(seen)
    if document_id:
        return document_items(document_id, query or claim_text,
                              [it["chunk_id"] for it in seen if it.get("chunk_id") is not None])
    return web_items(claim_text, query, [it["source_url"] for it in seen if it.get("source_url")])
