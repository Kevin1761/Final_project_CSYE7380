"""
Step 4: answer a question about an uploaded document (for the live demo).

mode "rag":          retrieve the most relevant chunks; the LLM answers from them.
mode "closed_book":  the LLM answers without seeing the document -- the classic
                     setting for invented numbers and facts.

Both answers are then verified against the same document, which makes the
difference between grounded and ungrounded generation visible.

Config: ANSWER_MODEL (default gpt-5-mini).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

from openai import OpenAI

from backend.service import doc_store

ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5-mini")
RAG_TOP_K = 5

RAG_INSTRUCTIONS = (
    "Answer the question using only the document excerpts provided. "
    "Be specific: include the relevant names, numbers and dates. "
    "Write 3 to 5 sentences of plain prose, without citation markers or lists. "
    "If the excerpts do not contain the answer, say so."
)

CLOSED_BOOK_INSTRUCTIONS = (
    "You do not have the document itself; answer from general knowledge as best you can. "
    "Be specific: include names, numbers and dates. "
    "Write 3 to 5 sentences of plain prose, without citation markers or lists."
)

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def answer_question(document_id: int, question: str, mode: str = "rag") -> Dict:
    if mode == "rag":
        hits = doc_store.search(document_id, question, top_k=RAG_TOP_K)
        context = "\n\n".join(
            (f"[page {h['page']}] " if h["page"] else "") + h["text"] for h in hits
        )
        prompt = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"
        instructions = RAG_INSTRUCTIONS
    elif mode == "closed_book":
        hits = []
        prompt = f"Document: {doc_store.get_filename(document_id)}\nQuestion: {question}"
        instructions = CLOSED_BOOK_INSTRUCTIONS
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    response = _get_client().responses.create(model=ANSWER_MODEL, instructions=instructions, input=prompt)
    return {
        "answer": (response.output_text or "").strip(),
        "mode": mode,
        "retrieved": [{"chunk_index": h["chunk_index"], "page": h["page"]} for h in hits],
    }