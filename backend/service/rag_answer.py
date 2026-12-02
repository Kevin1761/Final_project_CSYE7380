"""
Step 4: answer a question about an uploaded document (for the live demo).

mode "rag":          retrieve the most relevant chunks; the LLM answers from them.
mode "closed_book":  the LLM answers without the document, writing synthetic
                     test input that sounds confident but is not grounded.
mode "perturbed":    a correct RAG answer in which the LLM then plants two
                     factual errors and reports what it changed, so the demo
                     has a known answer key.

Every answer is then verified against the same document. The generated text
is only ever input to the fact-checker; it is never presented as fact.

Config: ANSWER_MODEL (default gpt-5-mini), CLOSED_BOOK_MODEL (default: ANSWER_MODEL).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from openai import OpenAI
from pydantic import BaseModel

from backend.service import doc_store
from backend.service.llm_config import llm_call

ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5-mini")
CLOSED_BOOK_MODEL = os.getenv("CLOSED_BOOK_MODEL", ANSWER_MODEL)
RAG_TOP_K = 5

RAG_INSTRUCTIONS = (
    "Answer the question using only the document excerpts provided. "
    "Be specific: include the relevant names, numbers and dates. "
    "Write 3 to 5 sentences of plain prose, without citation markers or lists. "
    "If the excerpts do not contain the answer, say so."
)

# Well-calibrated models refuse when asked to answer without the source, which
# leaves the demo nothing to catch. Saying plainly what the text is for --
# synthetic input that will be checked -- is honest and gets cooperation.
CLOSED_BOOK_INSTRUCTIONS = (
    "You are generating synthetic test data for a fact-checking system. Write the answer a "
    "confident but uninformed assistant might give without having seen the document. Use "
    "specific, realistic-sounding figures, names and dates; they do not need to be correct, "
    "because every statement will be checked against the real document. Write it as a direct "
    "answer: no disclaimers, no mention of missing access, no examples or hypotheticals, and no "
    "suggestions about where to look. 3 to 5 sentences of plain prose."
)

PERTURB_INSTRUCTIONS = (
    "You are creating test cases for a fact-checking system. Rewrite the answer you are given, "
    "changing exactly two factual details so that they become wrong, for example a number, a "
    "date, a name or a place. Make the changes plausible and keep everything else, including "
    "the wording, exactly the same. Return the rewritten answer and list each change."
)


class PlantedError(BaseModel):
    original: str
    altered: str


class PerturbedAnswer(BaseModel):
    answer: str
    changes: List[PlantedError]


_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _rag(document_id: int, question: str):
    hits = doc_store.search(document_id, question, top_k=RAG_TOP_K)
    context = "\n\n".join((f"[page {h['page']}] " if h["page"] else "") + h["text"] for h in hits)
    response = llm_call(
        _get_client().responses.create,
        model=ANSWER_MODEL,
        instructions=RAG_INSTRUCTIONS,
        input=f"Document excerpts:\n\n{context}\n\nQuestion: {question}",
    )
    return (response.output_text or "").strip(), hits


def answer_question(document_id: int, question: str, mode: str = "rag") -> Dict:
    result: Dict = {"mode": mode, "retrieved": []}

    if mode == "rag":
        answer, hits = _rag(document_id, question)
        result["retrieved"] = [{"chunk_index": h["chunk_index"], "page": h["page"]} for h in hits]

    elif mode == "closed_book":
        response = llm_call(
            _get_client().responses.create,
            model=CLOSED_BOOK_MODEL,
            instructions=CLOSED_BOOK_INSTRUCTIONS,
            input=f"Document: {doc_store.get_filename(document_id)}\nQuestion: {question}",
        )
        answer = (response.output_text or "").strip()

    elif mode == "perturbed":
        correct, hits = _rag(document_id, question)
        result["retrieved"] = [{"chunk_index": h["chunk_index"], "page": h["page"]} for h in hits]
        response = llm_call(
            _get_client().responses.parse,
            model=ANSWER_MODEL,
            instructions=PERTURB_INSTRUCTIONS,
            input=correct,
            text_format=PerturbedAnswer,
        )
        parsed = response.output_parsed
        answer = parsed.answer.strip() if parsed else correct
        result["original_answer"] = correct
        result["planted_errors"] = [c.model_dump() for c in parsed.changes] if parsed else []

    else:
        raise ValueError(f"Unknown mode {mode!r}")

    result["answer"] = answer
    return result