"""
Step 4: uploaded documents as an evidence source (RAG retrieval).

Files are split into chunks of about CHUNK_CHARS characters, embedded with a
sentence-transformer (BERT-family encoder) and stored in MySQL. To find
evidence for a claim:
  1. cosine similarity between the claim and every chunk -> top candidates;
  2. a cross-encoder (also BERT-family) re-ranks them. It reads claim and
     chunk together, which is much more precise than comparing two separate
     embeddings, but too slow to run on every chunk -- hence two stages.

Vectors are compared in NumPy. A course-sized document (hundreds of chunks)
searches in milliseconds; a vector database (FAISS, pgvector) only pays off
with many large documents.

Config (environment variables):
    EMBEDDING_MODEL  default sentence-transformers/all-MiniLM-L6-v2 (English)
    RERANK_MODEL     default cross-encoder/ms-marco-MiniLM-L-6-v2 (English)
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import select

from backend.service.doc_parsing import parse_document
from backend.service.text_utils import split_sentences
from practice.database import SessionLocal
from practice.models import Document, DocumentChunk

log = logging.getLogger(__name__)

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_CHARS = 700
MAX_CHUNK_CHARS = 2000
N_CANDIDATES = 20

_lock = threading.Lock()
_embedder = None
_reranker = None
_cache: Dict[int, Tuple[str, List[Dict], np.ndarray]] = {}


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        log.info("Loading embedding model %s", EMBED_MODEL)
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        log.info("Loading re-ranker %s", RERANK_MODEL)
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def _embed(texts: List[str]) -> np.ndarray:
    with _lock:
        vecs = _get_embedder().encode(
            texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
    return np.asarray(vecs, dtype=np.float32)


def pack_sentences(sentences: List[str], target: int = CHUNK_CHARS, overlap: int = 1) -> List[str]:
    """Group sentences into chunks of about `target` characters.

    Consecutive chunks share `overlap` sentences so a fact that straddles a
    boundary is still found whole in one chunk.
    """
    chunks: List[str] = []
    current: List[str] = []
    length, fresh = 0, 0  # fresh = sentences not yet emitted in any chunk
    for sentence in sentences:
        current.append(sentence)
        length += len(sentence) + 1
        fresh += 1
        if length >= target:
            chunks.append(" ".join(current)[:MAX_CHUNK_CHARS])
            current = current[-overlap:] if overlap else []
            length = sum(len(s) + 1 for s in current)
            fresh = 0
    if fresh:
        tail = " ".join(current)
        if chunks and len(tail) < target // 4:
            chunks[-1] = (chunks[-1] + " " + " ".join(current[-fresh:]))[:MAX_CHUNK_CHARS]
        else:
            chunks.append(tail[:MAX_CHUNK_CHARS])
    return chunks


def chunk_pages(pages) -> List[Dict]:
    chunks = []
    for page, text in pages:
        for chunk in pack_sentences(split_sentences(text)):
            chunks.append({"page": page, "text": chunk})
    return chunks


def ingest(filename: str, data: bytes) -> Dict:
    """Parse, chunk, embed and store a document. Returns its summary."""
    pages = parse_document(filename, data)
    chunks = chunk_pages(pages)
    vectors = _embed([c["text"] for c in chunks])

    with SessionLocal() as session:
        doc = Document(
            filename=(filename or "document")[:255],
            n_pages=sum(1 for p, _ in pages if p is not None) or None,
            n_chunks=len(chunks),
            n_chars=sum(len(t) for _, t in pages),
            embed_model=EMBED_MODEL,
        )
        session.add(doc)
        session.flush()  # assigns document_id
        session.add_all([
            DocumentChunk(
                document_id=doc.document_id,
                chunk_index=i,
                page=c["page"],
                text=c["text"],
                embedding=vectors[i].tobytes(),
            )
            for i, c in enumerate(chunks)
        ])
        session.commit()
        log.info("Ingested %s as document %s (%d chunks)", filename, doc.document_id, len(chunks))
        return document_summary(doc)


def document_summary(doc: Document) -> Dict:
    return {
        "document_id": doc.document_id,
        "filename": doc.filename,
        "n_pages": doc.n_pages,
        "n_chunks": doc.n_chunks,
        "n_chars": doc.n_chars,
        "created_at": doc.created_at,
    }


def _load(document_id: int) -> Tuple[str, List[Dict], np.ndarray]:
    if document_id in _cache:
        return _cache[document_id]
    with SessionLocal() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            raise KeyError(f"Document {document_id} not found")
        if doc.embed_model != EMBED_MODEL:
            raise ValueError(
                f"Document {document_id} was embedded with {doc.embed_model}, but EMBEDDING_MODEL "
                f"is {EMBED_MODEL}. Upload it again or switch the model back."
            )
        rows = session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id).order_by(DocumentChunk.chunk_index)
        ).all()
        chunks = [
            {"chunk_id": r.chunk_id, "chunk_index": r.chunk_index, "page": r.page, "text": r.text}
            for r in rows
        ]
        matrix = (
            np.vstack([np.frombuffer(r.embedding, dtype=np.float32) for r in rows])
            if rows else np.zeros((0, 1), dtype=np.float32)
        )
        _cache[document_id] = (doc.filename, chunks, matrix)
    return _cache[document_id]


def get_filename(document_id: int) -> str:
    return _load(document_id)[0]


def search(document_id: int, query: str, top_k: int = 3) -> List[Dict]:
    """The `top_k` chunks of a document most relevant to `query`, best first."""
    filename, chunks, matrix = _load(document_id)
    if not chunks or not query.strip():
        return []
    q = _embed([query])[0]
    sims = matrix @ q
    candidates = np.argsort(-sims)[:N_CANDIDATES]

    with _lock:
        scores = np.asarray(_get_reranker().predict([(query, chunks[i]["text"]) for i in candidates]))
    order = np.argsort(-scores)[:top_k]

    results = []
    for j in order:
        i = int(candidates[j])
        hit = dict(chunks[i])
        hit.update(filename=filename, similarity=round(float(sims[i]), 4), rerank_score=round(float(scores[j]), 4))
        results.append(hit)
    return results


def warm_up() -> None:
    """Load both models now instead of on the first request."""
    _get_embedder()
    _get_reranker()