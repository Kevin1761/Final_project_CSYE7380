"""
Shared text helpers: sentence splitting and sliding windows.

Works for both English and Chinese text. Kept free of heavy dependencies so
any module can import it.
"""
from __future__ import annotations

import re
from typing import List

# Split after . ! ? when followed by whitespace and a likely sentence start,
# after Chinese sentence punctuation, or on line breaks.
_SENT_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[“])"
    r"|(?<=[。！？；])"
    r"|\s*\n+\s*"
)


def split_sentences(text: str) -> List[str]:
    """Split text into sentences. Returns [] for empty input."""
    if not text or not text.strip():
        return []
    parts = _SENT_BOUNDARY.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def sliding_windows(sentences: List[str], size: int, stride: int = 1) -> List[str]:
    """Join consecutive sentences into overlapping windows of `size` sentences."""
    if not sentences:
        return []
    size = max(1, size)
    if len(sentences) <= size:
        return [" ".join(sentences)]
    return [
        " ".join(sentences[i:i + size])
        for i in range(0, len(sentences) - size + 1, max(1, stride))
    ]


def char_windows(sentences: List[str], min_chars: int, max_chars: int = 1000, step: int = 1) -> List[str]:
    """Windows that start at a sentence and grow until they reach `min_chars`.

    Unlike fixed sentence counts, this stays meaningful on pages that split
    into many tiny fragments (tables, lists, navigation), where a "sentence"
    can be a single date or a lone ".".
    """
    windows: List[str] = []
    n = len(sentences)
    for i in range(0, n, max(1, step)):
        parts, length, j = [], 0, i
        while j < n and length < min_chars:
            parts.append(sentences[j])
            length += len(sentences[j]) + 1
            j += 1
        window = " ".join(parts)[:max_chars]
        if not windows or windows[-1] != window:
            windows.append(window)
        if j >= n:
            break  # later windows would be shorter subsets of this one
    return windows


def make_windows(text: str, size: int = 3) -> List[str]:
    """Split text into overlapping windows of up to `size` sentences."""
    return sliding_windows(split_sentences(text), size=size, stride=max(1, size - 1))


# ---------- locating a snippet in the original text (for highlighting) ----------

_EQUIVALENT = {"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "\u00a0": " "}


def _normalize_with_map(text: str):
    """Lowercase, unify quotes/dashes and collapse whitespace, remembering where
    each normalized character came from in the original."""
    chars, index = [], []
    prev_space = False
    for i, ch in enumerate(text):
        ch = _EQUIVALENT.get(ch, ch)
        if ch.isspace():
            if prev_space or not chars:
                continue
            ch, prev_space = " ", True
        else:
            prev_space = False
        chars.append(ch.lower())
        index.append(i)
    return "".join(chars), index


def sentence_spans(text: str) -> List[tuple]:
    """(start, end) of each sentence in `text`, using the same boundaries as split_sentences."""
    spans, pos = [], 0
    for m in _SENT_BOUNDARY.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    result = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            result.append((s, e))
    return result


def locate_span(text: str, snippet: str, start: int = 0):
    """Find `snippet` in `text` and return (start, end), or None.

    Tries an exact match (from `start`, then anywhere), then a match that
    ignores case, whitespace, quote and dash differences, then the most
    similar sentence if it is close enough.
    """
    snippet = (snippet or "").strip()
    if not text or not snippet:
        return None

    i = text.find(snippet, start)
    if i < 0:
        i = text.find(snippet)
    if i >= 0:
        return i, i + len(snippet)

    norm_text, index = _normalize_with_map(text)
    norm_snip, _ = _normalize_with_map(snippet)
    if norm_snip:
        norm_start = next((k for k, orig in enumerate(index) if orig >= start), 0)
        j = norm_text.find(norm_snip, norm_start)
        if j < 0:
            j = norm_text.find(norm_snip)
        if j >= 0:
            return index[j], index[j + len(norm_snip) - 1] + 1

    from difflib import SequenceMatcher

    best = None
    for s, e in sentence_spans(text):
        ratio = SequenceMatcher(None, snippet.lower(), text[s:e].lower()).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, s, e)
    if best and best[0] >= 0.6:
        return best[1], best[2]
    return None