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