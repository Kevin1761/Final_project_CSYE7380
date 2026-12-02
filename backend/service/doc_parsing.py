"""
Turn uploaded files, and PDF web sources, into plain text page by page.

Supported: PDF (text layer), TXT, MD, DOCX. Scanned PDFs have no text layer
and need OCR first; they are rejected with a clear message.
"""
from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "300"))

Page = Tuple[Optional[int], str]  # (page number or None, text)


class UnsupportedDocument(ValueError):
    """The file can't be turned into text (wrong type, no text layer, encrypted...)."""


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join words hyphenated across lines
    text = re.sub(r"[ \t\f\v]+", " ", text)
    return text.strip()


def pdf_pages(data: bytes, max_pages: int = MAX_PDF_PAGES) -> List[Page]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnsupportedDocument("This PDF is password-protected.")
    except UnsupportedDocument:
        raise
    except Exception as exc:
        raise UnsupportedDocument(f"Could not read this PDF ({exc}).") from exc

    pages: List[Page] = []
    for i in range(min(len(reader.pages), max_pages)):
        try:
            text = reader.pages[i].extract_text() or ""
        except Exception:
            text = ""
        text = _clean(text)
        if text:
            pages.append((i + 1, text))
    return pages


def text_pages(data: bytes) -> List[Page]:
    for encoding in ("utf-8-sig", "gb18030", "latin-1"):
        try:
            return [(None, _clean(data.decode(encoding)))]
        except UnicodeDecodeError:
            continue
    raise UnsupportedDocument("Could not decode this text file.")


def docx_pages(data: bytes) -> List[Page]:
    try:
        import docx  # python-docx
    except ImportError as exc:
        raise UnsupportedDocument("DOCX support needs `pip install python-docx`.") from exc
    document = docx.Document(io.BytesIO(data))
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    return [(None, _clean("\n".join(paragraphs)))]


def parse_document(filename: str, data: bytes) -> List[Page]:
    ext = Path(filename or "").suffix.lower()
    if ext == ".pdf":
        pages = pdf_pages(data)
    elif ext in (".txt", ".md", ".markdown"):
        pages = text_pages(data)
    elif ext == ".docx":
        pages = docx_pages(data)
    else:
        raise UnsupportedDocument(f"Unsupported file type '{ext or filename}'. Use PDF, TXT, MD or DOCX.")
    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise UnsupportedDocument("No text found in this file. A scanned PDF needs OCR first.")
    return pages