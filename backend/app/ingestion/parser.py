from __future__ import annotations

import io
from dataclasses import dataclass
from pypdf import PdfReader


@dataclass
class ParsedPage:
    """Extracted text from a single page or section of a document."""

    page_number: int
    text: str


def parse_document(filename: str, raw_bytes: bytes) -> list[ParsedPage]:
    """Parse PDF, Markdown, or plain text bytes into page-level segments."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[ParsedPage] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append(ParsedPage(page_number=idx, text=extracted))
        return pages

    if lower.endswith((".md", ".markdown", ".txt")):
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        return [ParsedPage(page_number=1, text=text)] if text else []

    raise ValueError(f"Unsupported file type for '{filename}'. Supported: .pdf, .md, .txt")
