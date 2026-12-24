from __future__ import annotations

import re
import uuid
from app.ingestion.parser import ParsedPage
from app.models.schemas import DocumentChunk

HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


def chunk_pages(
    doc_id: str,
    filename: str,
    pages: list[ParsedPage],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split parsed pages into overlapping, section-aware DocumentChunks."""
    chunks: list[DocumentChunk] = []

    for page in pages:
        sections = _split_by_headings(page.text)
        for section_title, section_body in sections:
            for piece in _sliding_window_split(section_body, chunk_size, chunk_overlap):
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_id=doc_id,
                        filename=filename,
                        page=page.page_number,
                        section=section_title,
                        content=cleaned,
                    )
                )

    return chunks


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Group text under Markdown headings when present."""
    matches = list(HEADING_PATTERN.finditer(text))
    if not matches:
        return [("General", text)]

    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(("Introduction", preamble))

    for i, match in enumerate(matches):
        title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((title, f"{title}\n{body}"))

    return sections


def _sliding_window_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text on paragraph/sentence boundaries without exceeding chunk_size."""
    if len(text) <= chunk_size:
        return [text]

    step = max(chunk_size - overlap, 1)
    pieces: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking at newline or space to avoid cutting words in half
            newline_break = text.rfind("\n", start + step // 2, end)
            space_break = text.rfind(" ", start + step // 2, end)
            break_pos = newline_break if newline_break != -1 else space_break
            if break_pos > start:
                end = break_pos

        pieces.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)

    return pieces
