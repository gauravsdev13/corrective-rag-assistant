from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import ParsedPage


def test_chunk_pages_preserves_headings_and_metadata():
    pages = [
        ParsedPage(
            page_number=2,
            text="# Retrieval\nHybrid search combines BM25 and dense vectors.\n\n## Reranking\nCross-encoders score query-document pairs.",
        )
    ]
    chunks = chunk_pages(doc_id="doc-1", filename="guide.md", pages=pages, chunk_size=200)

    assert len(chunks) >= 2
    assert all(c.doc_id == "doc-1" for c in chunks)
    assert all(c.filename == "guide.md" for c in chunks)
    assert all(c.page == 2 for c in chunks)
    assert chunks[0].section == "Retrieval"
    assert chunks[1].section == "Reranking"
