"""In-session resume / document handling for the Streamlit UI.

Visitors can upload a resume that lives only in `st.session_state` — it is
never written to disk and never enters the persistent index. At query time
the resume is chunked in memory and injected as forced top-ranked chunks
alongside the persistent corpus retrieval.

Supported formats: .md / .txt (plain), .pdf (via pypdf), .docx (via python-docx).
"""

from __future__ import annotations

import io
from pathlib import Path

from agentic_rag.chunker import chunk_text
from agentic_rag.retriever import FusedChunk

SESSION_DOC_ID = "user_resume"
SESSION_JD_DOC_ID = "user_jd"

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def list_indexed_jds() -> list[tuple[str, str]]:
    """Return [(doc_id, human-readable title)] for JD-like docs in the index.

    Uses the first chunk's first non-empty line (typically the H1) as the
    title. Falls back to the doc_id. Sorted by doc_id for stable order.
    """
    from agentic_rag.vector_store import all_chunks

    by_doc: dict[str, list] = {}
    for c in all_chunks():
        if c.doc_id.startswith("jd_"):
            by_doc.setdefault(c.doc_id, []).append(c)
    out: list[tuple[str, str]] = []
    for doc_id, chunks in by_doc.items():
        chunks.sort(key=lambda c: c.chunk_id)
        first = chunks[0].text if chunks else doc_id
        title = doc_id
        for line in first.splitlines():
            stripped = line.lstrip("#").strip()
            if stripped:
                title = stripped
                break
        out.append((doc_id, title))
    return sorted(out)


def _extract_docx(data: bytes) -> str:
    """Walk the docx's body XML in document order and collect text.

    Why not use python-docx's `paragraphs` iterator? Many resumes are laid out
    inside a 1-row table (multi-column visual layout); paragraphs only sees
    top-level paragraphs and skips the body entirely. Walking the XML in
    document order also handles tables, text boxes, and headers without
    paragraph duplication from merged cells.
    """
    try:
        from docx import Document
    except ImportError as e:
        raise RuntimeError("python-docx not installed; pip install python-docx") from e

    doc = Document(io.BytesIO(data))
    body = doc.element.body
    blocks: list[str] = []
    seen: set[str] = set()

    # `iter` walks in document order. We collect one text per <w:p> by joining
    # all its <w:t> descendants, then dedupe identical adjacent paragraphs
    # (merged cells in some layouts cause repeated content).
    for paragraph in body.iter(f"{_W_NS}p"):
        texts = [t.text or "" for t in paragraph.iter(f"{_W_NS}t")]
        line = "".join(texts).strip()
        if not line:
            continue
        if line in seen:
            continue
        seen.add(line)
        blocks.append(line)

    return "\n\n".join(blocks)


def extract_text(filename: str, data: bytes) -> str:
    """Return plain text from an uploaded file. Best-effort, no exceptions for empty pages."""
    ext = Path(filename).suffix.lower()
    if ext in {".md", ".txt", ""}:
        return data.decode("utf-8", errors="replace")

    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("pypdf not installed; pip install pypdf") from e
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        return "\n\n".join(p for p in pages if p)

    if ext == ".docx":
        return _extract_docx(data)

    raise ValueError(f"Unsupported file extension: {ext}. Use .md/.txt/.pdf/.docx.")


def make_session_chunks(text: str, doc_id: str = SESSION_DOC_ID) -> list[FusedChunk]:
    """Chunk in-memory and wrap as FusedChunks with a forced-high RRF score so
    they always surface alongside the persistent retrieval."""
    if not text.strip():
        return []
    base = chunk_text(text, doc_id=doc_id, source="session-upload", metadata={"session": True})
    return [
        FusedChunk(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            text=c.text,
            source=c.source,
            metadata=c.metadata,
            score=1.0,
            rrf_score=1.0,  # ensures session chunks rank ahead of regular retrieval
        )
        for c in base
    ]
