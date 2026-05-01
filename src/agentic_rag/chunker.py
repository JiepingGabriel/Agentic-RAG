from dataclasses import dataclass
from pathlib import Path

import tiktoken

from agentic_rag.config import settings

_encoder = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    metadata: dict


def _split_on_separators(text: str) -> list[str]:
    """Split greedily on paragraph then sentence boundaries."""
    parts: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        # Further split very long paragraphs by sentence-ish boundary
        if len(_encoder.encode(paragraph)) > settings.chunk_size_tokens * 1.5:
            for sent in paragraph.replace("\n", " ").split(". "):
                sent = sent.strip()
                if sent:
                    parts.append(sent if sent.endswith(".") else sent + ".")
        else:
            parts.append(paragraph)
    return parts


def chunk_text(
    text: str,
    doc_id: str,
    source: str,
    metadata: dict | None = None,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    chunk_size = chunk_size or settings.chunk_size_tokens
    overlap = overlap or settings.chunk_overlap_tokens
    metadata = metadata or {}

    parts = _split_on_separators(text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0

    def flush(idx: int) -> None:
        nonlocal buf, buf_tokens
        if not buf:
            return
        text_out = "\n\n".join(buf)
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}::{idx}",
                doc_id=doc_id,
                text=text_out,
                source=source,
                metadata=dict(metadata),
            )
        )
        # Carry the tail tokens as overlap context
        if overlap > 0 and buf:
            tail = buf[-1]
            buf = [tail]
            buf_tokens = len(_encoder.encode(tail))
        else:
            buf = []
            buf_tokens = 0

    for part in parts:
        part_tokens = len(_encoder.encode(part))
        if buf_tokens + part_tokens > chunk_size and buf:
            flush(len(chunks))
        buf.append(part)
        buf_tokens += part_tokens

    flush(len(chunks))
    return chunks


def chunk_file(path: Path, metadata: dict | None = None) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    doc_id = path.stem
    return chunk_text(text, doc_id=doc_id, source=str(path), metadata=metadata or {})
