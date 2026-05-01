from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from agentic_rag.vector_store import RetrievedChunk, all_chunks

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class BM25Index:
    bm25: BM25Okapi
    chunks: list[RetrievedChunk]

    def query(self, text: str, top_k: int) -> list[RetrievedChunk]:
        scores = self.bm25.get_scores(_tokenize(text))
        ranked = sorted(zip(scores, self.chunks), key=lambda x: x[0], reverse=True)[:top_k]
        out: list[RetrievedChunk] = []
        for s, c in ranked:
            if s <= 0:
                continue
            out.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    text=c.text,
                    source=c.source,
                    metadata=c.metadata,
                    score=float(s),
                )
            )
        return out


def build_from_corpus() -> BM25Index:
    chunks = all_chunks()
    if not chunks:
        return BM25Index(bm25=BM25Okapi([[""]]), chunks=[])
    tokenized = [_tokenize(c.text) for c in chunks]
    return BM25Index(bm25=BM25Okapi(tokenized), chunks=chunks)
