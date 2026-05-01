"""Hybrid retrieval via reciprocal rank fusion. See docs/adr/0002-hybrid-retrieval.md."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from agentic_rag.bm25 import BM25Index, build_from_corpus
from agentic_rag.config import settings
from agentic_rag.vector_store import RetrievedChunk, query as dense_query


@dataclass
class FusedChunk(RetrievedChunk):
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


@lru_cache(maxsize=1)
def _bm25() -> BM25Index:
    return build_from_corpus()


def reset_caches() -> None:
    _bm25.cache_clear()


def _rrf(rank: int, k: int) -> float:
    return 1.0 / (k + rank)


def hybrid_query(
    text: str,
    top_k: int | None = None,
    rrf_k: int | None = None,
) -> list[FusedChunk]:
    top_k = top_k or settings.top_k
    rrf_k = rrf_k or settings.rrf_k

    dense = dense_query(text, top_k=top_k)
    sparse = _bm25().query(text, top_k=top_k)

    fused: dict[str, FusedChunk] = {}
    for rank, c in enumerate(dense):
        fused[c.chunk_id] = FusedChunk(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            text=c.text,
            source=c.source,
            metadata=c.metadata,
            score=c.score,
            rrf_score=_rrf(rank, rrf_k),
            dense_rank=rank,
        )
    for rank, c in enumerate(sparse):
        if c.chunk_id in fused:
            fused[c.chunk_id].rrf_score += _rrf(rank, rrf_k)
            fused[c.chunk_id].bm25_rank = rank
        else:
            fused[c.chunk_id] = FusedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                text=c.text,
                source=c.source,
                metadata=c.metadata,
                score=c.score,
                rrf_score=_rrf(rank, rrf_k),
                bm25_rank=rank,
            )

    ranked = sorted(fused.values(), key=lambda x: x.rrf_score, reverse=True)
    return ranked[:top_k]
