"""Unified retrieval interface with switchable modes.

Modes (used by ablation):
  - "dense"          → vector store only
  - "bm25"           → BM25 only
  - "hybrid"         → RRF over dense + BM25 (default)
  - "hybrid_rerank"  → hybrid then cross-encoder reranker

See docs/adr/0002-hybrid-retrieval.md for the RRF rationale.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from agentic_rag.bm25 import BM25Index, build_from_corpus
from agentic_rag.config import settings
from agentic_rag.vector_store import RetrievedChunk, query as dense_query

Mode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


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


def _to_fused(c: RetrievedChunk, **extra) -> FusedChunk:
    return FusedChunk(
        chunk_id=c.chunk_id,
        doc_id=c.doc_id,
        text=c.text,
        source=c.source,
        metadata=c.metadata,
        score=c.score,
        **extra,
    )


def hybrid_query(
    text: str,
    top_k: int | None = None,
    rrf_k: int | None = None,
) -> list[FusedChunk]:
    """RRF over dense + BM25. Kept as a stable name; agent + pipeline use this."""
    top_k = top_k or settings.top_k
    rrf_k = rrf_k or settings.rrf_k

    dense = dense_query(text, top_k=top_k)
    sparse = _bm25().query(text, top_k=top_k)

    fused: dict[str, FusedChunk] = {}
    for rank, c in enumerate(dense):
        fused[c.chunk_id] = _to_fused(c, rrf_score=_rrf(rank, rrf_k), dense_rank=rank)
    for rank, c in enumerate(sparse):
        if c.chunk_id in fused:
            fused[c.chunk_id].rrf_score += _rrf(rank, rrf_k)
            fused[c.chunk_id].bm25_rank = rank
        else:
            fused[c.chunk_id] = _to_fused(c, rrf_score=_rrf(rank, rrf_k), bm25_rank=rank)

    ranked = sorted(fused.values(), key=lambda x: x.rrf_score, reverse=True)
    return ranked[:top_k]


def retrieve(
    text: str,
    mode: Mode = "hybrid",
    top_k: int | None = None,
    rerank_top_k: int | None = None,
    first_stage_top_k: int | None = None,
) -> list[FusedChunk]:
    """Single entrypoint used by ablation + eval.

    For 'hybrid_rerank', first_stage_top_k controls how many candidates the
    cross-encoder sees; top_k (or rerank_top_k) is the final number returned.
    """
    top_k = top_k or settings.top_k

    if mode == "dense":
        return [_to_fused(c, dense_rank=i) for i, c in enumerate(dense_query(text, top_k=top_k))]

    if mode == "bm25":
        return [_to_fused(c, bm25_rank=i) for i, c in enumerate(_bm25().query(text, top_k=top_k))]

    if mode == "hybrid":
        return hybrid_query(text, top_k=top_k)

    if mode == "hybrid_rerank":
        from agentic_rag.reranker import rerank

        first_stage = first_stage_top_k or max(top_k * 3, settings.top_k * 2)
        candidates = hybrid_query(text, top_k=first_stage)
        reranked = rerank(text, candidates, top_k=rerank_top_k or top_k)
        # Preserve fusion metadata when present
        by_id = {c.chunk_id: c for c in candidates}
        out: list[FusedChunk] = []
        for c in reranked:
            base = by_id.get(c.chunk_id)
            out.append(
                FusedChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    text=c.text,
                    source=c.source,
                    metadata=c.metadata,
                    score=c.score,
                    rrf_score=base.rrf_score if base else 0.0,
                    dense_rank=base.dense_rank if base else None,
                    bm25_rank=base.bm25_rank if base else None,
                )
            )
        return out

    raise ValueError(f"Unknown retrieval mode: {mode}")
