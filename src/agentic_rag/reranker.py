"""Cross-encoder reranker (second-stage retrieval).

Bi-encoder retrievers (dense + BM25) are fast but limited: they encode query and
document independently. A cross-encoder reads (query, doc) jointly and gives a
much sharper relevance score. We use it on the top-N from first-stage retrieval
to lift hit@k at small additional cost.
"""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import CrossEncoder

from agentic_rag.config import settings
from agentic_rag.embedder import _pick_device
from agentic_rag.logging import get_logger
from agentic_rag.vector_store import RetrievedChunk

log = get_logger(__name__)


@lru_cache(maxsize=2)
def get_reranker(name: str | None = None) -> CrossEncoder:
    name = name or settings.reranker_model
    device = _pick_device()
    log.info(f"Loading reranker {name} on {device}")
    return CrossEncoder(name, device=device, max_length=512)


def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Score every (query, candidate) pair with a cross-encoder, return top_k."""
    if not candidates:
        return []
    top_k = top_k or settings.rerank_top_k
    model = get_reranker()
    pairs = [(query, c.text) for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False)

    rescored: list[RetrievedChunk] = []
    for c, s in zip(candidates, scores):
        rescored.append(
            RetrievedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                text=c.text,
                source=c.source,
                metadata=c.metadata,
                score=float(s),
            )
        )
    rescored.sort(key=lambda x: x.score, reverse=True)
    return rescored[:top_k]
