"""Baseline (non-agentic) RAG pipeline: retrieve once, generate once.

Retrieval mode is configurable so ablation studies can reuse the same path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from agentic_rag.llm import LLMResult, generate
from agentic_rag.retriever import FusedChunk, Mode, retrieve


@dataclass
class RAGTrace:
    question: str
    retrieved: list[FusedChunk]
    answer: str
    llm: LLMResult
    latency_s: float
    mode: Mode

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "retrieved": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "score": c.score,
                    "rrf_score": c.rrf_score,
                    "dense_rank": c.dense_rank,
                    "bm25_rank": c.bm25_rank,
                }
                for c in self.retrieved
            ],
            "answer": self.answer,
            "usage": {
                "input_tokens": self.llm.input_tokens,
                "output_tokens": self.llm.output_tokens,
                "cache_read_tokens": self.llm.cache_read_tokens,
                "cache_creation_tokens": self.llm.cache_creation_tokens,
                "cost_usd": round(self.llm.cost_usd(), 6),
            },
            "latency_s": round(self.latency_s, 3),
        }


def answer(
    question: str,
    top_k: int | None = None,
    mode: Mode = "hybrid",
    extra_chunks: list[FusedChunk] | None = None,
    exclude_doc_ids: set[str] | None = None,
) -> RAGTrace:
    t0 = time.perf_counter()
    retrieved = retrieve(question, mode=mode, top_k=top_k)
    if exclude_doc_ids:
        retrieved = [c for c in retrieved if c.doc_id not in exclude_doc_ids]
    if extra_chunks:
        retrieved = list(extra_chunks) + retrieved
    contexts = [
        {"chunk_id": c.chunk_id, "source": c.source, "text": c.text}
        for c in retrieved
    ]
    llm = generate(question, contexts)
    return RAGTrace(
        question=question,
        retrieved=retrieved,
        answer=llm.text,
        llm=llm,
        latency_s=time.perf_counter() - t0,
        mode=mode,
    )
