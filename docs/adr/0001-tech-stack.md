# ADR-0001 — Tech stack

**Status:** Accepted
**Date:** 2026-05-01

## Context

We need to pick the foundational pieces: LLM provider, embedding model, vector store, and orchestration layer. The choices need to hold up under interview scrutiny — i.e., we should be able to defend them against the obvious alternatives.

## Decision

| Layer | Choice | Alternatives considered |
|---|---|---|
| LLM | Anthropic Claude (Sonnet 4.6) | OpenAI GPT-4o, local Llama 3.1 70B |
| Embeddings | `BAAI/bge-small-en-v1.5` (dev), `BAAI/bge-m3` (prod) | OpenAI `text-embedding-3-small`, Voyage |
| Sparse retrieval | `rank_bm25` | Elasticsearch, OpenSearch |
| Vector store | Chroma (persistent) | Pinecone, Weaviate, Qdrant |
| Reranker | `BAAI/bge-reranker-v2-m3` | Cohere Rerank, ColBERT |
| Agent orchestration | Claude tool use directly | LangChain, LlamaIndex |

## Rationale

**LLM — Claude.** Strong tool use, prompt caching cuts cost ~85% on stable system prompts, native citation handling. Sonnet 4.6 hits the right cost/quality point for an agent loop where we make 2–4 calls per query.

**Embeddings — bge family.** Open weights so we can self-host on GPU; competitive on MTEB; bge-m3 covers Chinese for v2 without re-architecting.

**Vector store — Chroma.** Local-first matches our privacy stance for resume PII. No server to run. We can swap to Qdrant if we outgrow it; the interface in `vector_store.py` is small enough that's a one-day migration.

**Reranker — bge-reranker.** Open weights, runs on the same GPU as embeddings. Cross-encoders consistently beat bi-encoder-only retrieval.

**Orchestration — raw Claude tool use.** LangChain adds magic that obscures what's happening; for a portfolio piece we want to *show* we understand the agent loop, not import an abstraction over it. The total agent code is < 200 lines.

## Consequences

- **Pro:** every layer is open-weights or single-provider, so we can demonstrate cost/latency math end-to-end.
- **Pro:** self-hosting embeddings + reranker on local GPU means we can show real GPU-aware engineering, not just API stitching.
- **Con:** no built-in observability (LangSmith, Phoenix). We add a thin tracing layer ourselves — net positive for understanding but more code.
- **Con:** swapping LLM provider is non-trivial because we use Anthropic-specific prompt caching and tool use shapes. Documented as a known coupling.
