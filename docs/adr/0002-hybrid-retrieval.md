# ADR-0002 — Hybrid retrieval via reciprocal rank fusion

**Status:** Accepted
**Date:** 2026-05-01

## Context

Dense retrieval (bi-encoder embeddings) handles paraphrase and semantic similarity well but misses queries with rare keywords (e.g., "CUDA kernel", specific framework names). Sparse retrieval (BM25) catches lexical matches but misses semantic restatement. JDs and resumes contain both kinds of signal — exact tech stack tokens AND high-level capability descriptions — so neither alone is enough.

## Options

1. **Dense only** — simplest. Likely misses rare keyword matches.
2. **Sparse only** — fast, but misses semantic similarity.
3. **Linear combination of normalized scores** — weight α between dense and sparse. Simple but score normalization is fragile across collections.
4. **Reciprocal rank fusion (RRF)** — combine by rank position rather than raw score: `rrf_score(d) = Σ 1/(k + rank_i(d))`. Score-free, robust, well-studied.
5. **Learned fusion** — train a small model to combine. Overkill for v1; revisit when we have user feedback signal.

## Decision

Use **RRF** (option 4) with k=60 for v1. Re-evaluate after M2 ablation.

## Rationale

- RRF is robust to score-scale differences between BM25 and cosine similarity, which avoids the calibration headache of option 3.
- Single hyperparameter (k=60) with a well-known good default from the original paper.
- Easy to extend: a third retriever (e.g., a future fine-tuned dense model) just gets added to the fusion sum.
- We will measure dense-only vs hybrid vs hybrid+rerank in M2 — the ADR will get updated with concrete numbers.

## Consequences

- We commit to running both BM25 and dense retrieval on every query — roughly 2× retrieval-stage latency. Mitigated by parallelizing the two retrievers.
- BM25 needs the corpus in memory (rank_bm25 limitation). Acceptable up to ~100k chunks; beyond that we'd need to swap to a real search engine.
