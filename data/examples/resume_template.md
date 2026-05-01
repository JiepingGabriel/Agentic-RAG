# Resume — Candidate Template

> Replace with your own resume. The structure below is a template the chunker / retriever can index. Add bullet-level evidence under each project so retrieval can ground claims at the bullet level.

## Summary

ML engineer with N years building production systems across NLP, search, and recommendation. Comfortable owning a stack end-to-end: data pipelines, model training, evaluation, online serving, and on-call.

## Experience

### Senior ML Engineer — Acme AI (2023 — present)
- Built a multi-stage retrieval system for the customer-support assistant: BM25 + dense bi-encoder, fused via reciprocal rank fusion, then a cross-encoder reranker. Lifted hit@5 from 0.62 to 0.81 on the held-out eval set.
- Designed the offline evaluation harness: 800-example human-labeled set with quarterly rotation to prevent overfitting. Ran weekly regression sweeps in CI.
- Optimized inference cost: introduced prompt caching for the system prompt and tool schemas, reducing $/query by 78% on cached requests.
- Owned the on-call rotation for the inference platform; cut p99 latency from 4.2s to 1.8s by parallelizing retrieval stages.

### ML Engineer — Beta Recommendations (2021 — 2023)
- Trained learning-to-rank models for the homepage feed (LightGBM with click + dwell features). Drove a 4.1% lift in click-through rate via online A/B test.
- Built feature pipelines on Spark; reduced freshness lag from 6h to 30 minutes.
- Wrote internal docs on evaluation methodology that became the team's onboarding reference.

### Software Engineer — Gamma Apps (2019 — 2021)
- Backend engineer on a payments service. Owned the reconciliation pipeline and the PCI-compliance audit.
- Migrated services from monolith to gRPC microservices; reduced p50 latency by 35%.

## Side projects

- **Agentic RAG** (2026, this repo) — agent that helps candidates analyze JDs, research companies, and tailor resumes. Hybrid retrieval, tool-use agent loop, evaluation harness with hit@k / MRR / faithfulness, fine-tuned router for cost reduction.

## Education

- M.S. Computer Science — University X (2019), thesis on neural ranking.
- B.S. Computer Science — University Y (2017).

## Skills

- **Languages:** Python, Go, SQL.
- **ML:** PyTorch, Hugging Face transformers, sentence-transformers, scikit-learn, LightGBM.
- **Infra:** Kubernetes, gRPC, Postgres, Redis, Spark, Airflow.
- **LLM tooling:** Anthropic & OpenAI APIs, prompt caching, tool use, RAG, evaluation harnesses.
- **Vector stores:** Pinecone, Chroma, Qdrant.
