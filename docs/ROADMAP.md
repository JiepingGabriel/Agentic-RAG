# Roadmap

Each milestone has a single headline metric. We do not move to the next milestone until the current one's metric is locked in.

## M1 — Baseline RAG (in progress)

**Headline:** establish hit@5 baseline on eval set.

- [x] Project skeleton + PRD
- [x] Sample corpus (3 JDs + resume template)
- [x] Eval set (jsonl, ~10 examples)
- [x] Chunker (recursive, token-aware)
- [x] Dense retrieval (sentence-transformers + Chroma)
- [x] BM25 sparse retrieval
- [x] Hybrid via reciprocal rank fusion
- [x] Generator with citations (Claude + prompt caching)
- [x] CLI (`scripts/ingest.py`, `scripts/ask.py`)
- [ ] Eval harness reports hit@5, MRR, latency, cost
- [ ] First eval run committed to `eval_results/m1.json`

## M2 — Reranker + ablation (in progress)

**Headline:** report hit@5 lift from reranker, with cost/latency tradeoff.

- [x] Wire `bge-reranker-v2-m3` cross-encoder (`src/agentic_rag/reranker.py`)
- [x] Unified `retrieve(mode=...)` switch over `dense` / `bm25` / `hybrid` / `hybrid_rerank`
- [x] Ablation script (`scripts/ablation.py`) emits markdown table + JSON report
- [ ] First ablation run committed (`docs/EVAL.md` populated)
- [ ] Notebook: `notebooks/01_retrieval_ablation.ipynb` for plots

## M3 — Agent loop (tool use + self-reflection) (in progress)

**Headline:** faithfulness improvement on ambiguous / multi-hop queries.

- [x] Tool-use ReAct loop (`retrieve`, `reflect`, `answer`)
- [x] Hard eval set (`data/eval/eval_set_hard.jsonl`) — multi-hop, gap analysis, refusal
- [x] Comparison script (`scripts/compare.py`) — baseline vs agent side-by-side
- [ ] First comparison run committed (numbers in `docs/EVAL.md`)
- [x] Trace viewer (Streamlit) showing each step's input/output/cost (`app/streamlit_app.py`)
- [x] [Case study](CASE_STUDY.md): agent critiques the author's resume; controlled before/after with cited transformations

## M4 — Fine-tuned router

**Headline:** cost reduction with no quality regression.

- [ ] Synthesize router training data (use Claude to label query → {no_rag, single_hop, multi_hop, web})
- [ ] Fine-tune DistilBERT or Qwen-0.5B router
- [ ] Replace LLM-based routing with classifier
- [ ] Report: cost per query before/after, p50/p95 latency

## M5 — Hosted demo + write-up

**Headline:** shareable URL + technical blog post.

- [ ] Streamlit UI with trace + citations panel
- [ ] Deploy to HF Spaces or Render
- [ ] Technical blog post (English + Chinese)
- [ ] 3-minute video demo at top of README
