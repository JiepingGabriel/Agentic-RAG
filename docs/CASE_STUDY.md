# Case Study — The Tool Critiqued Its Author's Resume

> A controlled before/after experiment using the Agentic RAG system in this repo to evaluate the author's own resume against the AI Engineer JD at Anthros Labs (sample JD in [`data/corpus/jd_ai_engineer.md`](../data/corpus/jd_ai_engineer.md)). Real data from two runs, 81–84 seconds each, $0.03 USD total, on DeepSeek V4-pro.

This is not a synthetic demo. The numbers, agent steps, and verdict text below are from actual runs against the indexed corpus.

## Question

> *Compare my resume to the AI Engineer JD at Anthros Labs. List major gaps, partial matches, and strengths.*

## Run 1 — resume without the Agentic RAG project

The author's first resume version listed 2 prior projects (a Hong Kong Tour platform and a YOLOv8 quantization project) and 2 published papers. The Agentic RAG project being built was *not yet* on the resume.

**Agent execution:**

| step | tool | input |
|------|------|-------|
| #1   | `retrieve` | "AI Engineer job description requirements" |
| #2   | `retrieve` | "resume experience skills summary" |
| #3   | `retrieve` | "resume vector database LLM API production experience evaluation metrics" |
| #4   | `reflect`  | ✅ sufficient |
| #5   | `answer`   | 6 citations |

The agent did **three** retrieval rounds because it identified specific gap topics (vector DB, LLM API, production experience, evaluation) it wanted to verify against the resume one more time before answering.

**Verdict:** 4 critical gaps · 2 partial matches · 4 strong alignments
**Cost / latency:** $0.0165 · 83.46s · 17,329 input tokens · 2,398 output tokens · 12,032 cache_read tokens

The four critical gaps the agent flagged:

1. Years of professional engineering experience
2. Vector database experience
3. Evaluation methodology design
4. Systems intuition (caching, queues, observability, cost accounting)

## The intervention

Add a single project bullet to the resume describing the Agentic RAG project. The bullet was concrete and verifiable — it referenced specific artifacts that exist in this repo:

- Hybrid retrieval (BM25 + dense via reciprocal rank fusion + `bge-reranker-v2-m3`)
- Persistent Chroma vector store
- Tool-use agent loop with self-reflection
- Evaluation harness with hit@k / MRR / recall@10 / LLM-as-judge faithfulness
- 4-mode retrieval ablation
- LLM provider abstraction (Anthropic + DeepSeek + OpenAI-compat)
- Streamlit trace viewer
- PRD + 3 ADRs + 5-milestone roadmap

Then re-ingested the corpus and re-ran the same query.

## Run 2 — resume with the Agentic RAG project

**Agent execution:**

| step | tool | input |
|------|------|-------|
| #1   | `retrieve` | "resume experience skills" |
| #2   | `retrieve` | "AI Engineer job description requirements" |
| #3   | `reflect`  | ✅ sufficient |
| #4   | `answer`   | 6 citations |

Notably the agent dropped from 3 retrieves to 2 — one query covered the resume coherently because the new project bullet *answered the previously open questions* (vector DB, eval methodology, systems intuition).

**Verdict:** 3 critical gaps · 4 partial matches · **7 strong alignments**
**Cost / latency:** $0.0135 · 81.46s · 12,565 input tokens · 2,318 output tokens · 7,936 cache_read tokens

## The transformations

Three of the four critical gaps moved to strong alignments because the new bullet provided cited evidence:

| Run 1 verdict | Run 2 verdict | Evidence the agent picked up |
|---|---|---|
| 🔴 Vector Database experience | 🟢 **Vector DB + LLM APIs** — *hits both requirements directly* | Chroma persistent store + Anthropic / OpenAI / DeepSeek provider abstraction |
| 🔴 Evaluation Methodology Design | 🟢 **Evaluation methodology** — *you designed eval sets, not just consumed them* | hit@k / MRR / recall@10 / LLM-as-judge harness in `src/agentic_rag/eval.py` |
| 🔴 Systems Intuition (caching, observability, cost accounting) | 🟢 **Systems intuition** — *maps to "caching, observability, cost accounting"* | prompt caching + per-query cost accounting + per-step latency tracking |

Plus three new strong alignments surfaced:

- 🟢 **Retrieval systems** — BM25 + dense + cross-encoder reranker, exactly the stack described in the JD
- 🟢 **Agent infrastructure** — tool-use orchestration with self-reflection loop
- 🟢 **RAG + prompt engineering** — demonstrated across research and projects

## What the agent kept as critical gaps (the honest part)

The remaining three 🔴 are real, not artifacts the system failed to find:

1. **Years of Professional Experience** — the candidate is an MSc student. There is no fix that doesn't involve time.
2. **Production Scale** — a sharper, more nuanced version of the previous gap: "Your Agentic RAG project is impressive — hybrid retrieval, BM25+dense+reranker, evaluation harness, prompt caching, cost accounting, Streamlit trace viewer — but it's a personal/side project, not a production system with real users, SLOs, or on-call responsibilities." That is a fair distinction.
3. **Online A/B Experimentation** — the eval harness is offline-only. A/B testing is listed as a skill but no online experiment design or analysis is shown.

This is the system working as designed. The system prompt explicitly instructs the agent to *refuse to fabricate experience* when the corpus lacks evidence — these three gaps are the cases where it correctly refuses.

## Aggregate

| Metric | Run 1 | Run 2 | Δ |
|---|---:|---:|---:|
| Critical gaps (🔴) | 4 | 3 | −1 |
| Partial matches (🟡) | 2 | 4 | +2 |
| Strong alignments (🟢) | 4 | **7** | +3 |
| Agent steps | 5 | 4 | −1 |
| Retrieve calls | 3 | 2 | −1 |
| Latency (s) | 83.46 | 81.46 | −2.4% |
| Cost (USD) | 0.0165 | 0.0135 | −18% |
| Total combined cost | | | **$0.030** |

## What this demonstrates

For an AI engineer / AI PM portfolio, this case study is doing a few things at once:

1. **The system works end-to-end on a real, novel query.** Not a canned demo — a query about the user's own resume against an indexed JD they have not seen the system answer before.
2. **The agentic loop is observable.** The trace viewer surfaces every retrieve / reflect / answer step with citations, latency, and cost. The two-run comparison made the agent's reasoning structure visible: it did fewer retrievals when the corpus answered its questions more directly.
3. **The system is grounded and refuses to fabricate.** The three remaining gaps are honest. A naive LLM rewrite tool would have fluffed them away with vague language; this one names the distinction (personal project vs. production scale) explicitly.
4. **It's cheap enough to use.** Two full agent runs over a real corpus on a reasoning model: $0.03 total. This is the cost line that makes daily iteration possible.

## Reproduce

```bash
# pre-req: env set up + ingested corpus + ANTHROPIC or DEEPSEEK key in .env
streamlit run app/streamlit_app.py
# select "agent" mode in sidebar, paste the question, click Run
```

The exact question:

> Compare my resume to the AI Engineer JD at Anthros Labs. List major gaps, partial matches, and strengths.

To replicate the before/after, run once with a baseline `data/corpus/resume.md`, then add a project bullet of comparable specificity, run `python scripts/ingest.py`, restart Streamlit (BM25 cache rebuilds on restart), and run the same query again.

## Screenshots

Save your own runs into `docs/assets/case_study/`:

- `run1_verdict.png` — first run's gap analysis output
- `run2_verdict.png` — second run's gap analysis output
- `agent_steps.png` — the expandable agent steps panel showing retrieve → reflect → answer

These are referenced from the README's demo section.
