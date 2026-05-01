# PRD — Agentic RAG for Job Hunting

**Owner:** Xu Jieping
**Status:** Draft v0.1
**Last updated:** 2026-05-01

## 1. Problem

Candidates applying to AI/ML roles face three recurring frictions:

1. **Generic resumes** — applicants send the same resume to every JD, so signal-to-noise is low and hiring funnels reject them at the top.
2. **Surface-level company prep** — they read the careers page and skip technical signals (engineering blog, public talks) that would help them target their pitch.
3. **No grounded feedback loop** — generic LLM rewrites hallucinate experience the candidate never had, which is worse than no rewrite.

Existing tools (Teal, Jobscan, ChatGPT) optimize keyword overlap but lack grounded retrieval and produce hallucinated bullets.

## 2. Users

Primary persona: **AI/ML candidates with 2–5 YoE** applying to mid-stage to mature companies, who already have a body of work but struggle to position it against varied JDs.

Secondary: candidates pivoting from adjacent roles (e.g., data scientist → ML engineer) who need help mapping prior experience to new role expectations.

## 3. Core scenarios

### S1. JD ↔ Resume gap analysis
Input: a JD (URL or pasted text) + the candidate's resume.
Output: structured analysis with (a) requirements explicitly met, (b) requirements partially met with evidence, (c) gaps with no evidence. Each claim cites specific resume bullets or JD lines.

### S2. Company research brief
Input: company name (and optionally team).
Output: tech stack signals, recent product/research direction, likely interview themes — synthesized from indexed engineering blogs, talks, and news. All claims cited.

### S3. Resume rewrite for target JD
Input: JD + resume + optional emphasis (e.g., "focus on infra work").
Output: rewritten bullets where every rewritten bullet links back to a source bullet. Refuses to rewrite if no grounded source exists for a JD requirement.

## 4. Non-goals (v1)

- **Not** an applicant tracking system — we do not store/manage applications.
- **Not** a cover letter generator — too easily abused, low signal.
- **Not** a job aggregator — users bring the JD.
- **Not** multilingual in v1 — English JDs and resumes only.

## 5. Success metrics

### Product metrics
| Metric | Target | How measured |
|---|---|---|
| Faithfulness (no hallucinated experience) | ≥ 95% | LLM-as-judge on 100-example eval set |
| User-perceived "actionable" rate | ≥ 70% | Manual rating of 50 outputs |
| Median end-to-end latency | < 8s | Logged in eval runs |
| Cost per query | < $0.05 | Token accounting |

### Retrieval metrics
| Metric | Target | Stage |
|---|---|---|
| Hit@5 (relevant chunk in top 5) | ≥ 0.80 | After hybrid retrieval |
| MRR@10 | ≥ 0.60 | After reranking |
| Recall@20 | ≥ 0.95 | First-stage retrieval |

## 6. Constraints & assumptions

- **Privacy** — resumes contain PII. The system runs locally by default; users opt in to cloud LLM calls. Resume content is never stored beyond a session unless explicitly indexed.
- **Cost** — must stay under $0.05 per query. This drives the routing layer (M4) — most queries don't need a full agent loop.
- **Latency** — first token in < 2s, total < 8s. This drives the hybrid retrieval design and prompt caching.

## 7. Risks

| Risk | Mitigation |
|------|------------|
| Hallucinated bullets damage user trust | Strict citation requirement; refuse-to-answer when ungrounded |
| Resume PII leakage | Local-by-default index; explicit cloud opt-in |
| Eval set overfitting | Held-out test set; rotate eval examples quarterly |
| Reranker latency dominates | Measure ablation; consider distillation if reranker > 30% of latency |

## 8. Decision log

Architecture decisions live in [`adr/`](adr/). Key ones to date:

- [ADR-0001](adr/0001-tech-stack.md) — Tech stack: Anthropic Claude + sentence-transformers + Chroma + raw tool use
- [ADR-0002](adr/0002-hybrid-retrieval.md) — Hybrid retrieval via reciprocal rank fusion (RRF)
- [ADR-0003](adr/0003-provider-abstraction.md) — LLM provider abstraction (Anthropic + DeepSeek + OpenAI-compat)

## 9. Open questions

- **Cold-start corpus** — for company research (S2), where does the source corpus come from? Manual curation per target company? Background crawler? (Lean toward manual + CSV ingest for v1, automated crawl for v2.)
- **Rewrite refusal UX** — when the system refuses to rewrite due to no grounded source, what's the user's next step? Surface the gap as a "things to add to your resume" suggestion.
- **Multilingual** — Chinese resumes/JDs are a strong secondary use case. Defer to v2 with `bge-m3` embeddings already in scope.
