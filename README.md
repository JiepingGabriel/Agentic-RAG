# Agentic RAG for Job Hunting

> An agentic retrieval-augmented system that helps candidates analyze JDs, research companies, and tailor their resumes — built as a portfolio piece showcasing system design, evaluation discipline, and product thinking around LLM applications.

📖 **[Case study: the tool critiqued its author's resume](docs/CASE_STUDY.md)** — controlled before/after experiment, $0.03 total, real numbers.

[English](#english) · [中文](#中文)

---

## English

### What it does

Three core scenarios:

1. **JD ↔ Resume Match** — given a job description and your resume, returns a structured gap analysis, evidence-grounded match scores, and concrete improvement suggestions with citations.
2. **Company Research** — pulls indexed signals (engineering blogs, public talks, news) into a synthesized brief: tech stack, recent direction, likely interview themes.
3. **Resume Rewrite** — rewrites resume bullets for a target JD with citations back to source experience, never inventing facts.

### Why it's interesting

Most "RAG demos" are vanilla: chunk → embed → top-k → stuff into prompt. This project goes further on three axes that matter in production:

- **Agentic control flow** — the agent decides whether retrieval is needed, when results are sufficient, and when to broaden or narrow the query. Implemented with Claude tool use, not LangChain.
- **Hybrid retrieval + reranking** — BM25 + dense embeddings combined via reciprocal rank fusion, then a cross-encoder reranker. Each stage's contribution is measured (see ablation table in `docs/EVAL.md`).
- **Eval-driven** — every change runs against a held-out eval set. We track hit@k, MRR, and LLM-as-judge faithfulness. No vibes-based "this looks better."

### Architecture

```
                  ┌─────────────┐
                  │  User Query │
                  └──────┬──────┘
                         ▼
                ┌─────────────────┐
                │  Intent Router  │  ← small fine-tuned classifier
                └────────┬────────┘
                         ▼
        ┌────────────────┴────────────────┐
        │       Agent Loop (Claude)        │
        │   ┌──────────────────────────┐   │
        │   │ Tools: retrieve, rerank, │   │
        │   │   web_search, answer     │   │
        │   └──────────────────────────┘   │
        └────────────────┬────────────────┘
                         ▼
            ┌────────────────────────┐
            │  Hybrid Retrieval      │
            │  BM25 + Dense (bge-m3) │
            │  → RRF → Reranker      │
            └────────────────────────┘
                         ▼
            ┌────────────────────────┐
            │ Self-Reflection Check  │
            │ (confidence threshold) │
            └────────────────────────┘
                         ▼
                ┌─────────────────┐
                │ Answer + Cites  │
                └─────────────────┘
```

Full design notes in [`docs/PRD.md`](docs/PRD.md) and [`docs/adr/`](docs/adr).

### Provider switching

The LLM layer is provider-agnostic — swap by env var, no code changes:

```bash
# Anthropic (default; best for the agent loop, prompt caching with cache_control)
AGENTIC_RAG_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# DeepSeek (OpenAI-compatible; ~10× cheaper for dev iteration)
AGENTIC_RAG_LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-...
AGENTIC_RAG_DEEPSEEK_MODEL=deepseek-chat

# OpenAI / OpenAI-compatible (Together, Groq, Fireworks, local Ollama, …)
AGENTIC_RAG_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
AGENTIC_RAG_OPENAI_BASE_URL=https://your.endpoint   # blank = api.openai.com
AGENTIC_RAG_OPENAI_MODEL=gpt-4o-mini
```

Design notes in [`docs/adr/0003-provider-abstraction.md`](docs/adr/0003-provider-abstraction.md).

### Quickstart

```bash
# 1. Install
make install      # or: pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY

# 3. Ingest the sample corpus
python scripts/ingest.py

# 4. Ask
python scripts/ask.py "What's the gap between my resume and the AI Engineer JD?"

# 5. Run evaluation
python -m agentic_rag.eval --eval-set data/eval/eval_set.jsonl

# 6. Optional: visual trace viewer
pip install -e ".[ui]"
streamlit run app/streamlit_app.py
```

### Project status

This repo is built in incremental milestones — each one is a measurable improvement over the last:

| Milestone | Status | Headline metric |
|-----------|--------|-----------------|
| M1: Baseline RAG | 🚧 in progress | hit@5 baseline |
| M2: Hybrid + Reranker | ⏳ planned | hit@5 lift over M1 |
| M3: Agent loop (tool use + reflection) | ⏳ planned | answer faithfulness |
| M4: Fine-tuned router | ⏳ planned | cost / latency reduction |
| M5: Hosted demo | ⏳ planned | public URL |

Live progress + decisions: [`docs/ROADMAP.md`](docs/ROADMAP.md).

### Repo layout

```
src/agentic_rag/   # library code
data/corpus/       # sample documents (JDs, resume)
data/eval/         # eval set (jsonl)
docs/              # PRD, roadmap, architecture decisions
scripts/           # ingest, ask, eval CLIs
tests/             # smoke + unit tests
notebooks/         # ablation analyses, plots
```

---

## 中文

### 项目简介

一个面向**求职场景**的 Agentic RAG 系统。三个核心功能：

1. **JD 与简历匹配** — 输入 JD 和简历，输出 gap 分析、有据可查的匹配打分、具体改进建议
2. **公司调研** — 检索公司技术博客、公开演讲、新闻，输出技术栈与面试主题简报
3. **简历定向改写** — 针对目标 JD 重写简历 bullet，引用原始经历，不编造

### 与普通 RAG demo 的差异

- **Agentic 控制流**：agent 自己判断是否需要检索、结果够不够、要不要换 query。基于 Claude tool use，不依赖 LangChain
- **混合检索 + 重排**：BM25 + 向量召回 → RRF 融合 → cross-encoder reranker，每一层的增益都有消融实验数据
- **指标驱动**：所有改动都跑 eval set，跟踪 hit@k / MRR / 答案 faithfulness。不靠"感觉变好了"

详见 [`docs/PRD.md`](docs/PRD.md) 和决策记录 [`docs/adr/`](docs/adr)。
