# Agentic RAG — JD / 简历分析师

> 面向求职场景的 Agentic RAG 系统。展示评测纪律、混合检索与 Claude tool-use 编排——不依赖 LangChain，所有决策可追溯。
>
> A production-oriented agentic retrieval system for job-hunting workflows — eval-first, hybrid retrieval, Claude tool use without hiding behind LangChain.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-M3%20complete-brightgreen)

---

## 它能做什么 / What it does

三个核心场景，所有结论都引用语料来源——不编造：

| 场景 | 输入 | 输出 |
|---|---|---|
| **JD ↔ 简历 Gap 分析** | JD + 简历 | 强项 / 差距 / 部分匹配，每条引用具体来源 |
| **多跳推理** | 跨文档或语义模糊的问题 | Agent 自主决定是否重新检索，reflect 后再回答 |
| **拒绝无根据回答** | 语料中不存在的信息 | 明确说明"不在语料范围内"，而非生成幻觉 |

---

## 为什么不是玩具 / Why it's not a toy

普通 RAG demo 的路径：chunk → embed → top-k → 塞进 prompt → 生成。本项目在三个维度更进一步：

**1. Agentic 控制流**

Agent 自己判断是否需要检索、结果够不够、要不要换 query。基于 **Claude 原生 tool use**，不依赖 LangChain。Agent loop 全部代码不超过 200 行。

The agent decides whether to retrieve, when results are sufficient, and when to re-query — implemented with **Claude native tool use**, no LangChain. Total loop: `< 200 lines`.

**2. 混合检索 + 重排 / Hybrid retrieval + cross-encoder reranking**

BM25 稀疏检索 + `bge-small-en-v1.5` 密集向量检索，经 **RRF（reciprocal rank fusion）** 融合后，再用 `bge-reranker-v2-m3` cross-encoder 重排。每层的增益都有消融数据：

| 模式 / mode | hit@5 | MRR@10 | 检索耗时 p50 |
|------|------:|-------:|------------:|
| `bm25` | 1.000 | 0.950 | 0.000s |
| `dense` | 1.000 | 0.825 | 0.040s |
| `hybrid`（RRF） | 1.000 | 0.833 | 0.016s |
| `hybrid_rerank` | 1.000 | **0.950** | 1.467s |

**3. 指标驱动 / Eval-first**

所有改动跑固定 eval set，追踪 hit@k / MRR / LLM-as-judge faithfulness，不靠"感觉变好了"。完整结果见 [`docs/EVAL.md`](docs/EVAL.md)。

---

## Case Study：用工具分析作者自己的简历

📖 **[完整案例 / Full case study →](docs/CASE_STUDY.md)**

同一个问题，跑两次——在简历加入 Agentic RAG 项目之前与之后。  
Same query, two runs — before and after adding the Agentic RAG project to the resume.

> *"Compare my resume to the AI Engineer JD at Anthros Labs. List major gaps, partial matches, and strengths."*

| 指标 / Metric | Run 1（加入前） | Run 2（加入后） | Δ |
|---|---:|---:|---:|
| 关键差距 🔴 Critical gaps | 4 | 3 | −1 |
| 部分匹配 🟡 Partial matches | 2 | 4 | +2 |
| 强匹配 🟢 Strong alignments | 4 | **7** | **+3** |
| Agent 检索轮数 Retrieve calls | 3 | 2 | −1 |
| 花费 Cost (USD) | $0.0165 | $0.0135 | −18% |
| **两次合计 / Total** | | | **$0.030** |

Run 2 中 Agent 检索轮数从 3 降至 2——新增的项目 bullet 直接回答了上次未解决的问题（vector DB、评测方法论、系统直觉），无需补充检索。剩余 3 个真实差距被系统诚实保留，不用模糊语言掩盖。

In run 2 the agent dropped from 3 retrieves to 2 — the new project bullet answered previously open questions (vector DB, eval methodology, systems intuition) directly. The remaining 3 gaps are real; the system correctly refuses to fabricate them away.

---

## 架构 / Architecture

```
  用户问题 / User Query
           │
           ▼
  ┌─────────────────────────────────────┐
  │       Agent Loop (Claude)           │
  │                                     │
  │  1. retrieve(query, top_k)          │
  │  2. reflect(notes, sufficient?)     │  ← 不够则重检索（最多 2 次）
  │  3. answer(text, used_chunk_ids)    │
  └──────────────┬──────────────────────┘
                 │ retrieve tool call
                 ▼
  ┌─────────────────────────────────────┐
  │        Hybrid Retrieval             │
  │                                     │
  │  BM25  ──┐                          │
  │           ├── RRF fusion            │
  │  Dense ──┘      │                   │
  │                 ▼                   │
  │      bge-reranker-v2-m3             │  ← 可选 cross-encoder
  └─────────────────────────────────────┘
                 │
                 ▼
         答案 + 引用 / Answer + Citations
```

关键技术决策记录在 [`docs/adr/`](docs/adr)：
- [ADR-0001](docs/adr/0001-tech-stack.md) — 为何选 Claude / Chroma / 原生 tool use 而非 GPT-4o / Pinecone / LangChain
- [ADR-0002](docs/adr/0002-hybrid-retrieval.md) — RRF 而非加权求和
- [ADR-0003](docs/adr/0003-provider-abstraction.md) — LLM provider 抽象设计

---

## 快速上手 / Quickstart

```bash
# 1. 克隆安装 / Clone & install
git clone https://github.com/JiepingGabriel/Agentic-RAG.git
cd Agentic-RAG
pip install -e ".[dev,ui]"

# 2. 配置密钥 / Configure
cp .env.example .env
# 填入至少一个 LLM provider 的 key / set at least one LLM provider key

# 3. 索引语料 / Ingest the sample corpus（3 份 JD + 简历模板）
python scripts/ingest.py

# 4. CLI 提问 / Ask from CLI
python scripts/ask.py "What's the gap between my resume and the AI Engineer JD?"

# 5. Streamlit 可视化 trace 查看器 / Visual trace viewer
streamlit run app/streamlit_app.py

# 6. 复现检索消融实验 / Reproduce retrieval ablation
make ablation

# 7. Baseline vs Agent 对比 / Run baseline-vs-agent comparison
make compare
```

将自己的简历放到 `data/corpus/resume.md`，重新运行 `python scripts/ingest.py` 即可换成你的语料。

---

## Provider 切换 / Provider switching

通过环境变量切换 LLM，无需改代码：

```bash
# Anthropic（默认 — prompt caching 可节省约 85% stable prompt 成本）
AGENTIC_RAG_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...

# DeepSeek（~10× 便宜，适合开发迭代，支持 reasoning 模型）
AGENTIC_RAG_LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-...
AGENTIC_RAG_DEEPSEEK_MODEL=deepseek-chat

# OpenAI 或任意 OpenAI 兼容端点（Together / Groq / Fireworks / Ollama…）
AGENTIC_RAG_LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
AGENTIC_RAG_OPENAI_BASE_URL=https://your.endpoint  # 留空 = api.openai.com
AGENTIC_RAG_OPENAI_MODEL=gpt-4o-mini
```

---

## Streamlit Trace Viewer

UI 暴露每个 Agent 步骤——retrieve 的输入输出、reflect 推理过程、最终答案与内联引用、逐步 token 与成本核算。

- 上传临时简历（保留本地，不写磁盘）
- 从已索引语料中选择目标 JD
- 切换 `agent` / `baseline` 管道模式
- 展开查看完整 tool-use trace 与引用链

---

## 里程碑进度 / Milestone progress

| 里程碑 | 状态 | 核心指标 |
|--------|------|---------|
| M1：基线 RAG | ✅ 完成 | hit@5 = 1.000 |
| M2：混合检索 + 重排消融 | ✅ 完成 | MRR@10: dense 0.825 → rerank 0.950 |
| M3：Agent loop + Trace viewer + Case study | ✅ 完成 | 拒绝幻觉，trace 可追溯 |
| M4：Fine-tuned 查询路由器 | 🚧 计划中 | 降成本 / 降延迟 |
| M5：托管 Demo + 技术博文 | 🚧 计划中 | 公开 URL + 中英文写作 |

完整 checklist：[`docs/ROADMAP.md`](docs/ROADMAP.md)

---

## 代码结构 / Repo layout

```
src/agentic_rag/
├── agent.py          # tool-use ReAct loop（< 200 行）
├── pipeline.py       # 单轮基线管道
├── retriever.py      # BM25 + dense → RRF 融合
├── reranker.py       # bge-reranker-v2-m3 cross-encoder
├── bm25.py           # BM25Okapi 持久化索引
├── embedder.py       # sentence-transformers 封装
├── vector_store.py   # Chroma 持久化向量库
├── chunker.py        # 递归 token 感知切块
├── eval.py           # hit@k / MRR / LLM-as-judge faithfulness
├── session.py        # 上传 → 索引 → 排除逻辑（Streamlit 用）
└── llm/              # Anthropic / DeepSeek / OpenAI provider 抽象

app/
└── streamlit_app.py  # Trace viewer UI

scripts/
├── ingest.py         # 索引语料
├── ask.py            # 单次 CLI 问答
├── ablation.py       # 检索消融实验
└── compare.py        # baseline vs agent 对比

data/
├── corpus/           # JD 文件 + 简历（resume.md 已 gitignore）
└── eval/             # eval_set.jsonl，eval_set_hard.jsonl

docs/
├── PRD.md            # 产品需求文档
├── ROADMAP.md        # 里程碑 checklist
├── EVAL.md           # 检索消融结果
├── CASE_STUDY.md     # 简历前后对比案例
└── adr/              # 架构决策记录
```
