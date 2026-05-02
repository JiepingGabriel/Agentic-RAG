"""Streamlit trace viewer for the agentic RAG pipeline.

Run:
  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import re
import time

import streamlit as st

from agentic_rag.agent import AgentTrace, run as agent_run
from agentic_rag.config import settings
from agentic_rag.pipeline import RAGTrace, answer as pipeline_answer
from agentic_rag.retriever import FusedChunk
from agentic_rag.session import (
    SESSION_DOC_ID,
    SESSION_JD_DOC_ID,
    extract_text,
    list_indexed_jds,
    make_session_chunks,
)
from agentic_rag.vector_store import all_chunks

st.set_page_config(
    page_title="Agentic RAG — JD/Resume Analyst",
    layout="wide",
    initial_sidebar_state="expanded",
)

CITATION_RE = re.compile(r"\[chunk:([^\]]+)\]")
INDEXED_RESUME_DOC_ID = "resume"

DEFAULT_QUESTION = (
    "Compare my resume to the target JD. List major gaps, partial matches, and strengths."
)


# ---- Theme / CSS ---------------------------------------------------------------

CSS = """
<style>
:root {
  --brand: #8b5cf6;
  --brand-2: #60a5fa;
  --brand-soft: rgba(139, 92, 246, 0.12);
  --brand-edge: rgba(139, 92, 246, 0.32);
  --surface: #15151a;
  --surface-2: #1c1c22;
  --edge: #2a2a32;
  --muted: #9ca3af;
  --retrieve: #60a5fa;
  --reflect: #f59e0b;
  --answer: #10b981;
}

/* compact main container */
.block-container { padding-top: 1.5rem; padding-bottom: 4rem; max-width: 1180px; }

/* hero */
.hero { padding: 0.5rem 0 1rem 0; border-bottom: 1px solid var(--edge); margin-bottom: 1.5rem; }
.hero h1.hero-title {
  font-size: 1.85rem; font-weight: 700; line-height: 1.15; margin: 0 0 0.3rem 0;
  background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 100%);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
  letter-spacing: -0.02em;
}
.hero .hero-sub { color: var(--muted); font-size: 0.95rem; margin: 0 0 0.85rem 0; }
.hero .hero-badges { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-badge {
  display: inline-flex; align-items: center; gap: 0.4rem;
  background: var(--brand-soft); border: 1px solid var(--brand-edge); color: #c4b5fd;
  padding: 0.18rem 0.7rem; border-radius: 999px;
  font-size: 0.76rem; font-family: ui-monospace, "SF Mono", Menlo, monospace;
}
.hero-badge.muted { background: rgba(156,163,175,0.08); border-color: rgba(156,163,175,0.2); color: var(--muted); }

/* section header */
.section-h {
  font-size: 0.78rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.08em; color: var(--muted);
  margin: 1.3rem 0 0.55rem 0;
}

/* answer card */
.answer-card {
  background: var(--surface); border: 1px solid var(--edge); border-radius: 12px;
  padding: 1.25rem 1.5rem; margin: 0.5rem 0 1rem 0;
}

/* citation pill */
.cite-pill {
  display: inline-block; background: var(--brand-soft); color: #c4b5fd;
  padding: 0.05rem 0.45rem; border-radius: 5px; font-size: 0.72rem;
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
  margin: 0 0.12rem; vertical-align: baseline; border: 1px solid var(--brand-edge);
  letter-spacing: -0.01em;
}
.cite-pill.unknown { background: rgba(156,163,175,0.08); color: var(--muted); border-color: rgba(156,163,175,0.2); }

/* metrics row */
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--edge); border-radius: 10px;
  padding: 0.7rem 0.95rem;
}
[data-testid="stMetricValue"] {
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: 1.35rem !important; letter-spacing: -0.02em;
}
[data-testid="stMetricLabel"] {
  font-size: 0.7rem !important; text-transform: uppercase;
  letter-spacing: 0.08em; color: var(--muted) !important;
}

/* expander polish */
[data-testid="stExpander"] {
  background: var(--surface); border: 1px solid var(--edge) !important;
  border-radius: 10px !important; overflow: hidden;
  margin-bottom: 0.5rem;
}
[data-testid="stExpander"] summary { padding: 0.65rem 1rem; }
[data-testid="stExpander"] summary:hover { background: var(--surface-2); }

/* step badges (inside expander summary text) */
.step-tag {
  display: inline-block; padding: 0.05rem 0.5rem; border-radius: 5px;
  font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.06em; margin-right: 0.55rem; font-family: ui-monospace, monospace;
}
.step-tag.retrieve { background: rgba(96,165,250,0.12); color: #93c5fd; border: 1px solid rgba(96,165,250,0.3); }
.step-tag.reflect  { background: rgba(245,158,11,0.12); color: #fcd34d; border: 1px solid rgba(245,158,11,0.3); }
.step-tag.answer   { background: rgba(16,185,129,0.12); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.3); }

/* sidebar refinement */
section[data-testid="stSidebar"] { background: #0d0d11; border-right: 1px solid var(--edge); }
section[data-testid="stSidebar"] h3 {
  font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.1em;
  color: var(--muted); font-weight: 600; margin-top: 1.2rem; margin-bottom: 0.4rem;
}
section[data-testid="stSidebar"] hr { border-color: var(--edge); margin: 1rem 0; }

/* primary button */
button[kind="primary"] {
  background: linear-gradient(135deg, #8b5cf6, #6366f1) !important;
  border: 1px solid #7c3aed !important; font-weight: 600 !important;
  letter-spacing: 0.02em !important;
}
button[kind="primary"]:hover { filter: brightness(1.1); }

/* spinner / status */
[data-testid="stStatusWidget"] { display: none; }

/* hide deploy button + hamburger */
.stAppDeployButton { display: none; }
[data-testid="stToolbar"] { display: none; }
header[data-testid="stHeader"] { background: transparent; }

/* code blocks inside text */
code { font-size: 0.85em; }

/* tighter dividers */
hr { margin: 0.75rem 0; border-color: var(--edge); }
</style>
"""


def _inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---- rendering helpers ---------------------------------------------------------

def _render_answer_with_citations(text: str, chunks_by_id: dict[str, FusedChunk]) -> str:
    def repl(m: re.Match) -> str:
        cid = m.group(1)
        cls = "cite-pill" if cid in chunks_by_id else "cite-pill unknown"
        return f"<span class='{cls}'>{cid}</span>"
    return CITATION_RE.sub(repl, text)


def _hero(corpus_chunks: int, gen_model: str, provider: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <h1 class="hero-title">Agentic RAG ✦ JD / Resume Analyst</h1>
          <p class="hero-sub">
            Hybrid retrieval, tool-use agent loop with self-reflection, and an
            evaluation harness — applied to JD ↔ resume gap analysis.
          </p>
          <div class="hero-badges">
            <span class="hero-badge">⚡ {provider} · {gen_model}</span>
            <span class="hero-badge">📚 {corpus_chunks} chunks indexed</span>
            <span class="hero-badge">🔍 BM25 + dense + RRF + reranker</span>
            <span class="hero-badge muted">🔒 your inputs stay in-session</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _section(title: str) -> None:
    st.markdown(f"<div class='section-h'>{title}</div>", unsafe_allow_html=True)


def _chunk_card(c: FusedChunk, *, expanded: bool = False) -> None:
    label = f"`{c.chunk_id}`"
    score_bits = []
    if c.dense_rank is not None:
        score_bits.append(f"dense#{c.dense_rank}")
    if c.bm25_rank is not None:
        score_bits.append(f"bm25#{c.bm25_rank}")
    if c.rrf_score:
        score_bits.append(f"rrf={c.rrf_score:.3f}")
    if c.score:
        score_bits.append(f"score={c.score:.3f}")
    summary = f"{label} — {' · '.join(score_bits) if score_bits else ''}"
    with st.expander(summary, expanded=expanded):
        st.caption(c.source)
        st.text(c.text)


def _stats_row(label: str, latency: float, cost: float, in_tok: int, out_tok: int,
               cache_read: int = 0) -> None:
    cols = st.columns(5)
    cols[0].metric("⏱ latency", f"{latency:.1f}s")
    cols[1].metric("📥 input tok", f"{in_tok:,}")
    cols[2].metric("📤 output tok", f"{out_tok:,}")
    cols[3].metric("💾 cache read", f"{cache_read:,}")
    cols[4].metric("💲 cost", f"${cost:.4f}")


def _render_baseline(trace: RAGTrace) -> None:
    chunks_by_id = {c.chunk_id: c for c in trace.retrieved}
    _section("Answer")
    st.markdown(
        f"<div class='answer-card'>{_render_answer_with_citations(trace.answer, chunks_by_id)}</div>",
        unsafe_allow_html=True,
    )
    _section("Run stats")
    _stats_row(
        "baseline",
        trace.latency_s,
        trace.llm.cost_usd(),
        trace.llm.input_tokens,
        trace.llm.output_tokens,
        trace.llm.cache_read_tokens,
    )
    _section(f"Retrieved chunks ({len(trace.retrieved)})")
    for c in trace.retrieved:
        _chunk_card(c)


def _render_agent(trace: AgentTrace) -> None:
    chunks_by_id = {c.chunk_id: c for c in trace.used_chunks}
    all_seen: dict[str, FusedChunk] = dict(chunks_by_id)
    for step in trace.steps:
        if step.tool == "retrieve":
            for c in step.output:
                all_seen.setdefault(c.chunk_id, c)

    _section("Answer")
    st.markdown(
        f"<div class='answer-card'>{_render_answer_with_citations(trace.answer, all_seen)}</div>",
        unsafe_allow_html=True,
    )

    _section("Run stats")
    _stats_row(
        "agent",
        trace.latency_s,
        trace.as_llm_result().cost_usd(),
        trace.input_tokens,
        trace.output_tokens,
        trace.cache_read_tokens,
    )
    retrieve_n = sum(1 for s in trace.steps if s.tool == "retrieve")
    st.caption(
        f"steps: {len(trace.steps)} · retrieve calls: {retrieve_n} · "
        f"reflect calls: {sum(1 for s in trace.steps if s.tool == 'reflect')}"
    )

    _section("Agent steps")
    for i, step in enumerate(trace.steps, 1):
        if step.tool == "retrieve":
            q = step.input.get("query", "?")
            chunks = step.output
            tag = "<span class='step-tag retrieve'>retrieve</span>"
            label = f"{tag} **#{i}** _{q}_ → {len(chunks)} chunks"
            with st.expander(label, expanded=i == 1):
                for c in chunks:
                    _chunk_card(c)
        elif step.tool == "reflect":
            sufficient = step.input.get("sufficient")
            badge = "✅ sufficient" if sufficient else "🔄 insufficient — re-retrieving"
            tag = "<span class='step-tag reflect'>reflect</span>"
            label = f"{tag} **#{i}** {badge}"
            with st.expander(label):
                st.write(step.input.get("notes", ""))
        elif step.tool == "answer":
            tag = "<span class='step-tag answer'>answer</span>"
            cite_count = len(step.input.get("used_chunk_ids", []))
            label = f"{tag} **#{i}** {cite_count} citations"
            with st.expander(label):
                st.code(", ".join(step.input.get("used_chunk_ids", [])))


def _check_index() -> int:
    """Returns chunk count (0 if empty / error)."""
    try:
        chunks = all_chunks()
    except Exception as e:
        st.error(f"Could not open the vector store: {e}")
        return 0
    if not chunks:
        st.warning(
            "No documents in the index. Run `python scripts/ingest.py` first.",
            icon="⚠️",
        )
        return 0
    return len(chunks)


# ---- input panels --------------------------------------------------------------

def _resume_panel() -> tuple[list[FusedChunk], set[str], str]:
    st.sidebar.markdown("### 1. Your resume")
    source = st.sidebar.radio(
        "Source",
        options=["indexed sample", "upload / paste"],
        index=0,
        key="resume_source",
        help="`upload / paste` keeps your resume in this session only — never written to disk.",
        label_visibility="collapsed",
    )
    if source == "indexed sample":
        return [], set(), "indexed sample"

    uploaded = st.sidebar.file_uploader(
        "Upload your resume",
        type=["md", "txt", "pdf", "docx"],
        key="resume_uploader",
        help="Stays in this browser session. Not written to disk.",
    )
    pasted = st.sidebar.text_area(
        "...or paste resume text",
        height=140,
        key="resume_paste",
        placeholder="Paste your resume here as plain text or Markdown.",
    )

    text, label = "", ""
    if uploaded is not None:
        try:
            text = extract_text(uploaded.name, uploaded.read())
            label = f"{uploaded.name} · {len(text):,} chars"
        except Exception as e:
            st.sidebar.error(f"Could not extract text: {e}")
            return [], set(), "upload failed"
    elif pasted.strip():
        text = pasted
        label = f"pasted · {len(text):,} chars"

    if not text.strip():
        st.sidebar.info("Upload a file or paste text.")
        return [], set(), "no resume"

    chunks = make_session_chunks(text, doc_id=SESSION_DOC_ID)
    st.sidebar.success(f"✓ {label} · {len(chunks)} chunks")
    with st.sidebar.expander("Resume preview"):
        st.text(text[:1500] + ("…" if len(text) > 1500 else ""))
    return chunks, {INDEXED_RESUME_DOC_ID}, label


def _jd_panel(indexed_jds: list[tuple[str, str]]) -> tuple[
    list[FusedChunk], set[str], str | None
]:
    st.sidebar.markdown("### 2. Target JD")

    options = [f"📄 {title}" for _, title in indexed_jds]
    options.append("⬆️ Upload / paste a JD")
    choice = st.sidebar.radio(
        "Source",
        options=options,
        index=0 if indexed_jds else len(options) - 1,
        key="jd_source",
        label_visibility="collapsed",
    )

    all_indexed_jd_ids = {doc_id for doc_id, _ in indexed_jds}

    if choice == "⬆️ Upload / paste a JD":
        uploaded = st.sidebar.file_uploader(
            "Upload a JD",
            type=["md", "txt", "pdf", "docx"],
            key="jd_uploader",
        )
        pasted = st.sidebar.text_area(
            "...or paste JD text",
            height=140,
            key="jd_paste",
            placeholder="Paste the job description.",
        )
        text, label = "", ""
        if uploaded is not None:
            try:
                text = extract_text(uploaded.name, uploaded.read())
                label = f"{uploaded.name} · {len(text):,} chars"
            except Exception as e:
                st.sidebar.error(f"Could not extract text: {e}")
                return [], all_indexed_jd_ids, None
        elif pasted.strip():
            text = pasted
            label = f"pasted · {len(text):,} chars"

        if not text.strip():
            st.sidebar.info("Upload a JD or paste text.")
            return [], all_indexed_jd_ids, None

        chunks = make_session_chunks(text, doc_id=SESSION_JD_DOC_ID)
        st.sidebar.success(f"✓ {label} · {len(chunks)} chunks")
        with st.sidebar.expander("JD preview"):
            st.text(text[:1500] + ("…" if len(text) > 1500 else ""))

        first_line = next(
            (ln.lstrip("#").strip() for ln in text.splitlines() if ln.strip()),
            "your target JD",
        )
        return chunks, all_indexed_jd_ids, first_line

    idx = options.index(choice)
    chosen_doc_id, chosen_title = indexed_jds[idx]
    excludes = {doc_id for doc_id, _ in indexed_jds if doc_id != chosen_doc_id}
    st.sidebar.caption(f"Retrieval scope: `{chosen_doc_id}` + your resume")
    return [], excludes, chosen_title


def _question_panel(jd_label: str | None) -> str:
    st.sidebar.markdown("### 3. Question")

    if "question_text" not in st.session_state:
        st.session_state["question_text"] = DEFAULT_QUESTION

    if jd_label:
        templates = {
            "🔍 Compare to JD": (
                f"Compare my resume to the {jd_label} role. List major gaps, "
                f"partial matches, and strengths. Cite resume bullets and JD lines."
            ),
            "❓ Biggest gap": (
                f"What is the single biggest gap between my resume and the "
                f"{jd_label} role? What concrete experience should I add to close it?"
            ),
            "🎯 Best-aligned project": (
                f"Of my projects and research, which aligns best with the "
                f"{jd_label} requirements? Justify with specific JD lines and "
                f"resume bullets."
            ),
            "⚖️ Should I apply?": (
                f"Given my resume, should I apply for the {jd_label} role right "
                f"now, or close one gap first? Make a decision and justify it."
            ),
        }
        cols = st.sidebar.columns(2)
        keys = list(templates)
        for i, k in enumerate(keys):
            if cols[i % 2].button(k, key=f"tmpl_{i}", use_container_width=True):
                st.session_state["question_text"] = templates[k]

    return st.sidebar.text_area(
        "Ask",
        height=140,
        key="question_text",
        label_visibility="collapsed",
    )


# ---- UI ------------------------------------------------------------------------

_inject_css()

# top-of-page hero (depends on chunk count + provider info)
chunk_count = _check_index()
gen_model = (
    settings.generator_model
    if settings.llm_provider == "anthropic"
    else settings.deepseek_model
    if settings.llm_provider == "deepseek"
    else settings.openai_model
)
_hero(chunk_count, gen_model, settings.llm_provider)

if chunk_count == 0:
    st.stop()

indexed_jds = list_indexed_jds()

with st.sidebar:
    st.markdown(
        "<div style='font-size:1.05rem;font-weight:700;letter-spacing:-0.01em;margin:0 0 0.3rem 0;'>"
        "Inputs &amp; Question</div>"
        "<div style='font-size:0.78rem;color:#9ca3af;margin-bottom:0.5rem;'>"
        "Pick a resume, target JD, then ask.</div>",
        unsafe_allow_html=True,
    )
    resume_chunks, resume_excludes, resume_status = _resume_panel()
    st.divider()
    jd_chunks, jd_excludes, jd_label = _jd_panel(indexed_jds)
    st.divider()
    question = _question_panel(jd_label)
    st.divider()

    st.markdown("### Pipeline")
    mode = st.radio(
        "Pipeline",
        options=["agent", "baseline"],
        index=0,
        key="pipeline_mode",
        help="`baseline` = single retrieve → generate. `agent` = tool-use loop with re-retrieval.",
        label_visibility="collapsed",
        horizontal=True,
    )
    if mode == "baseline":
        retrieval_mode = st.selectbox(
            "Retrieval mode",
            options=["hybrid", "hybrid_rerank", "dense", "bm25"],
            index=0,
            key="retrieval_mode",
        )
    else:
        retrieval_mode = "hybrid"
    run = st.button("▶ Run", type="primary", use_container_width=True)

extra_chunks = list(resume_chunks) + list(jd_chunks)
exclude_doc_ids = resume_excludes | jd_excludes

if not run:
    st.markdown(
        """
        <div class='answer-card' style='border-style: dashed;'>
          <div style='color: var(--muted); font-size: 0.95rem; line-height: 1.6;'>
            <strong style='color: #c4b5fd;'>Quickstart</strong> &nbsp;·&nbsp;
            <span>1. pick a resume → 2. pick a target JD → 3. click a question template
            → 4. press <code>Run</code></span>
            <br><br>
            The agent runs a tool-use loop: <code>retrieve → reflect → answer</code>.
            Each step is inspectable below the answer with citations, latency, and cost.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

with st.spinner(f"Running {mode} ({jd_label or 'no JD'})…"):
    t0 = time.perf_counter()
    if mode == "baseline":
        trace = pipeline_answer(
            question,
            mode=retrieval_mode,
            extra_chunks=extra_chunks or None,
            exclude_doc_ids=exclude_doc_ids or None,
        )
        st.success(f"done in {time.perf_counter() - t0:.1f}s · baseline · {retrieval_mode}")
        _render_baseline(trace)
    else:
        trace = agent_run(
            question,
            extra_chunks=extra_chunks or None,
            exclude_doc_ids=exclude_doc_ids or None,
        )
        st.success(f"done in {time.perf_counter() - t0:.1f}s · agent · {jd_label or 'no JD selected'}")
        _render_agent(trace)
