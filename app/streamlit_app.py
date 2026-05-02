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
    extract_text,
    make_session_chunks,
)
from agentic_rag.vector_store import all_chunks

st.set_page_config(page_title="Agentic RAG — trace viewer", layout="wide")

CITATION_RE = re.compile(r"\[chunk:([^\]]+)\]")
INDEXED_RESUME_DOC_ID = "resume"


def _render_answer_with_citations(text: str, chunks_by_id: dict[str, FusedChunk]) -> str:
    def repl(m: re.Match) -> str:
        cid = m.group(1)
        if cid in chunks_by_id:
            return f"<sup>`{cid}`</sup>"
        return f"<sup style='color:#999'>`{cid}?`</sup>"
    return CITATION_RE.sub(repl, text)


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


def _stats_row(label: str, latency: float, cost: float, in_tok: int, out_tok: int) -> None:
    cols = st.columns(5)
    cols[0].metric(label, "")
    cols[1].metric("latency", f"{latency:.2f}s")
    cols[2].metric("input tok", f"{in_tok:,}")
    cols[3].metric("output tok", f"{out_tok:,}")
    cols[4].metric("cost", f"${cost:.4f}")


def _render_baseline(trace: RAGTrace) -> None:
    chunks_by_id = {c.chunk_id: c for c in trace.retrieved}
    st.markdown(_render_answer_with_citations(trace.answer, chunks_by_id), unsafe_allow_html=True)
    st.divider()
    _stats_row(
        "baseline",
        trace.latency_s,
        trace.llm.cost_usd(),
        trace.llm.input_tokens,
        trace.llm.output_tokens,
    )
    st.subheader(f"Retrieved chunks ({len(trace.retrieved)})")
    for c in trace.retrieved:
        _chunk_card(c)


def _render_agent(trace: AgentTrace) -> None:
    chunks_by_id = {c.chunk_id: c for c in trace.used_chunks}
    all_seen: dict[str, FusedChunk] = dict(chunks_by_id)
    for step in trace.steps:
        if step.tool == "retrieve":
            for c in step.output:
                all_seen.setdefault(c.chunk_id, c)

    st.markdown(_render_answer_with_citations(trace.answer, all_seen), unsafe_allow_html=True)
    st.divider()
    _stats_row(
        "agent",
        trace.latency_s,
        trace.as_llm_result().cost_usd(),
        trace.input_tokens,
        trace.output_tokens,
    )
    st.caption(
        f"steps: {len(trace.steps)} · "
        f"retrieve calls: {sum(1 for s in trace.steps if s.tool == 'retrieve')} · "
        f"cache_read tok: {trace.cache_read_tokens:,}"
    )

    st.subheader("Agent steps")
    for i, step in enumerate(trace.steps, 1):
        if step.tool == "retrieve":
            q = step.input.get("query", "?")
            chunks = step.output
            with st.expander(f"#{i} retrieve — _{q}_ → {len(chunks)} chunks", expanded=i == 1):
                for c in chunks:
                    _chunk_card(c)
        elif step.tool == "reflect":
            sufficient = step.input.get("sufficient")
            badge = "✅ sufficient" if sufficient else "🔄 insufficient — re-retrieving"
            with st.expander(f"#{i} reflect — {badge}"):
                st.write(step.input.get("notes", ""))
        elif step.tool == "answer":
            with st.expander(f"#{i} answer — {len(step.input.get('used_chunk_ids', []))} citations"):
                st.code(", ".join(step.input.get("used_chunk_ids", [])))


def _check_index() -> bool:
    try:
        chunks = all_chunks()
    except Exception as e:
        st.error(f"Could not open the vector store: {e}")
        return False
    if not chunks:
        st.warning(
            "No documents in the index. Run `python scripts/ingest.py` first.",
            icon="⚠️",
        )
        return False
    st.caption(f"Index: {len(chunks)} chunks · model: `{settings.embedding_model}`")
    return True


def _resume_panel() -> tuple[list[FusedChunk], set[str], str]:
    """Sidebar control for the user's resume.

    Returns (extra_chunks, exclude_doc_ids, status_text). When the user uploads
    or pastes a resume, those chunks are forced ahead of persistent retrieval
    AND the indexed sample resume is excluded so the two don't mix.
    """
    st.sidebar.subheader("Your resume")
    source = st.sidebar.radio(
        "Source",
        options=["indexed corpus", "upload / paste"],
        index=0,
        help=(
            "`indexed corpus` uses whatever was loaded by `scripts/ingest.py` "
            "(the sample resume in this repo). `upload / paste` keeps your "
            "resume in this session only — never written to disk."
        ),
    )
    if source == "indexed corpus":
        return [], set(), "using indexed sample resume"

    uploaded = st.sidebar.file_uploader(
        "Upload a file",
        type=["md", "txt", "pdf", "docx"],
        help="Stays in this browser session. Not written to disk.",
    )
    pasted = st.sidebar.text_area(
        "...or paste resume text",
        height=160,
        placeholder="Paste your resume here as plain text or Markdown.",
    )

    text = ""
    label = ""
    if uploaded is not None:
        try:
            text = extract_text(uploaded.name, uploaded.read())
            label = f"uploaded {uploaded.name} ({len(text):,} chars)"
        except Exception as e:
            st.sidebar.error(f"Could not extract text: {e}")
            return [], set(), "upload failed"
    elif pasted.strip():
        text = pasted
        label = f"pasted ({len(text):,} chars)"

    if not text.strip():
        st.sidebar.info("Upload a file or paste text to enable session resume.")
        return [], set(), "no resume provided"

    chunks = make_session_chunks(text, doc_id=SESSION_DOC_ID)
    st.sidebar.success(f"{label} · {len(chunks)} chunk(s)")
    with st.sidebar.expander("Preview", expanded=False):
        st.text(text[:1500] + ("…" if len(text) > 1500 else ""))
    return chunks, {INDEXED_RESUME_DOC_ID}, label


# ---- UI ----

st.title("Agentic RAG — trace viewer")

with st.sidebar:
    st.header("Query")
    question = st.text_area(
        "Ask the corpus",
        value="Compare my resume to the AI Engineer JD at Anthros Labs. List major gaps, partial matches, and strengths.",
        height=120,
    )
    mode = st.radio(
        "Pipeline",
        options=["agent", "baseline"],
        index=0,
        help="`baseline` = single retrieve → generate. `agent` = tool-use loop with re-retrieval.",
    )
    if mode == "baseline":
        retrieval_mode = st.selectbox(
            "Retrieval mode",
            options=["hybrid", "hybrid_rerank", "dense", "bm25"],
            index=0,
        )
    else:
        retrieval_mode = "hybrid"
    run = st.button("Run", type="primary", use_container_width=True)
    st.divider()

extra_chunks, exclude_doc_ids, resume_status = _resume_panel()

with st.sidebar:
    st.divider()
    st.caption(f"Generator: `{settings.generator_model if settings.llm_provider == 'anthropic' else settings.deepseek_model if settings.llm_provider == 'deepseek' else settings.openai_model}` (`{settings.llm_provider}`)")
    st.caption(f"Resume: {resume_status}")

if not _check_index():
    st.stop()

if not run:
    st.info("Pick a question and click **Run** in the sidebar.")
    st.stop()

with st.spinner(f"Running {mode}…"):
    t0 = time.perf_counter()
    if mode == "baseline":
        trace = pipeline_answer(
            question,
            mode=retrieval_mode,
            extra_chunks=extra_chunks or None,
            exclude_doc_ids=exclude_doc_ids or None,
        )
        st.success(f"done in {time.perf_counter() - t0:.2f}s")
        _render_baseline(trace)
    else:
        trace = agent_run(
            question,
            extra_chunks=extra_chunks or None,
            exclude_doc_ids=exclude_doc_ids or None,
        )
        st.success(f"done in {time.perf_counter() - t0:.2f}s")
        _render_agent(trace)
