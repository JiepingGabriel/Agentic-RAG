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

st.set_page_config(page_title="Agentic RAG — trace viewer", layout="wide")

CITATION_RE = re.compile(r"\[chunk:([^\]]+)\]")
INDEXED_RESUME_DOC_ID = "resume"

DEFAULT_QUESTION = (
    "Compare my resume to the target JD. List major gaps, partial matches, and strengths."
)


# ---- rendering helpers ---------------------------------------------------------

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


# ---- input panels --------------------------------------------------------------

def _resume_panel() -> tuple[list[FusedChunk], set[str], str]:
    """Resume input: indexed sample OR upload/paste."""
    st.sidebar.subheader("1. Your resume")
    source = st.sidebar.radio(
        "Source",
        options=["indexed sample", "upload / paste"],
        index=0,
        key="resume_source",
        help="`upload / paste` keeps your resume in this session only — never written to disk.",
    )
    if source == "indexed sample":
        return [], set(), "indexed sample resume"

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
            label = f"uploaded {uploaded.name} ({len(text):,} chars)"
        except Exception as e:
            st.sidebar.error(f"Could not extract text: {e}")
            return [], set(), "upload failed"
    elif pasted.strip():
        text = pasted
        label = f"pasted ({len(text):,} chars)"

    if not text.strip():
        st.sidebar.info("Upload a file or paste text.")
        return [], set(), "no resume provided"

    chunks = make_session_chunks(text, doc_id=SESSION_DOC_ID)
    st.sidebar.success(f"{label} · {len(chunks)} chunk(s)")
    with st.sidebar.expander("Resume preview"):
        st.text(text[:1500] + ("…" if len(text) > 1500 else ""))
    return chunks, {INDEXED_RESUME_DOC_ID}, label


def _jd_panel(indexed_jds: list[tuple[str, str]]) -> tuple[
    list[FusedChunk], set[str], str | None
]:
    """Target-JD selector: pick from indexed OR upload/paste own.

    Returns (extra_chunks, exclude_doc_ids, jd_label_for_template).
    `exclude_doc_ids` always covers JDs the user did NOT select, so retrieval
    only sees the chosen JD plus the resume.
    """
    st.sidebar.subheader("2. Target JD")

    options = [f"📄 {title}" for _, title in indexed_jds]
    options.append("⬆️ Upload / paste a JD")
    choice = st.sidebar.radio(
        "Source",
        options=options,
        index=0 if indexed_jds else len(options) - 1,
        key="jd_source",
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
                label = f"uploaded {uploaded.name} ({len(text):,} chars)"
            except Exception as e:
                st.sidebar.error(f"Could not extract text: {e}")
                return [], all_indexed_jd_ids, None
        elif pasted.strip():
            text = pasted
            label = f"pasted JD ({len(text):,} chars)"

        if not text.strip():
            st.sidebar.info("Upload a JD or paste text.")
            return [], all_indexed_jd_ids, None

        chunks = make_session_chunks(text, doc_id=SESSION_JD_DOC_ID)
        st.sidebar.success(f"{label} · {len(chunks)} chunk(s)")
        with st.sidebar.expander("JD preview"):
            st.text(text[:1500] + ("…" if len(text) > 1500 else ""))

        # Try to extract a short label from first non-empty line of the text
        first_line = next(
            (ln.lstrip("#").strip() for ln in text.splitlines() if ln.strip()),
            "your target JD",
        )
        # Exclude all indexed JDs since user provided a custom one.
        return chunks, all_indexed_jd_ids, first_line

    # User picked an indexed JD
    idx = options.index(choice)
    chosen_doc_id, chosen_title = indexed_jds[idx]
    excludes = {doc_id for doc_id, _ in indexed_jds if doc_id != chosen_doc_id}
    st.sidebar.caption(f"Retrieval restricted to: `{chosen_doc_id}` + your resume")
    return [], excludes, chosen_title


def _question_panel(jd_label: str | None) -> str:
    """Question textarea + quick-fill buttons."""
    st.sidebar.subheader("3. Question")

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

    question = st.sidebar.text_area(
        "Ask",
        height=140,
        key="question_text",
    )
    return question


# ---- UI ------------------------------------------------------------------------

st.title("Agentic RAG — trace viewer")

if not _check_index():
    st.stop()

indexed_jds = list_indexed_jds()

with st.sidebar:
    resume_chunks, resume_excludes, resume_status = _resume_panel()
    st.divider()
    jd_chunks, jd_excludes, jd_label = _jd_panel(indexed_jds)
    st.divider()
    question = _question_panel(jd_label)
    st.divider()
    mode = st.radio(
        "Pipeline",
        options=["agent", "baseline"],
        index=0,
        key="pipeline_mode",
        help="`baseline` = single retrieve → generate. `agent` = tool-use loop with re-retrieval.",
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
    run = st.button("Run", type="primary", use_container_width=True)

    st.divider()
    gen_model = (
        settings.generator_model
        if settings.llm_provider == "anthropic"
        else settings.deepseek_model
        if settings.llm_provider == "deepseek"
        else settings.openai_model
    )
    st.caption(f"Generator: `{gen_model}` (`{settings.llm_provider}`)")
    st.caption(f"Resume: {resume_status}")
    st.caption(f"JD: {jd_label or '— none —'}")

# Compose filters from both panels
extra_chunks = list(resume_chunks) + list(jd_chunks)
exclude_doc_ids = resume_excludes | jd_excludes

if not run:
    st.info("Pick a resume, target JD, and question — then click **Run** in the sidebar.")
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
