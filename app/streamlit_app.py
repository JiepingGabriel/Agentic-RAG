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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..24,400,0,0&display=block');

:root {
  --bg: #08080b;
  --surface-1: #0f0f13;
  --surface-2: #15151b;
  --surface-3: #1c1c24;
  --border: #25252d;
  --border-bright: #32323c;
  --text-1: #f5f5f7;
  --text-2: #a1a1aa;
  --text-3: #6b6b73;
  --brand: #a78bfa;
  --brand-2: #60a5fa;
  --brand-grad: linear-gradient(135deg, #ddd6fe 0%, #a5b4fc 35%, #93c5fd 100%);
  --brand-soft: rgba(139, 92, 246, 0.10);
  --brand-edge: rgba(139, 92, 246, 0.30);
  --shadow-sm: 0 1px 2px rgba(0,0,0,0.3), 0 1px 0 rgba(255,255,255,0.04) inset;
  --shadow-md: 0 4px 16px rgba(0,0,0,0.4), 0 1px 0 rgba(255,255,255,0.05) inset;
  --shadow-glow: 0 8px 32px rgba(139,92,246,0.18);
  --ease: cubic-bezier(0.16, 1, 0.3, 1);
}

/* ============ Global typography ============ */
html, body, .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11';
  color: var(--text-1);
}
.stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp p, .stApp span:not([class*="material"]):not([class*="icon"]),
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label, .stApp div {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
}
/* Material Icons / Material Symbols must keep their own font (Streamlit uses
   them for sidebar collapse arrow, file uploader icon, etc.). Without this
   override our Inter rule clobbers the icon font and the literal icon name
   ('keyboard_double_arrow_left', 'upload', etc.) leaks as text. */
.material-icons, .material-symbols-outlined, .material-symbols-rounded,
.material-symbols-sharp,
[class*="material-icons"], [class*="material-symbols"] {
  font-family: 'Material Symbols Outlined', 'Material Symbols Rounded', 'Material Icons' !important;
}
/* Monospace surfaces (citations, metric values, step tags) */
code, pre, .cite-pill, [data-testid="stMetricValue"], .step-tag {
  font-family: 'JetBrains Mono', ui-monospace, "SF Mono", Menlo, monospace !important;
}

/* ============ Background with subtle radial accent ============ */
.stApp {
  background:
    radial-gradient(ellipse 90% 55% at 50% -10%, rgba(139,92,246,0.08), transparent 65%),
    radial-gradient(ellipse 60% 40% at 90% 10%, rgba(96,165,250,0.05), transparent 60%),
    var(--bg) !important;
}

/* ============ Layout ============ */
.block-container { padding-top: 2.25rem !important; padding-bottom: 5rem !important; max-width: 1240px !important; }

/* ============ Hero ============ */
.hero { padding: 0.5rem 0 1.75rem 0; border-bottom: 1px solid var(--border); margin-bottom: 2rem; }
.hero-title {
  font-size: 2.6rem; font-weight: 800; line-height: 1.05;
  margin: 0 0 0.5rem 0;
  letter-spacing: -0.04em;
  background: var(--brand-grad);
  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub {
  color: var(--text-2); font-size: 1.05rem; line-height: 1.55;
  max-width: 680px; margin: 0 0 1.25rem 0; font-weight: 400;
}
.hero-sep { color: var(--text-3); font-weight: 300; margin: 0 0.25rem; -webkit-text-fill-color: var(--text-3); }

.hero-badges { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-badge {
  display: inline-flex; align-items: center; gap: 0.5rem;
  background: linear-gradient(135deg, rgba(139,92,246,0.08), rgba(96,165,250,0.04));
  border: 1px solid var(--brand-edge); color: #ddd6fe;
  padding: 0.38rem 0.85rem; border-radius: 999px;
  font-size: 0.78rem; font-weight: 500; letter-spacing: -0.005em;
  transition: all 220ms var(--ease);
  backdrop-filter: blur(8px);
  font-family: 'JetBrains Mono', ui-monospace, monospace !important;
}
.hero-badge svg { width: 13px; height: 13px; stroke: currentColor; flex-shrink: 0; opacity: 0.85; }
.hero-badge:hover { transform: translateY(-1px); border-color: rgba(139,92,246,0.5); box-shadow: 0 4px 12px rgba(139,92,246,0.15); }
.hero-badge.muted { background: rgba(156,163,175,0.04); border-color: rgba(156,163,175,0.18); color: var(--text-2); }
.hero-badge.muted svg { opacity: 0.7; }

/* ============ Section header ============ */
.section-h {
  font-size: 0.7rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.14em; color: var(--text-3);
  margin: 2rem 0 0.85rem 0;
}

/* ============ Answer card ============ */
.answer-card {
  background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 16px;
  padding: 1.5rem 1.75rem; margin: 0.5rem 0 1.25rem 0;
  font-size: 0.95rem; line-height: 1.7;
  box-shadow: var(--shadow-sm);
}
.answer-card.empty { background: transparent; border-style: dashed; border-color: var(--border-bright); }
.answer-card a { color: var(--brand); }

/* ============ Citation pill ============ */
.cite-pill {
  display: inline-block;
  background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(99,102,241,0.10));
  color: #c4b5fd; padding: 0.08rem 0.48rem; border-radius: 5px;
  font-size: 0.72rem; font-weight: 500;
  margin: 0 0.14rem; vertical-align: baseline;
  border: 1px solid rgba(139,92,246,0.35);
  letter-spacing: -0.01em;
  transition: all 150ms ease;
}
.cite-pill:hover { border-color: rgba(139,92,246,0.6); transform: translateY(-1px); }
.cite-pill.unknown { background: rgba(156,163,175,0.06); color: var(--text-3); border-color: rgba(156,163,175,0.2); }

/* ============ Metric cards ============ */
[data-testid="stMetric"] {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important; padding: 0.95rem 1.15rem !important;
  transition: all 200ms var(--ease);
  box-shadow: var(--shadow-sm);
}
[data-testid="stMetric"]:hover { border-color: var(--border-bright) !important; transform: translateY(-1px); }
[data-testid="stMetricValue"] {
  font-size: 1.4rem !important; font-weight: 600 !important;
  letter-spacing: -0.02em !important; color: var(--text-1) !important;
}
[data-testid="stMetricLabel"] p {
  font-size: 0.7rem !important; text-transform: uppercase;
  letter-spacing: 0.12em !important; color: var(--text-3) !important;
  font-weight: 500 !important;
}

/* ============ Expander cards ============ */
[data-testid="stExpander"] {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  margin-bottom: 0.55rem;
  transition: all 180ms var(--ease);
  overflow: hidden;
}
[data-testid="stExpander"]:hover { border-color: var(--border-bright) !important; }
[data-testid="stExpander"] summary {
  padding: 0.85rem 1.1rem !important;
  font-weight: 500; font-size: 0.875rem;
  cursor: pointer;
}
[data-testid="stExpander"] summary:hover { background: var(--surface-2); }

/* ============ Step tags ============ */
.step-tag {
  display: inline-block; padding: 0.12rem 0.55rem; border-radius: 5px;
  font-size: 0.65rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.1em; margin-right: 0.6rem;
}
.step-tag.retrieve { background: rgba(96,165,250,0.12); color: #93c5fd; border: 1px solid rgba(96,165,250,0.32); }
.step-tag.reflect  { background: rgba(245,158,11,0.12); color: #fcd34d; border: 1px solid rgba(245,158,11,0.32); }
.step-tag.answer   { background: rgba(16,185,129,0.12); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.32); }

/* ============ Sidebar ============ */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c0c10 0%, #08080b 100%) !important;
  border-right: 1px solid var(--border);
  backdrop-filter: blur(12px);
  min-width: 340px !important;
  max-width: 340px !important;
  width: 340px !important;
}
section[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; padding-bottom: 3rem; padding-left: 1.25rem; padding-right: 1.25rem; }
section[data-testid="stSidebar"] h3 {
  font-size: 0.7rem !important; font-weight: 600 !important;
  text-transform: uppercase; letter-spacing: 0.14em;
  color: var(--text-3) !important;
  margin: 1.65rem 0 0.65rem 0 !important;
}
section[data-testid="stSidebar"] hr { border-color: var(--border) !important; margin: 1.1rem 0 !important; }
section[data-testid="stSidebar"] label {
  font-size: 0.85rem !important; font-weight: 500 !important;
  color: var(--text-2) !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: var(--text-3) !important; font-size: 0.78rem !important;
}

/* ============ Radio — segmented control feel ============ */
[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex !important;
  gap: 0.35rem !important;
}
/* vertical (default) — full-width card stack */
[data-testid="stRadio"] > div[role="radiogroup"]:not([aria-orientation="horizontal"]) {
  flex-direction: column !important;
}
[data-testid="stRadio"] > div[role="radiogroup"]:not([aria-orientation="horizontal"]) label {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9px !important;
  padding: 0.65rem 0.9rem !important;
  cursor: pointer !important;
  transition: all 200ms var(--ease) !important;
  margin: 0 !important;
}
[data-testid="stRadio"] > div[role="radiogroup"]:not([aria-orientation="horizontal"]) label:hover {
  border-color: var(--border-bright) !important;
  background: var(--surface-2) !important;
}
[data-testid="stRadio"] > div[role="radiogroup"]:not([aria-orientation="horizontal"]) label:has(input:checked) {
  background: linear-gradient(135deg, rgba(139,92,246,0.12), rgba(99,102,241,0.06)) !important;
  border-color: rgba(139,92,246,0.45) !important;
  box-shadow: 0 0 0 3px rgba(139,92,246,0.08), var(--shadow-sm) !important;
}
/* horizontal — true iOS-style segmented control */
[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] {
  flex-direction: row !important;
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 3px;
  gap: 0 !important;
}
[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label {
  flex: 1 !important;
  background: transparent !important;
  border: none !important;
  border-radius: 7px !important;
  padding: 0.5rem !important;
  margin: 0 !important;
  text-align: center;
  display: flex !important; align-items: center !important; justify-content: center !important;
  transition: all 180ms var(--ease) !important;
  cursor: pointer !important;
}
[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:hover {
  background: var(--surface-2) !important;
}
[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(99,102,241,0.10)) !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.06) inset, 0 1px 3px rgba(0,0,0,0.3) !important;
}
/* hide native radio dot universally */
[data-testid="stRadio"] label > div:first-child > div { display: none !important; }
[data-testid="stRadio"] label > div:last-child { width: 100%; }
[data-testid="stRadio"] label > div:last-child p {
  font-size: 0.875rem !important; font-weight: 500 !important;
  color: var(--text-1) !important; margin: 0 !important;
}

/* ============ Buttons ============ */
[data-testid="stButton"] button {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-1) !important;
  border-radius: 10px !important;
  padding: 0.7rem 0.95rem !important;
  font-weight: 500 !important;
  font-size: 0.875rem !important;
  letter-spacing: -0.005em !important;
  transition: all 200ms var(--ease) !important;
  box-shadow: var(--shadow-sm);
  height: auto !important;
  min-height: 0 !important;
  white-space: nowrap !important;
  text-align: left !important;
  justify-content: flex-start !important;
  width: 100% !important;
  line-height: 1.3 !important;
}
[data-testid="stButton"] button > div { justify-content: flex-start !important; }
[data-testid="stButton"] button:hover {
  background: var(--surface-2) !important;
  border-color: rgba(139,92,246,0.35) !important;
  transform: translateY(-1px);
  box-shadow: var(--shadow-md), 0 4px 12px rgba(139,92,246,0.08);
}
[data-testid="stButton"] button:active { transform: translateY(0); }

/* primary button (Run) */
[data-testid="stButton"] button[kind="primary"] {
  background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%) !important;
  border: 1px solid rgba(124,58,237,0.6) !important;
  color: #ffffff !important;
  font-weight: 600 !important;
  font-size: 0.95rem !important;
  padding: 0.75rem !important;
  letter-spacing: 0.005em !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.15) inset, 0 6px 16px rgba(139,92,246,0.30) !important;
}
[data-testid="stButton"] button[kind="primary"]:hover {
  filter: brightness(1.12);
  transform: translateY(-1px);
  box-shadow: 0 1px 0 rgba(255,255,255,0.2) inset, 0 10px 24px rgba(139,92,246,0.4) !important;
}

/* ============ Text areas / inputs ============ */
[data-testid="stTextArea"] textarea,
[data-testid="stTextInput"] input {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  color: var(--text-1) !important;
  border-radius: 9px !important;
  font-size: 0.875rem !important;
  font-family: 'Inter', sans-serif !important;
  transition: all 180ms var(--ease) !important;
  line-height: 1.55 !important;
}
[data-testid="stTextArea"] textarea:focus,
[data-testid="stTextInput"] input:focus {
  border-color: var(--brand) !important;
  box-shadow: 0 0 0 3px rgba(139,92,246,0.15) !important;
  outline: none !important;
}

/* ============ Selectbox ============ */
[data-testid="stSelectbox"] > div > div {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  border-radius: 9px !important;
}
[data-testid="stSelectbox"] > div > div:hover { border-color: var(--border-bright) !important; }

/* ============ File uploader — hide all native chrome, keep button only ============ */
[data-testid="stFileUploader"] section {
  background: var(--surface-1) !important;
  border: 1px dashed var(--border-bright) !important;
  border-radius: 10px !important;
  transition: all 200ms var(--ease) !important;
  padding: 0.9rem !important;
  text-align: center;
}
[data-testid="stFileUploader"] section:hover {
  border-color: var(--brand) !important;
  background: var(--surface-2) !important;
}
/* Hide the entire drop-zone instructions area (icon + copy). The button
   label alone is sufficient affordance and avoids depending on Material
   Icons font availability. */
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploader"] section > div > :first-child {
  display: none !important;
}
[data-testid="stFileUploader"] section > div {
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
}
/* Target ONLY the upload button inside the dashed dropzone, not other
   buttons (e.g. tooltips, clear-file) elsewhere in stFileUploader. */
[data-testid="stFileUploaderDropzone"] button {
  background: var(--surface-2) !important;
  border: 1px solid var(--border-bright) !important;
  color: var(--text-1) !important;
  font-weight: 500 !important;
  padding: 0.55rem 1.5rem !important;
  border-radius: 8px !important;
  width: auto !important;
  min-width: 0 !important;
  white-space: nowrap !important;
  margin: 0 auto !important;
  position: relative !important;
}
/* Hide every native child of the upload button (icon span + label span).
   This is more reliable than font-size:0, which can be overridden by
   inline child styles. */
[data-testid="stFileUploaderDropzone"] button > * {
  display: none !important;
}
/* Inject our own clean label, dodging Streamlit's icon system entirely */
[data-testid="stFileUploaderDropzone"] button::before {
  content: "Choose a file";
  font-family: 'Inter', -apple-system, system-ui, sans-serif;
  font-size: 0.82rem !important;
  font-weight: 500;
  color: var(--text-1);
  letter-spacing: -0.005em;
}
[data-testid="stFileUploaderDropzone"] button:hover {
  background: var(--brand-soft) !important;
  border-color: var(--brand) !important;
  transform: translateY(-1px);
}
[data-testid="stFileUploaderDropzone"] button:hover::before { color: #ddd6fe; }
/* Hide the file size hint that Streamlit puts as a sub-label */
[data-testid="stFileUploader"] small { display: none !important; }

/* ============ Hide sidebar collapse button (broken icon font) ============ */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
[aria-label="Close sidebar"],
[aria-label="Open sidebar"],
button[kind="headerNoPadding"] {
  display: none !important;
}

/* ============ Alerts (success/info/warning) ============ */
[data-testid="stAlert"] {
  border-radius: 10px !important;
  border: 1px solid var(--border) !important;
  background: var(--surface-1) !important;
  padding: 0.75rem 1rem !important;
}
section[data-testid="stSidebar"] [data-testid="stAlert"] {
  padding: 0.6rem 0.85rem !important;
  font-size: 0.82rem !important;
}

/* spinner / connection status hidden */
[data-testid="stStatusWidget"] { display: none !important; }
.stAppDeployButton { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }

/* dividers */
hr { border-color: var(--border) !important; margin: 0.85rem 0 !important; }

/* code inline */
code { font-size: 0.85em; background: var(--surface-2) !important; padding: 0.1em 0.4em !important; border-radius: 4px; border: 1px solid var(--border); }

/* h1/h2/h3 in main content (st.header etc.) */
.main h1, .main h2, .main h3 { letter-spacing: -0.025em; font-weight: 700; }

/* scrollbars */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 5px; }
::-webkit-scrollbar-thumb:hover { background: var(--border-bright); }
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


_ICON_BOLT = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>'
)
_ICON_DATABASE = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
    '<path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
    '<path d="M3 12a9 3 0 0 0 18 0"/></svg>'
)
_ICON_LAYERS = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M12 2 2 7l10 5 10-5-10-5Z"/>'
    '<path d="m2 17 10 5 10-5"/>'
    '<path d="m2 12 10 5 10-5"/></svg>'
)
_ICON_SHIELD = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/></svg>'
)


def _hero(corpus_chunks: int, gen_model: str, provider: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
          <h1 class="hero-title">Agentic RAG <span class="hero-sep">/</span> JD &middot; Resume Analyst</h1>
          <p class="hero-sub">
            Hybrid retrieval, tool-use agent loop with self-reflection, and an
            evaluation harness — applied to JD ↔ resume gap analysis.
          </p>
          <div class="hero-badges">
            <span class="hero-badge">{_ICON_BOLT}<span>{provider} · {gen_model}</span></span>
            <span class="hero-badge">{_ICON_DATABASE}<span>{corpus_chunks} chunks indexed</span></span>
            <span class="hero-badge">{_ICON_LAYERS}<span>BM25 + dense + RRF + reranker</span></span>
            <span class="hero-badge muted">{_ICON_SHIELD}<span>your inputs stay in-session</span></span>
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
        "Resume file",
        type=["md", "txt", "pdf", "docx"],
        key="resume_uploader",
        label_visibility="collapsed",
    )
    st.sidebar.caption("MD / TXT / PDF / DOCX · stays local, never written to disk")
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
        st.sidebar.caption("Upload a file or paste text to begin.")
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

    options = [title for _, title in indexed_jds]
    options.append("+  Upload or paste your own")
    choice = st.sidebar.radio(
        "Source",
        options=options,
        index=0 if indexed_jds else len(options) - 1,
        key="jd_source",
        label_visibility="collapsed",
    )

    all_indexed_jd_ids = {doc_id for doc_id, _ in indexed_jds}

    if choice == "+  Upload or paste your own":
        uploaded = st.sidebar.file_uploader(
            "JD file",
            type=["md", "txt", "pdf", "docx"],
            key="jd_uploader",
            label_visibility="collapsed",
        )
        st.sidebar.caption("MD / TXT / PDF / DOCX · stays local, never written to disk")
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
            st.sidebar.caption("Upload a JD or paste text to begin.")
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
            "Compare to JD": (
                f"Compare my resume to the {jd_label} role. List major gaps, "
                f"partial matches, and strengths. Cite resume bullets and JD lines."
            ),
            "Biggest gap": (
                f"What is the single biggest gap between my resume and the "
                f"{jd_label} role? What concrete experience should I add to close it?"
            ),
            "Best-fit project": (
                f"Of my projects and research, which aligns best with the "
                f"{jd_label} requirements? Justify with specific JD lines and "
                f"resume bullets."
            ),
            "Should I apply?": (
                f"Given my resume, should I apply for the {jd_label} role right "
                f"now, or close one gap first? Make a decision and justify it."
            ),
        }
        for i, (label, prompt) in enumerate(templates.items()):
            if st.sidebar.button(label, key=f"tmpl_{i}", use_container_width=True):
                st.session_state["question_text"] = prompt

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
    run = st.button("Run", type="primary", use_container_width=True)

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
