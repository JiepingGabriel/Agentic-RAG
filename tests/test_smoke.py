"""Smoke tests that exercise the offline pipeline (no API key required).

Run: pytest -q
"""

from pathlib import Path

import pytest

from agentic_rag.chunker import chunk_text
from agentic_rag.eval import _hit_at_k, _reciprocal_rank, load_eval_set


def test_chunker_basic():
    text = "Para one is short.\n\nPara two is also short.\n\nPara three closes."
    chunks = chunk_text(text, doc_id="test", source="test.md")
    assert chunks
    assert all(c.doc_id == "test" for c in chunks)
    assert all(c.text for c in chunks)


def test_chunker_long_paragraph_splits():
    long = ". ".join(f"Sentence number {i} is here" for i in range(200))
    chunks = chunk_text(long, doc_id="long", source="x.md", chunk_size=80, overlap=10)
    assert len(chunks) > 1


def test_hit_at_k():
    assert _hit_at_k(["a", "b", "c"], {"b"}, 5) == 1.0
    assert _hit_at_k(["a", "b", "c"], {"z"}, 5) == 0.0
    assert _hit_at_k(["a", "b", "c", "d", "e", "f"], {"f"}, 5) == 0.0


def test_reciprocal_rank():
    assert _reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert _reciprocal_rank(["a", "b", "c"], {"b"}) == 0.5
    assert _reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_eval_set_loads():
    path = Path(__file__).resolve().parents[1] / "data" / "eval" / "eval_set.jsonl"
    if not path.exists():
        pytest.skip("eval set not present")
    examples = load_eval_set(path)
    assert examples
    for ex in examples:
        assert ex.question
        assert isinstance(ex.relevant_doc_ids, list)
