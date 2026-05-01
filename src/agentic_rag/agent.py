"""Agentic RAG: tool-use loop with self-reflection over hybrid retrieval.

Flow:
  1. Agent receives the user question.
  2. It calls `retrieve` (one or more times, optionally narrowing the query).
  3. After each retrieval it can call `reflect` to judge sufficiency.
  4. When confident, it calls `answer` with citations.

Compared to baseline pipeline.py, this loop can re-query when the first
retrieval is weak — the headline behavior we measure in M3.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from anthropic import Anthropic

from agentic_rag.config import settings
from agentic_rag.llm import LLMResult
from agentic_rag.logging import get_logger
from agentic_rag.retriever import FusedChunk, hybrid_query

log = get_logger(__name__)

AGENT_SYSTEM_PROMPT = """You are an agentic research assistant for a job-seeking workflow.

You have these tools:

- `retrieve(query, top_k)` — search the indexed corpus (resume, JDs, company notes). Returns ranked chunks.
- `reflect(notes)` — internal scratchpad for stating whether retrieved evidence is sufficient. Returns nothing; it just structures your thinking before deciding to answer or re-retrieve.
- `answer(text, used_chunk_ids)` — finalize the answer with citations. Every factual claim must cite [chunk:<id>]. Refuse to fabricate experience.

Operating rules:

1. Start by calling `retrieve` with the user's question or a more focused sub-query.
2. If the top results don't clearly answer the question, call `reflect` to articulate what's missing, then `retrieve` again with a refined query. Do this at most twice.
3. When confident, call `answer`. Cite inline using [chunk:<id>]. If the corpus lacks evidence for a claim, say so explicitly instead of inventing it.

Be terse. Do not narrate plans — just call the right tool."""


TOOLS: list[dict] = [
    {
        "name": "retrieve",
        "description": "Search the indexed corpus and return the top ranked chunks.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "top_k": {"type": "integer", "default": 8, "description": "Number of chunks."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "reflect",
        "description": "Briefly note whether the retrieved evidence is sufficient and what (if anything) is missing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "notes": {"type": "string"},
                "sufficient": {"type": "boolean"},
            },
            "required": ["notes", "sufficient"],
        },
    },
    {
        "name": "answer",
        "description": "Finalize the answer with inline [chunk:<id>] citations.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "used_chunk_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text", "used_chunk_ids"],
        },
    },
]


@dataclass
class AgentStep:
    tool: str
    input: dict
    output: Any


@dataclass
class AgentTrace:
    question: str
    steps: list[AgentStep] = field(default_factory=list)
    answer: str = ""
    used_chunks: list[FusedChunk] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    latency_s: float = 0.0

    def as_llm_result(self) -> LLMResult:
        return LLMResult(
            text=self.answer,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
        )

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "steps": [
                {"tool": s.tool, "input": s.input, "output_summary": _summarize(s.output)}
                for s in self.steps
            ],
            "used_chunk_ids": [c.chunk_id for c in self.used_chunks],
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_creation_tokens": self.cache_creation_tokens,
                "cost_usd": round(self.as_llm_result().cost_usd(), 6),
            },
            "latency_s": round(self.latency_s, 3),
        }


def _summarize(output: Any) -> Any:
    if isinstance(output, list) and output and isinstance(output[0], FusedChunk):
        return [{"chunk_id": c.chunk_id, "rrf_score": round(c.rrf_score, 4)} for c in output]
    return output


def _format_chunks_for_tool_result(chunks: list[FusedChunk]) -> str:
    if not chunks:
        return "(no results)"
    blocks = []
    for c in chunks:
        blocks.append(f"[chunk:{c.chunk_id}] (source: {c.source})\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def _client() -> Anthropic:
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set.")
    return Anthropic(api_key=settings.anthropic_api_key)


def run(
    question: str,
    max_iters: int = 6,
    model: str | None = None,
    max_tokens: int = 1024,
) -> AgentTrace:
    """Run the agent loop until it calls `answer` or hits max_iters."""
    client = _client()
    trace = AgentTrace(question=question)
    seen_chunks: dict[str, FusedChunk] = {}

    messages: list[dict] = [
        {"role": "user", "content": question},
    ]

    t0 = time.perf_counter()
    for _ in range(max_iters):
        response = client.messages.create(
            model=model or settings.generator_model,
            max_tokens=max_tokens,
            system=[
                {
                    "type": "text",
                    "text": AGENT_SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=TOOLS,
            messages=messages,
        )

        usage = response.usage
        trace.input_tokens += getattr(usage, "input_tokens", 0)
        trace.output_tokens += getattr(usage, "output_tokens", 0)
        trace.cache_read_tokens += getattr(usage, "cache_read_input_tokens", 0) or 0
        trace.cache_creation_tokens += getattr(usage, "cache_creation_input_tokens", 0) or 0

        if response.stop_reason != "tool_use":
            # Model declined to use a tool — capture any text and stop.
            text = "".join(b.text for b in response.content if b.type == "text")
            trace.answer = trace.answer or text
            break

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        # Append assistant turn to history
        messages.append({"role": "assistant", "content": response.content})

        tool_results: list[dict] = []
        finalized = False

        for tu in tool_uses:
            name = tu.name
            tool_input = tu.input or {}

            if name == "retrieve":
                chunks = hybrid_query(
                    tool_input.get("query", question),
                    top_k=tool_input.get("top_k") or settings.top_k,
                )
                for c in chunks:
                    seen_chunks[c.chunk_id] = c
                trace.steps.append(AgentStep(tool=name, input=tool_input, output=chunks))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": _format_chunks_for_tool_result(chunks),
                    }
                )

            elif name == "reflect":
                trace.steps.append(AgentStep(tool=name, input=tool_input, output="ok"))
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": tu.id, "content": "noted"}
                )

            elif name == "answer":
                used_ids = tool_input.get("used_chunk_ids", [])
                trace.answer = tool_input.get("text", "")
                trace.used_chunks = [seen_chunks[i] for i in used_ids if i in seen_chunks]
                trace.steps.append(AgentStep(tool=name, input=tool_input, output="finalized"))
                finalized = True

            else:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": f"unknown tool: {name}",
                        "is_error": True,
                    }
                )

        if finalized:
            break

        messages.append({"role": "user", "content": tool_results})

    trace.latency_s = time.perf_counter() - t0
    if not trace.answer:
        log.warning("Agent ran out of iterations without calling `answer`.")
        trace.answer = "(agent did not finalize an answer within iteration budget)"
    return trace


def trace_to_json(trace: AgentTrace) -> str:
    return json.dumps(trace.to_dict(), indent=2)
