"""Agentic RAG: provider-agnostic tool-use loop with self-reflection.

Flow:
  1. Agent receives the user question.
  2. Calls `retrieve` (one or more times, optionally narrowing the query).
  3. Optionally calls `reflect` to articulate sufficiency before re-retrieving.
  4. Calls `answer` with citations to finalize.

Works with Anthropic, DeepSeek, and OpenAI via the llm/ provider abstraction.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from agentic_rag.llm import (
    AgentMessage,
    LLMResult,
    ToolDef,
    ToolResult,
    chat_with_tools,
    resolve_provider,
)
from agentic_rag.logging import get_logger
from agentic_rag.retriever import FusedChunk, hybrid_query

log = get_logger(__name__)

AGENT_SYSTEM_PROMPT = """You are an agentic research assistant for a job-seeking workflow.

You have these tools:

- `retrieve(query, top_k)` — search the indexed corpus (resume, JDs, company notes). Returns ranked chunks.
- `reflect(notes, sufficient)` — internal scratchpad for stating whether retrieved evidence is sufficient. It just structures your thinking before deciding to answer or re-retrieve.
- `answer(text, used_chunk_ids)` — finalize the answer with citations. Every factual claim must cite [chunk:<id>]. Refuse to fabricate experience.

Operating rules:

1. Start by calling `retrieve` with the user's question or a more focused sub-query.
2. If the top results don't clearly answer the question, call `reflect` to articulate what's missing, then `retrieve` again with a refined query. Do this at most twice.
3. When confident, call `answer`. Cite inline using [chunk:<id>]. If the corpus lacks evidence for a claim, say so explicitly instead of inventing it.

Be terse. Do not narrate plans — just call the right tool."""


TOOLS: list[ToolDef] = [
    ToolDef(
        name="retrieve",
        description="Search the indexed corpus and return the top ranked chunks.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query"],
        },
    ),
    ToolDef(
        name="reflect",
        description="Briefly note whether the retrieved evidence is sufficient and what (if anything) is missing.",
        input_schema={
            "type": "object",
            "properties": {
                "notes": {"type": "string"},
                "sufficient": {"type": "boolean"},
            },
            "required": ["notes", "sufficient"],
        },
    ),
    ToolDef(
        name="answer",
        description="Finalize the answer with inline [chunk:<id>] citations.",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "used_chunk_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["text", "used_chunk_ids"],
        },
    ),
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
    provider: str = ""
    model: str = ""

    def as_llm_result(self) -> LLMResult:
        return LLMResult(
            text=self.answer,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
            provider=self.provider,
            model=self.model,
        )

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "provider": self.provider,
            "model": self.model,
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
    blocks = [f"[chunk:{c.chunk_id}] (source: {c.source})\n{c.text}" for c in chunks]
    return "\n\n---\n\n".join(blocks)


def run(
    question: str,
    max_iters: int = 6,
    model: str | None = None,
    max_tokens: int = 4096,
    extra_chunks: list[FusedChunk] | None = None,
    exclude_doc_ids: set[str] | None = None,
) -> AgentTrace:
    """Run the agent loop until it calls `answer` or hits max_iters.

    `extra_chunks` are injected (and ranked first) on every retrieve call,
    so a session-uploaded resume always reaches the agent. `exclude_doc_ids`
    filters out matching docs from the persistent retrieval — typically used
    to avoid mixing the indexed sample resume with an uploaded one.
    """
    provider = resolve_provider()
    trace = AgentTrace(question=question, provider=provider.name)
    seen_chunks: dict[str, FusedChunk] = {}
    extra_chunks = extra_chunks or []
    exclude_doc_ids = exclude_doc_ids or set()

    messages: list[AgentMessage] = [AgentMessage(role="user", text=question)]

    t0 = time.perf_counter()
    for _ in range(max_iters):
        turn = chat_with_tools(
            system=AGENT_SYSTEM_PROMPT,
            messages=messages,
            tools=TOOLS,
            max_tokens=max_tokens,
            model=model,
        )

        trace.input_tokens += turn.usage.input_tokens
        trace.output_tokens += turn.usage.output_tokens
        trace.cache_read_tokens += turn.usage.cache_read_tokens
        trace.cache_creation_tokens += turn.usage.cache_creation_tokens
        trace.model = turn.model

        if not turn.tool_calls:
            # Model didn't call a tool — capture text and stop.
            trace.answer = trace.answer or (turn.text or "")
            break

        # Append assistant turn — include reasoning so DeepSeek reasoning models
        # can continue the thinking-mode conversation. Other providers ignore it.
        messages.append(
            AgentMessage(
                role="assistant",
                text=turn.text,
                tool_calls=turn.tool_calls,
                reasoning=turn.reasoning,
            )
        )

        tool_results: list[ToolResult] = []
        finalized = False

        for tc in turn.tool_calls:
            name = tc.name
            tool_input = tc.arguments or {}

            if name == "retrieve":
                chunks = hybrid_query(
                    tool_input.get("query", question),
                    top_k=tool_input.get("top_k") or 8,
                )
                if exclude_doc_ids:
                    chunks = [c for c in chunks if c.doc_id not in exclude_doc_ids]
                if extra_chunks:
                    chunks = list(extra_chunks) + chunks
                for c in chunks:
                    seen_chunks[c.chunk_id] = c
                trace.steps.append(AgentStep(tool=name, input=tool_input, output=chunks))
                tool_results.append(
                    ToolResult(
                        tool_call_id=tc.id,
                        content=_format_chunks_for_tool_result(chunks),
                    )
                )

            elif name == "reflect":
                trace.steps.append(AgentStep(tool=name, input=tool_input, output="ok"))
                tool_results.append(
                    ToolResult(tool_call_id=tc.id, content="noted")
                )

            elif name == "answer":
                used_ids = tool_input.get("used_chunk_ids", []) or []
                trace.answer = tool_input.get("text", "") or ""
                trace.used_chunks = [seen_chunks[i] for i in used_ids if i in seen_chunks]
                trace.steps.append(AgentStep(tool=name, input=tool_input, output="finalized"))
                finalized = True
                # OpenAI-compat requires a tool result for every tool_call
                tool_results.append(
                    ToolResult(tool_call_id=tc.id, content="finalized")
                )

            else:
                trace.steps.append(AgentStep(tool=name, input=tool_input, output="unknown"))
                tool_results.append(
                    ToolResult(
                        tool_call_id=tc.id,
                        content=f"unknown tool: {name}",
                        is_error=True,
                    )
                )

        if finalized:
            break

        messages.append(AgentMessage(role="tool", tool_results=tool_results))

    trace.latency_s = time.perf_counter() - t0
    if not trace.answer:
        log.warning("Agent ran out of iterations without calling `answer`.")
        trace.answer = "(agent did not finalize an answer within iteration budget)"
    return trace


def trace_to_json(trace: AgentTrace) -> str:
    return json.dumps(trace.to_dict(), indent=2)
