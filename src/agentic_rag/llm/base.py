"""Provider-agnostic LLM types.

The agent loop and pipeline use these shapes; each Provider knows how to
serialize them to its own native format (Anthropic Messages, OpenAI Chat
Completions, etc.).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __iadd__(self, other: "TokenUsage") -> "TokenUsage":
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_creation_tokens += other.cache_creation_tokens
        return self


@dataclass
class LLMResult:
    """Single-turn generation result. Used by pipeline + eval (no tools)."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    provider: str = "anthropic"
    model: str = ""
    reasoning: str | None = None  # populated by reasoning models (DeepSeek R1 / V4-pro)

    def cost_usd(self) -> float:
        from agentic_rag.llm.pricing import compute_cost

        return compute_cost(
            self.provider,
            self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
        )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class AgentMessage:
    """Generic message in the agent loop. Each provider serializes its own way."""

    role: Literal["user", "assistant", "tool"]
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    reasoning: str | None = None  # DeepSeek reasoning models require echoing this back


@dataclass
class ToolDef:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class CompletionTurn:
    """Provider response for one chat call."""

    text: str | None
    tool_calls: list[ToolCall]
    stop_reason: str  # "end_turn" | "tool_use" | "max_tokens" | "other"
    usage: TokenUsage
    model: str
    reasoning: str | None = None  # chain-of-thought from reasoning models


class Provider(ABC):
    """Implemented per backend."""

    name: str

    @abstractmethod
    def chat(
        self,
        system: str,
        messages: list[AgentMessage],
        tools: list[ToolDef] | None,
        max_tokens: int,
        model: str | None = None,
    ) -> CompletionTurn:
        """Run one chat turn. Returns a unified CompletionTurn."""
