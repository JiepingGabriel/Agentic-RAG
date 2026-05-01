"""LLM facade. Selects a provider based on config and exposes:

  - generate(question, contexts) → LLMResult     # one-shot, no tools
  - chat_with_tools(system, messages, tools)     # agent loop turn
  - resolve_provider() → Provider instance       # advanced

Provider is selected by AGENTIC_RAG_LLM_PROVIDER (or LLM_PROVIDER) env var.
Supported values: anthropic, deepseek, openai.
"""

from __future__ import annotations

from functools import lru_cache

from agentic_rag.config import settings
from agentic_rag.llm.base import (
    AgentMessage,
    CompletionTurn,
    LLMResult,
    Provider,
    ToolCall,
    ToolDef,
    ToolResult,
    TokenUsage,
)
from agentic_rag.prompts import SYSTEM_PROMPT, build_user_message

__all__ = [
    "AgentMessage",
    "CompletionTurn",
    "LLMResult",
    "Provider",
    "ToolCall",
    "ToolDef",
    "ToolResult",
    "TokenUsage",
    "generate",
    "chat_with_tools",
    "resolve_provider",
]


@lru_cache(maxsize=1)
def resolve_provider() -> Provider:
    name = settings.llm_provider.lower()

    if name == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        from agentic_rag.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            default_model=settings.generator_model,
        )

    if name == "deepseek":
        if not settings.deepseek_api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set.")
        from agentic_rag.llm.openai_provider import OpenAICompatProvider

        return OpenAICompatProvider(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            default_model=settings.deepseek_model,
            provider_name="deepseek",
        )

    if name == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        from agentic_rag.llm.openai_provider import OpenAICompatProvider

        return OpenAICompatProvider(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            default_model=settings.openai_model,
            provider_name="openai",
        )

    raise ValueError(
        f"Unknown LLM_PROVIDER: {name}. Use anthropic | deepseek | openai."
    )


def reset_provider_cache() -> None:
    resolve_provider.cache_clear()


def generate(
    question: str,
    contexts: list[dict],
    max_tokens: int = 4096,  # higher default to accommodate reasoning models
    model: str | None = None,
) -> LLMResult:
    """One-shot generation: SYSTEM_PROMPT + user message with retrieved context."""
    provider = resolve_provider()
    user_text = build_user_message(question, contexts)

    turn = provider.chat(
        system=SYSTEM_PROMPT,
        messages=[AgentMessage(role="user", text=user_text)],
        tools=None,
        max_tokens=max_tokens,
        model=model,
    )

    return LLMResult(
        text=turn.text or "",
        input_tokens=turn.usage.input_tokens,
        output_tokens=turn.usage.output_tokens,
        cache_read_tokens=turn.usage.cache_read_tokens,
        cache_creation_tokens=turn.usage.cache_creation_tokens,
        provider=provider.name,
        model=turn.model,
        reasoning=turn.reasoning,
    )


def chat_with_tools(
    system: str,
    messages: list[AgentMessage],
    tools: list[ToolDef],
    max_tokens: int = 4096,
    model: str | None = None,
) -> CompletionTurn:
    """Used by the agent loop. Returns a generic CompletionTurn."""
    provider = resolve_provider()
    return provider.chat(
        system=system,
        messages=messages,
        tools=tools,
        max_tokens=max_tokens,
        model=model,
    )
