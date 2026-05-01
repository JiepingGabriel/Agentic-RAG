from __future__ import annotations

from typing import Any

from anthropic import Anthropic

from agentic_rag.llm.base import (
    AgentMessage,
    CompletionTurn,
    Provider,
    ToolCall,
    ToolDef,
    TokenUsage,
)


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, api_key: str, default_model: str):
        self._client = Anthropic(api_key=api_key)
        self._default_model = default_model

    def chat(
        self,
        system: str,
        messages: list[AgentMessage],
        tools: list[ToolDef] | None,
        max_tokens: int,
        model: str | None = None,
    ) -> CompletionTurn:
        native_messages = self._serialize_messages(messages)
        native_tools = self._serialize_tools(tools) if tools else None

        kwargs: dict[str, Any] = {
            "model": model or self._default_model,
            "max_tokens": max_tokens,
            "system": [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": native_messages,
        }
        if native_tools is not None:
            kwargs["tools"] = native_tools

        resp = self._client.messages.create(**kwargs)

        # Parse content blocks
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=block.input or {})
                )

        usage = resp.usage
        token_usage = TokenUsage(
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        )

        stop_map = {
            "end_turn": "end_turn",
            "tool_use": "tool_use",
            "max_tokens": "max_tokens",
        }
        stop_reason = stop_map.get(resp.stop_reason or "", "other")

        return CompletionTurn(
            text="".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=token_usage,
            model=resp.model,
        )

    # --- serialization helpers ---

    @staticmethod
    def _serialize_tools(tools: list[ToolDef]) -> list[dict]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]

    @staticmethod
    def _serialize_messages(messages: list[AgentMessage]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m.role == "user":
                # Plain user text
                out.append({"role": "user", "content": m.text or ""})
            elif m.role == "assistant":
                # Mix of text + tool_use blocks
                blocks: list[dict] = []
                if m.text:
                    blocks.append({"type": "text", "text": m.text})
                for tc in m.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                out.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                # Anthropic packs all tool results into one user message
                blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": tr.content,
                        **({"is_error": True} if tr.is_error else {}),
                    }
                    for tr in m.tool_results
                ]
                out.append({"role": "user", "content": blocks})
        return out
