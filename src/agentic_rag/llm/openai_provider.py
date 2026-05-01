"""OpenAI-compatible provider.

Works with anything that speaks the OpenAI Chat Completions API:
  - DeepSeek (https://api.deepseek.com)
  - OpenAI itself
  - Together, Fireworks, Groq, etc.

Tool use shape differs from Anthropic:
  - tools: [{"type": "function", "function": {"name", "description", "parameters"}}]
  - assistant tool calls are in `choices[0].message.tool_calls` with
    `function.arguments` as a JSON string
  - tool results are sent back as separate messages with role="tool"
"""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from agentic_rag.llm.base import (
    AgentMessage,
    CompletionTurn,
    Provider,
    ToolCall,
    ToolDef,
    TokenUsage,
)


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        api_key: str,
        base_url: str | None,
        default_model: str,
        provider_name: str = "openai",
    ):
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self._default_model = default_model
        self.name = provider_name

    def chat(
        self,
        system: str,
        messages: list[AgentMessage],
        tools: list[ToolDef] | None,
        max_tokens: int,
        model: str | None = None,
    ) -> CompletionTurn:
        native_messages = [{"role": "system", "content": system}]
        native_messages.extend(self._serialize_messages(messages))
        native_tools = self._serialize_tools(tools) if tools else None

        kwargs: dict[str, Any] = {
            "model": model or self._default_model,
            "max_tokens": max_tokens,
            "messages": native_messages,
        }
        if native_tools is not None:
            kwargs["tools"] = native_tools

        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message

        text = msg.content or None
        reasoning = getattr(msg, "reasoning_content", None)
        tool_calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            tool_calls.append(
                ToolCall(id=tc.id, name=tc.function.name, arguments=args)
            )

        usage = resp.usage
        # Different OpenAI-compat backends report cache differently. DeepSeek
        # exposes prompt_cache_hit_tokens; vanilla OpenAI uses
        # prompt_tokens_details.cached_tokens. Try both.
        cache_read = 0
        if usage is not None:
            cache_read = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None and not cache_read:
                cache_read = getattr(details, "cached_tokens", 0) or 0

        token_usage = TokenUsage(
            input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            cache_read_tokens=cache_read,
            cache_creation_tokens=0,
        )

        stop_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }
        stop_reason = stop_map.get(choice.finish_reason or "", "other")

        return CompletionTurn(
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=token_usage,
            model=resp.model,
            reasoning=reasoning,
        )

    # --- serialization helpers ---

    @staticmethod
    def _serialize_tools(tools: list[ToolDef]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]

    @staticmethod
    def _serialize_messages(messages: list[AgentMessage]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m.role == "user":
                out.append({"role": "user", "content": m.text or ""})
            elif m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant"}
                if m.text:
                    msg["content"] = m.text
                # DeepSeek thinking-mode requires reasoning_content to be echoed
                # back when continuing the conversation. Vanilla OpenAI ignores
                # this field, so it's safe to include unconditionally.
                if m.reasoning:
                    msg["reasoning_content"] = m.reasoning
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in m.tool_calls
                    ]
                else:
                    # OpenAI requires content if there are no tool_calls
                    msg.setdefault("content", "")
                out.append(msg)
            elif m.role == "tool":
                # OpenAI: one message per tool result
                for tr in m.tool_results:
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.tool_call_id,
                            "content": tr.content,
                        }
                    )
        return out
