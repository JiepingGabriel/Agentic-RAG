# ADR-0003 — LLM provider abstraction

**Status:** Accepted
**Date:** 2026-05-01
**Supersedes part of:** ADR-0001 (the line that said we'd be tightly coupled to Anthropic)

## Context

ADR-0001 chose Anthropic as the LLM provider, accepting that switching providers would be costly. After running M1–M3, the cost of that coupling became visible:

- Iteration cost: every dev run hit Anthropic prices, which discouraged frequent ablation runs.
- Demo flexibility: for portfolio scenarios we want to be able to demo on a cheaper provider (DeepSeek) and switch back to Claude for the headline numbers.
- Recruiter signal: a clean provider abstraction is itself an engineering signal — interviewers ask "would this code survive a provider swap" and we should be able to answer "here, this env var."

The cost of doing this *now* is much lower than later: the agent loop is short, only one place reads the SDK directly, and we can do it without breaking the existing CLI surface.

## Decision

Replace the single `llm.py` module with an `llm/` package containing:

- `base.py` — `Provider` ABC, `AgentMessage`, `ToolDef`, `ToolCall`, `ToolResult`, `CompletionTurn`, `TokenUsage`, `LLMResult`. These are the shapes the rest of the codebase talks to.
- `pricing.py` — `(provider, model) → (in, out, cache_read, cache_creation)` rate table; `compute_cost(...)` returns USD.
- `anthropic_provider.py` — wraps the Anthropic SDK, handles `cache_control` for prompt caching.
- `openai_provider.py` — wraps the OpenAI SDK against any OpenAI-compatible base URL (DeepSeek, OpenAI, Together, Fireworks, …).
- `__init__.py` — facade exposing `generate()`, `chat_with_tools()`, `resolve_provider()`. Provider chosen at runtime from `AGENTIC_RAG_LLM_PROVIDER`.

The agent loop in `agent.py` is rewritten against this abstraction — it no longer references the Anthropic SDK directly.

## Why this shape

- **A `CompletionTurn` data class, not a streaming generator.** Simpler agent loop semantics. Streaming is an explicit feature flag for later.
- **A generic `AgentMessage`, not provider-native dicts.** Keeps the agent loop readable; each provider serializes internally. The price is two dozen lines of serialization code per provider — well worth it.
- **Cost computation lives in `pricing.py`, not in the provider.** Makes the rate table one place to update when providers change pricing.
- **Cache reporting normalized to a unified `TokenUsage`.** Anthropic reports `cache_creation_input_tokens` + `cache_read_input_tokens`; DeepSeek reports `prompt_cache_hit_tokens`; OpenAI reports `prompt_tokens_details.cached_tokens`. The provider implementations map all three into the same `TokenUsage` fields so eval/cost code stays uniform.

## Tradeoffs

| Pro | Con |
|---|---|
| `LLM_PROVIDER=deepseek` swap, no other code changes for users of `pipeline.py` / `eval.py` | Two dozen extra lines of serialization per provider |
| Pricing in one place — easy to keep current | Pricing rates can drift; update on provider price changes |
| Agent loop is provider-agnostic — better positioning for AI Engineer interview narrative | Anthropic-specific features (e.g. extended thinking, structured output beta) bypass the abstraction |
| Explicit cache reporting per provider, normalized | DeepSeek's cache is automatic — we can't request caching, only observe it |

## Provider-specific caveats

- **DeepSeek tool use**: stable in the V3 line on `deepseek-chat`. `deepseek-reasoner` (R1) does *not* support tool use — agent loop will fail if pointed at it. Use chat models for the agent.
- **Anthropic prompt caching**: explicit (`cache_control: ephemeral` on the system block). For DeepSeek/OpenAI, caching is automatic on prefix repetition; we measure but don't request it.
- **Stop reason mapping**: Anthropic returns `tool_use`; OpenAI returns `tool_calls`; we normalize both to `"tool_use"`.

## Consequences

- Agent loop and eval code work across providers via env var swap.
- The Streamlit trace viewer and CLI need no changes — they consume `AgentTrace` / `RAGTrace`, not the SDK.
- Future providers (Together, Groq, Fireworks, local llama via Ollama with OpenAI-compat shim) drop in by setting `AGENTIC_RAG_LLM_PROVIDER=openai` with a custom `AGENTIC_RAG_OPENAI_BASE_URL`.
