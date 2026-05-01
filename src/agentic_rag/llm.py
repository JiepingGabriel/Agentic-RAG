from __future__ import annotations

from dataclasses import dataclass

from anthropic import Anthropic

from agentic_rag.config import settings
from agentic_rag.logging import get_logger
from agentic_rag.prompts import SYSTEM_PROMPT, build_user_message

log = get_logger(__name__)


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def cost_usd(self) -> float:
        # Sonnet 4.6 pricing approximation. Update if pricing changes.
        # Cache read is ~10% of input, cache write is ~125% of input.
        in_per_mtok = 3.0
        out_per_mtok = 15.0
        cache_read_per_mtok = 0.30
        cache_write_per_mtok = 3.75
        return (
            self.input_tokens / 1_000_000 * in_per_mtok
            + self.output_tokens / 1_000_000 * out_per_mtok
            + self.cache_read_tokens / 1_000_000 * cache_read_per_mtok
            + self.cache_creation_tokens / 1_000_000 * cache_write_per_mtok
        )


def _client() -> Anthropic:
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return Anthropic(api_key=settings.anthropic_api_key)


def generate(
    question: str,
    contexts: list[dict],
    model: str | None = None,
    max_tokens: int = 1024,
) -> LLMResult:
    """Cacheable system prompt + dynamic user message containing retrieved context."""
    client = _client()
    response = client.messages.create(
        model=model or settings.generator_model,
        max_tokens=max_tokens,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[
            {"role": "user", "content": build_user_message(question, contexts)},
        ],
    )

    text_parts = [b.text for b in response.content if b.type == "text"]
    usage = response.usage
    return LLMResult(
        text="".join(text_parts),
        input_tokens=getattr(usage, "input_tokens", 0),
        output_tokens=getattr(usage, "output_tokens", 0),
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
    )
