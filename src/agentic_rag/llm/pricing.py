"""Cost computation per provider/model.

Numbers are rough public list prices in USD per million tokens (USD/Mtok).
Update when providers change pricing. Override per-model via env if needed.
"""

from __future__ import annotations

# (input, output, cache_read, cache_creation)  in USD per million tokens
# cache_read = price for tokens served from cache (cheaper)
# cache_creation = price for writing to cache (Anthropic only; OpenAI/DeepSeek auto)
PRICING: dict[tuple[str, str], tuple[float, float, float, float]] = {
    # Anthropic
    ("anthropic", "claude-sonnet-4-6"):  (3.00, 15.00, 0.30, 3.75),
    ("anthropic", "claude-opus-4-7"):    (15.00, 75.00, 1.50, 18.75),
    ("anthropic", "claude-haiku-4-5"):   (1.00, 5.00, 0.10, 1.25),

    # DeepSeek (V3 era; V4 numbers may differ — adjust when public pricing lands)
    ("deepseek", "deepseek-chat"):       (0.27, 1.10, 0.07, 0.0),
    ("deepseek", "deepseek-reasoner"):   (0.55, 2.19, 0.14, 0.0),
    # V4-pro is a reasoning model — using reasoner-tier rates as a placeholder.
    # Update when DeepSeek publishes V4 pricing.
    ("deepseek", "deepseek-v4-pro"):     (0.55, 2.19, 0.14, 0.0),
    ("deepseek", "deepseek-v4"):         (0.27, 1.10, 0.07, 0.0),

    # OpenAI (placeholder — kept so the abstraction handles plain OpenAI too)
    ("openai", "gpt-4o"):                (2.50, 10.00, 1.25, 0.0),
    ("openai", "gpt-4o-mini"):           (0.15, 0.60, 0.075, 0.0),
}

DEFAULT_PRICE = (0.0, 0.0, 0.0, 0.0)


def compute_cost(
    provider: str,
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
) -> float:
    rates = PRICING.get((provider, model), DEFAULT_PRICE)
    p_in, p_out, p_cr, p_cc = rates
    return (
        input_tokens / 1_000_000 * p_in
        + output_tokens / 1_000_000 * p_out
        + cache_read_tokens / 1_000_000 * p_cr
        + cache_creation_tokens / 1_000_000 * p_cc
    )
