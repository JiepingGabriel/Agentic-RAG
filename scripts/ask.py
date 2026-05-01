"""Convenience entrypoint: python scripts/ask.py 'your question'"""

import sys

from agentic_rag.pipeline import answer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python scripts/ask.py '<question>'", file=sys.stderr)
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    result = answer(question)
    console.print(Panel(Markdown(result.answer), title="Answer"))
    console.print(
        f"[dim]latency={result.latency_s:.2f}s  "
        f"tokens in={result.llm.input_tokens} out={result.llm.output_tokens}  "
        f"cost=${result.llm.cost_usd():.4f}[/dim]"
    )


if __name__ == "__main__":
    main()
