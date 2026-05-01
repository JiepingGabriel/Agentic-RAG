"""Typer CLI: agentic-rag ingest | ask | agent | eval."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agentic_rag.config import settings

app = typer.Typer(add_completion=False, help="Agentic RAG for job hunting")
console = Console()


@app.command()
def ingest(
    corpus_dir: Path = typer.Option(
        None, help="Directory of .md/.txt files to ingest. Defaults to data/corpus."
    ),
    reset: bool = typer.Option(True, help="Drop existing collection before ingesting."),
) -> None:
    """Chunk + embed + store the corpus."""
    from agentic_rag.chunker import chunk_file
    from agentic_rag.retriever import reset_caches
    from agentic_rag.vector_store import reset_collection, upsert

    corpus = corpus_dir or settings.corpus_dir
    files = [p for p in corpus.rglob("*") if p.suffix.lower() in {".md", ".txt"}]
    if not files:
        console.print(f"[red]No .md/.txt files in {corpus}[/red]")
        raise typer.Exit(code=1)

    if reset:
        reset_collection()
        reset_caches()

    all_chunks = []
    for f in files:
        chunks = chunk_file(f, metadata={"filename": f.name})
        all_chunks.extend(chunks)
        console.print(f"  {f.name}: {len(chunks)} chunks")

    upsert(all_chunks)
    reset_caches()
    console.print(f"[green]Ingested {len(all_chunks)} chunks from {len(files)} files[/green]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to answer."),
    show_trace: bool = typer.Option(False, "--trace", help="Print retrieval trace."),
) -> None:
    """One-shot baseline RAG."""
    from agentic_rag.pipeline import answer

    result = answer(question)
    console.print(Panel(Markdown(result.answer), title="Answer"))
    console.print(
        f"[dim]latency={result.latency_s:.2f}s  "
        f"in={result.llm.input_tokens}  out={result.llm.output_tokens}  "
        f"cost=${result.llm.cost_usd():.4f}[/dim]"
    )
    if show_trace:
        console.print_json(json.dumps(result.to_dict()))


@app.command()
def agent(
    question: str = typer.Argument(..., help="Question for the agent."),
    show_trace: bool = typer.Option(False, "--trace"),
) -> None:
    """Agent loop with retrieve → reflect → answer."""
    from agentic_rag.agent import run

    trace = run(question)
    console.print(Panel(Markdown(trace.answer), title="Agent answer"))
    console.print(
        f"[dim]latency={trace.latency_s:.2f}s  "
        f"in={trace.input_tokens}  out={trace.output_tokens}  "
        f"steps={len(trace.steps)}  "
        f"cost=${trace.as_llm_result().cost_usd():.4f}[/dim]"
    )
    if show_trace:
        console.print_json(json.dumps(trace.to_dict()))


@app.command("eval")
def eval_cmd(
    eval_set: Path = typer.Option(Path("data/eval/eval_set.jsonl")),
    out: Path = typer.Option(Path("eval_results/latest.json")),
    no_judge: bool = typer.Option(False, "--no-judge"),
) -> None:
    """Run evaluation harness."""
    import sys

    from agentic_rag import eval as eval_mod

    sys.argv = [
        "eval",
        "--eval-set",
        str(eval_set),
        "--out",
        str(out),
    ]
    if no_judge:
        sys.argv.append("--no-judge")
    eval_mod.main()


if __name__ == "__main__":
    app()
