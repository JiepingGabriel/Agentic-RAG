"""Convenience entrypoint: python scripts/ingest.py [path]"""

import sys
from pathlib import Path

from rich.console import Console

from agentic_rag.chunker import chunk_file
from agentic_rag.config import settings
from agentic_rag.retriever import reset_caches
from agentic_rag.vector_store import reset_collection, upsert

console = Console()


def main() -> None:
    corpus = Path(sys.argv[1]) if len(sys.argv) > 1 else settings.corpus_dir
    files = [p for p in corpus.rglob("*") if p.suffix.lower() in {".md", ".txt"}]
    if not files:
        console.print(f"[red]No .md/.txt files in {corpus}[/red]")
        sys.exit(1)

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


if __name__ == "__main__":
    main()
