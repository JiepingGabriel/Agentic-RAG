from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from agentic_rag.chunker import Chunk
from agentic_rag.config import settings
from agentic_rag.embedder import embed
from agentic_rag.logging import get_logger

log = get_logger(__name__)
COLLECTION = "corpus"


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    metadata: dict
    score: float


def _client(index_dir: Path | None = None) -> chromadb.PersistentClient:
    target = index_dir or settings.index_dir
    target.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(target),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def reset_collection() -> None:
    client = _client()
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass


def upsert(chunks: list[Chunk]) -> None:
    if not chunks:
        return
    client = _client()
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    embeddings = embed([c.text for c in chunks])
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c.text for c in chunks],
        metadatas=[
            {"doc_id": c.doc_id, "source": c.source, **c.metadata}
            for c in chunks
        ],
    )
    log.info(f"Upserted {len(chunks)} chunks into '{COLLECTION}'")


def query(text: str, top_k: int) -> list[RetrievedChunk]:
    client = _client()
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    q_emb = embed([text])
    res = collection.query(query_embeddings=q_emb.tolist(), n_results=top_k)
    out: list[RetrievedChunk] = []
    if not res["ids"] or not res["ids"][0]:
        return out
    for i, cid in enumerate(res["ids"][0]):
        meta = res["metadatas"][0][i] or {}
        out.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=meta.get("doc_id", ""),
                text=res["documents"][0][i],
                source=meta.get("source", ""),
                metadata={k: v for k, v in meta.items() if k not in {"doc_id", "source"}},
                score=1.0 - float(res["distances"][0][i]),  # cosine distance -> similarity
            )
        )
    return out


def all_chunks() -> list[RetrievedChunk]:
    """Return everything in the collection (used to seed BM25)."""
    client = _client()
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    res = collection.get()
    out: list[RetrievedChunk] = []
    for i, cid in enumerate(res["ids"]):
        meta = res["metadatas"][i] or {}
        out.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=meta.get("doc_id", ""),
                text=res["documents"][i],
                source=meta.get("source", ""),
                metadata={k: v for k, v in meta.items() if k not in {"doc_id", "source"}},
                score=0.0,
            )
        )
    return out
