from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from agentic_rag.config import settings
from agentic_rag.logging import get_logger

log = get_logger(__name__)


def _pick_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@lru_cache(maxsize=2)
def get_model(name: str | None = None) -> SentenceTransformer:
    name = name or settings.embedding_model
    device = _pick_device()
    log.info(f"Loading embedding model {name} on {device}")
    return SentenceTransformer(name, device=device)


def embed(texts: list[str], batch_size: int = 32) -> np.ndarray:
    model = get_model()
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 64,
        convert_to_numpy=True,
    )
