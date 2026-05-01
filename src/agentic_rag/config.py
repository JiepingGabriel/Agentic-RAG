from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_prefix="AGENTIC_RAG_",
        extra="ignore",
    )

    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    generator_model: str = "claude-sonnet-4-6"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    index_dir: Path = ROOT / "data" / "index"
    corpus_dir: Path = ROOT / "data" / "corpus"

    top_k: int = 8
    rerank_top_k: int = 4
    rrf_k: int = 60

    chunk_size_tokens: int = 350
    chunk_overlap_tokens: int = 60

    log_level: str = "INFO"


settings = Settings()
