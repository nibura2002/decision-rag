"""Runtime settings, read from the environment or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    typesafe_api_key: str | None = None
    # Pin a versioned model: thresholds in questions.py were chosen against it, and an alias
    # such as `jev-latest` can move under you. Switch deliberately and re-run `eval`.
    typesafe_model: str = "jev-1.14.0"
    # live: call the API (answers are cached on disk). replay: cache only, a miss is an error.
    jev_mode: Literal["live", "replay"] = "live"
    jev_timeout_s: float = 60.0
    jev_max_concurrency: int = 4

    # Answer generation (DecisionRAG's generator stage). Without a key, `ask` returns the
    # navigated passages only.
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"

    # Vector / hybrid search baselines (evaluation only).
    openai_api_key: str | None = None
    embedding_model: str = "text-embedding-3-large"

    data_dir: Path = Path("data")
    retrieval_top_k: int = 8

    @property
    def embeddings_dir(self) -> Path:
        return self.data_dir / "embeddings" / self.embedding_model

    @property
    def tree_path(self) -> Path:
        return self.data_dir / "tree.json"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus.jsonl"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "jev_cache"


@lru_cache
def get_settings() -> Settings:
    return Settings()
