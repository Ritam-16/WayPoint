"""Application configuration via pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WAYPOINT_",
        env_file=".env",
        extra="ignore",
    )

    env: str = "dev"
    log_level: str = "INFO"

    corpus_path: Path = Path("data/corpus/tools_v1.jsonl")
    queries_path: Path = Path("data/queries/queries_v1.jsonl")
    splits_path: Path = Path("data/queries/splits.json")
    backends_path: Path = Path("config/backends.json")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    retrieval_top_k: int = 50
    rerank_top_k: int = 5
    no_match_threshold: float = 0.3


settings = Settings()