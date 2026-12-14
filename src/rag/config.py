from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")

    dense_model: str = "intfloat/e5-small-v2"
    dense_max_seq_len: int = 256
    dense_batch_size: int = 32

    qdrant_url: str | None = None
    collection: str = "fiqa"

    top_k: int = 100
    rrf_k: int = 60


settings = Settings()
