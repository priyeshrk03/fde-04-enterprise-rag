"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path
    api_keys_file: Path
    trace_db: str
    llm_provider: str
    top_k: int
    min_similarity: float
    max_chunk_chars: int
    min_coverage: float = 0.5

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            corpus_dir=Path(os.getenv("CORPUS_DIR", str(ROOT / "corpus"))),
            api_keys_file=Path(os.getenv("API_KEYS_FILE", str(ROOT / "config" / "api_keys.json"))),
            trace_db=os.getenv("TRACE_DB", str(ROOT / "data" / "traces.db")),
            llm_provider=os.getenv("LLM_PROVIDER", "local").strip().lower(),
            top_k=int(os.getenv("TOP_K", "4")),
            min_similarity=float(os.getenv("MIN_SIMILARITY", "0.12")),
            max_chunk_chars=int(os.getenv("MAX_CHUNK_CHARS", "700")),
            min_coverage=float(os.getenv("MIN_TERM_COVERAGE", "0.5")),
        )
