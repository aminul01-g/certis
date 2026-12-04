"""Runtime configuration.

All knobs come from environment variables (prefix ``CERTIS_``) or ``.env``.
Nothing in the codebase hard-codes a path or a model name.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CERTIS_",
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- paths -------------------------------------------------------------
    data_dir: Path = REPO_ROOT / "data"
    artifacts_dir: Path = REPO_ROOT / "artifacts"
    results_dir: Path = REPO_ROOT / "results"

    # --- dataset -----------------------------------------------------------
    squad_train_url: str = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"
    squad_dev_url: str = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
    # Questions drawn from the SQuAD v2 development set.  They are split into
    # three disjoint pools: fit (confidence model), calib (threshold), test.
    n_dev_questions: int = 2400
    fit_fraction: float = 0.25
    calib_fraction: float = 0.375
    split_seed: int = 20260214

    # --- retrieval ---------------------------------------------------------
    bm25_top_k: int = 20
    dense_top_k: int = 20
    fused_top_k: int = 3
    rrf_k: int = 60
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- reader ------------------------------------------------------------
    reader_model: str = "deepset/roberta-base-squad2"
    reader_batch_size: int = 16
    max_seq_length: int = 384
    max_answer_length: int = 30

    # --- risk control ------------------------------------------------------
    alpha_grid: tuple[float, ...] = (0.05, 0.10, 0.20, 0.25, 0.30)
    default_alpha: float = 0.30
    delta: float = 0.10
    # A 40-point quantile grid is a deliberate choice: every extra candidate
    # threshold is another hypothesis, and Bonferroni pays for it in coverage.
    lambda_grid_size: int = 20
    n_bootstrap: int = 2000
    n_guarantee_repeats: int = 40
    correct_f1_threshold: float = 0.5

    # --- service -----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000
    warmup: bool = True
    rate_limit_per_minute: int = 60
    cache_size: int = 1024
    max_question_chars: int = 500

    # --- observability -----------------------------------------------------
    log_level: str = "INFO"
    json_logs: bool = True

    # --- derived paths -----------------------------------------------------
    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_dir(self) -> Path:
        return self.artifacts_dir / "index"

    @property
    def reader_predictions_path(self) -> Path:
        return self.artifacts_dir / "reader_predictions.jsonl"

    @property
    def risk_curve_path(self) -> Path:
        return self.artifacts_dir / "risk_curve.json"

    def ensure_dirs(self) -> None:
        for d in (
            self.data_dir,
            self.raw_data_dir,
            self.artifacts_dir,
            self.index_dir,
            self.results_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
