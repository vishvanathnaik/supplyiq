"""Central configuration.

All settings are read from environment variables (optionally loaded from a
local ``.env`` file). Nothing secret is ever hard-coded: the Anthropic and
OpenAI keys are only read from the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional at runtime
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:  # fail loudly on misconfiguration
        raise ValueError(f"Environment variable {name} must be numeric, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


@dataclass(frozen=True)
class Settings:
    # --- storage -----------------------------------------------------------
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'data' / 'supplyiq.db'}"
        )
    )
    raw_data_dir: Path = field(default_factory=lambda: Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw")))

    # --- synthetic data ----------------------------------------------------
    random_seed: int = field(default_factory=lambda: _env_int("SUPPLYIQ_SEED", 42))
    n_skus: int = field(default_factory=lambda: _env_int("SUPPLYIQ_N_SKUS", 500))
    history_start: str = field(default_factory=lambda: os.getenv("SUPPLYIQ_HISTORY_START", "2024-06-01"))
    history_end: str = field(default_factory=lambda: os.getenv("SUPPLYIQ_HISTORY_END", "2026-11-30"))

    # --- planning parameters (defaults; users can override in the UI) -------
    default_service_level: float = field(default_factory=lambda: _env_float("SUPPLYIQ_SERVICE_LEVEL", 0.95))
    holding_cost_rate: float = field(default_factory=lambda: _env_float("SUPPLYIQ_HOLDING_RATE", 0.22))
    ordering_cost: float = field(default_factory=lambda: _env_float("SUPPLYIQ_ORDERING_COST", 85.0))
    planning_horizon_days: int = 90

    # --- forecasting ------------------------------------------------------
    backtest_folds: int = field(default_factory=lambda: _env_int("SUPPLYIQ_BACKTEST_FOLDS", 3))
    backtest_horizon: int = field(default_factory=lambda: _env_int("SUPPLYIQ_BACKTEST_HORIZON", 28))
    n_jobs: int = field(default_factory=lambda: _env_int("SUPPLYIQ_N_JOBS", max(1, (os.cpu_count() or 2) - 0)))

    # --- AI ---------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic").lower())
    anthropic_model: str = field(default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    llm_timeout_seconds: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_SECONDS", 45.0))
    llm_disabled: bool = field(default_factory=lambda: os.getenv("SUPPLYIQ_DISABLE_LLM", "0") == "1")

    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    @property
    def anthropic_key_present(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))

    @property
    def openai_key_present(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))


def get_settings() -> Settings:
    """Return a fresh Settings object (cheap; reads env each call so tests can patch env)."""
    return Settings()
