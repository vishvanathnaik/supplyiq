"""Shared fixtures.

Unit tests use small hand-made inputs. Integration tests share ONE small pipeline run (40 SKUs, fast mode) written
to a temporary SQLite database, so the real ``data/supplyiq.db`` is never touched.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="supplyiq_test_"))
# Must be set before any supplyiq module reads settings.
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["RAW_DATA_DIR"] = str(_TMP / "raw")
os.environ["SUPPLYIQ_DISABLE_LLM"] = "1"
os.environ["SUPPLYIQ_N_JOBS"] = "2"
os.environ["LOG_LEVEL"] = "WARNING"
for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"):
    os.environ.pop(k, None)

TEST_SKUS = 40


@pytest.fixture(scope="session")
def pipeline_run():
    from supplyiq.services.pipeline import run_full_pipeline

    return run_full_pipeline(regenerate=True, fast=True, n_skus=TEST_SKUS)


@pytest.fixture(scope="session")
def ctx(pipeline_run):
    from supplyiq.services.analytics import get_context

    c = get_context(force_reload=True)
    assert c.run_id == pipeline_run
    return c


@pytest.fixture
def daily_index():
    return pd.date_range("2024-01-01", periods=730, freq="D")


@pytest.fixture
def smooth_series(daily_index):
    rng = np.random.default_rng(1)
    dow = np.array([1.2, 1.1, 1.0, 1.0, 1.1, 0.8, 0.6])[daily_index.dayofweek]
    return pd.Series(rng.poisson(50 * dow), index=daily_index, dtype=float)


@pytest.fixture
def intermittent_series(daily_index):
    rng = np.random.default_rng(2)
    occur = rng.random(len(daily_index)) < 0.12
    return pd.Series(np.where(occur, rng.integers(1, 4, len(daily_index)), 0), index=daily_index, dtype=float)
