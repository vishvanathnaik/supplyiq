"""Engine / session management and bulk I/O helpers.

PostgreSQL is used when ``DATABASE_URL`` points to it; otherwise a local SQLite
file is used so the project runs with zero infrastructure.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from typing import Iterator

import pandas as pd
from sqlalchemy import create_engine, delete, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from supplyiq.config import get_settings
from supplyiq.db.models import SCHEMA_VERSION, Base, SchemaVersion
from supplyiq.logging_config import get_logger

log = get_logger("db")


@lru_cache(maxsize=8)
def get_engine(url: str | None = None) -> Engine:
    url = url or get_settings().database_url
    if url.startswith("sqlite"):
        from pathlib import Path

        db_path = url.replace("sqlite:///", "")
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False})
    else:
        engine = create_engine(url, pool_pre_ping=True)
    return engine


def backend_name(engine: Engine | None = None) -> str:
    engine = engine or get_engine()
    return engine.dialect.name


def init_db(engine: Engine | None = None, drop: bool = False) -> None:
    """Create all tables (idempotent) and record the schema version."""
    engine = engine or get_engine()
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        if s.get(SchemaVersion, SCHEMA_VERSION) is None:
            s.add(SchemaVersion(version=SCHEMA_VERSION, applied_at=datetime.now()))
            s.commit()
    log.info("Database initialised (%s, schema v%s)", engine.dialect.name, SCHEMA_VERSION)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    factory = sessionmaker(bind=engine or get_engine(), expire_on_commit=False)
    s = factory()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def table_exists(name: str, engine: Engine | None = None) -> bool:
    return inspect(engine or get_engine()).has_table(name)


def replace_table_rows(df: pd.DataFrame, table: str, engine: Engine | None = None, chunksize: int = 20_000) -> int:
    """Delete all rows of ``table`` and bulk-insert ``df`` (schema is preserved)."""
    engine = engine or get_engine()
    tbl = Base.metadata.tables[table]
    cols = [c.name for c in tbl.columns if c.name in df.columns]
    with engine.begin() as conn:
        conn.execute(delete(tbl))
        if len(df):
            _insert(conn, df[cols], table, chunksize)
    return len(df)


def append_rows(df: pd.DataFrame, table: str, engine: Engine | None = None, chunksize: int = 20_000) -> int:
    engine = engine or get_engine()
    tbl = Base.metadata.tables[table]
    cols = [c.name for c in tbl.columns if c.name in df.columns]
    if len(df):
        with engine.begin() as conn:
            _insert(conn, df[cols], table, chunksize)
    return len(df)


def _insert(conn, df: pd.DataFrame, table: str, chunksize: int) -> None:
    tbl = Base.metadata.tables[table]
    clean = df.astype(object).where(pd.notna(df), None)
    records = clean.to_dict("records")
    for i in range(0, len(records), chunksize):
        conn.execute(tbl.insert(), records[i : i + chunksize])


def read_sql(query: str, params: dict | None = None, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def read_table(table: str, engine: Engine | None = None) -> pd.DataFrame:
    engine = engine or get_engine()
    tbl = Base.metadata.tables[table]
    with engine.connect() as conn:
        df = pd.read_sql(select(tbl), conn)
    for col in tbl.columns:
        if col.type.python_type.__name__ == "date" and col.name in df.columns:
            df[col.name] = pd.to_datetime(df[col.name])
    return df


def delete_where(table: str, column: str, value, engine: Engine | None = None) -> None:
    engine = engine or get_engine()
    tbl = Base.metadata.tables[table]
    with engine.begin() as conn:
        conn.execute(delete(tbl).where(tbl.c[column] == value))
