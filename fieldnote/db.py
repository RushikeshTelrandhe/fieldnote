"""Postgres + pgvector: the single source of truth for documents, chunks, vectors,
ingest jobs and the asset registry.

DATABASE_URL set   -> use that server (must have the `vector` extension available)
DATABASE_URL unset -> start an embedded Postgres 16 + pgvector (pip `pgserver`) with
                      its data directory at data/pg. Several processes can share it.

Vector search is exact (no ANN index): at the brief's full scale (~20k chunks) an
exact cosine scan is tens of ms, recall is perfect, and pre-filters (modality,
model, unit) can never starve the result set the way filtered HNSW can.
"""
from __future__ import annotations

import functools
import os
import threading

from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from . import config

TEXT_DIM, IMAGE_DIM = 384, 768

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS meta (key text PRIMARY KEY, value bigint NOT NULL);
INSERT INTO meta VALUES ('index_version', 0) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS assets (
    unit_no       int PRIMARY KEY,
    site          text NOT NULL DEFAULT '',
    model_id      text NOT NULL,
    roof_location text NOT NULL DEFAULT '',
    updated_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS documents (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL CHECK (kind IN ('manual', 'photo', 'call')),
    filename    text NOT NULL,
    path        text NOT NULL,                 -- relative to project root
    sha256      text NOT NULL UNIQUE,          -- dedupe re-uploads
    bytes       bigint NOT NULL DEFAULT 0,
    model_id    text,                          -- manual: which model it documents; call: case model
    unit_no     int,                           -- photo: which unit
    taken_at    text,                          -- photo date / call date (YYYY-MM-DD)
    author      text,                          -- photo uploader / call caller
    note        text,                          -- photo note from the field
    status      text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    error       text,
    n_chunks    int NOT NULL DEFAULT 0,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS documents_status ON documents (status, id);

CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    chunk_id     text NOT NULL UNIQUE,
    document_id  bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    modality     text NOT NULL CHECK (modality IN ('text', 'image', 'audio')),
    source       text NOT NULL CHECK (source IN ('manual', 'photo', 'call')),
    model_id     text,
    unit_no      int,
    doc          text,
    page         int,
    payload      jsonb NOT NULL,
    text_vec     vector({TEXT_DIM}),           -- bge: manual text + call windows
    image_vec    vector({IMAGE_DIM}),          -- SigLIP: figures + photos (pixels)
    caption      text,                         -- caption-only BASELINE (not used by the system)
    caption_vec  vector({TEXT_DIM})
);
CREATE INDEX IF NOT EXISTS chunks_filter ON chunks (modality, model_id);
CREATE INDEX IF NOT EXISTS chunks_unit ON chunks (unit_no);
CREATE INDEX IF NOT EXISTS chunks_page ON chunks (doc, page) WHERE modality = 'image';
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
"""

_lock = threading.Lock()
_server = None


def dsn() -> str:
    global _server
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    with _lock:
        if _server is None:
            import pgserver
            config.PG_DATA.mkdir(parents=True, exist_ok=True)
            _server = pgserver.get_server(config.PG_DATA, cleanup_mode="stop")
        return _server.get_uri()


def _configure(conn):
    register_vector(conn)   # looks up the vector type OID inside an implicit transaction...
    conn.commit()           # ...which the pool requires to be closed before handing the connection out


@functools.lru_cache(maxsize=1)
def pool() -> ConnectionPool:
    # bootstrap the extension + schema on a plain connection first (register_vector needs the type)
    import psycopg
    with psycopg.connect(dsn(), autocommit=True) as c:
        c.execute(SCHEMA)
    p = ConnectionPool(dsn(), min_size=1, max_size=8, configure=_configure,
                       kwargs={"row_factory": dict_row}, open=True)
    return p


def conn():
    """with db.conn() as c: c.execute(...)  -- commits on success, rolls back on error."""
    return pool().connection()


def bump_version(c) -> int:
    return c.execute("UPDATE meta SET value = value + 1 WHERE key = 'index_version' RETURNING value").fetchone()["value"]


def index_version() -> int:
    with conn() as c:
        return c.execute("SELECT value FROM meta WHERE key = 'index_version'").fetchone()["value"]
