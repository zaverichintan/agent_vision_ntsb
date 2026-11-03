"""Request tracing to SQLite: for every request, what the agent did and what it called.

One row per request, one row per step (component, version, inputs, outputs, latency, error).
Files are recorded by name, size and sha256, never by content. User text is stored, so the
database is sensitive: it stays on the same machine as the agent and needs access control.
At scale, the same two tables move to Postgres unchanged.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .parsing import sha256_of

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    trace_id      TEXT PRIMARY KEY,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    agent_version TEXT NOT NULL,
    user_text     TEXT,
    files         TEXT,      -- JSON list of {name, size, sha256}
    routes        TEXT,      -- JSON list, one route per file
    status        TEXT NOT NULL,   -- running | ok | error
    output        TEXT,      -- JSON
    error         TEXT,
    latency_ms    REAL
);
CREATE TABLE IF NOT EXISTS steps (
    trace_id   TEXT NOT NULL REFERENCES requests(trace_id),
    step_no    INTEGER NOT NULL,
    name       TEXT NOT NULL,
    component  TEXT NOT NULL,
    version    TEXT NOT NULL,
    started_at TEXT NOT NULL,
    latency_ms REAL,
    inputs     TEXT,         -- JSON
    outputs    TEXT,         -- JSON
    error      TEXT,
    PRIMARY KEY (trace_id, step_no)
);
CREATE INDEX IF NOT EXISTS idx_requests_started ON requests(started_at);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json(x: Any) -> str:
    return json.dumps(x, default=str, ensure_ascii=False)


def describe_file(path: Path) -> dict:
    return {"name": path.name, "size": path.stat().st_size, "sha256": sha256_of(path)}


class Step:
    def __init__(self) -> None:
        self.outputs: Any = None


class RequestTrace:
    def __init__(self, tracer: "Tracer", trace_id: str):
        self.tracer, self.trace_id = tracer, trace_id
        self._step_no = 0
        self.routes: list[str] = []
        self.output: Any = None

    @contextmanager
    def step(self, name: str, component: str, version: str, inputs: Any = None):
        self._step_no += 1
        no, started, t0, s, error = self._step_no, _now(), time.perf_counter(), Step(), None
        try:
            yield s
        except Exception as e:
            error = repr(e)
            raise
        finally:
            self.tracer._write(
                "INSERT INTO steps VALUES (?,?,?,?,?,?,?,?,?,?)",
                (self.trace_id, no, name, component, version, started,
                 (time.perf_counter() - t0) * 1000, _json(inputs), _json(s.outputs), error))


class Tracer:
    def __init__(self, db_path: Path | str = "traces/traces.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")  # readers don't block the agent
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()  # bulk upload runs requests in parallel threads

    def _write(self, sql: str, params: tuple) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    @contextmanager
    def request(self, agent_version: str, user_text: str | None, files: list[Path]):
        trace_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        self._write("INSERT INTO requests (trace_id, started_at, agent_version, user_text, files, status) "
                    "VALUES (?,?,?,?,?, 'running')",
                    (trace_id, _now(), agent_version, user_text, _json([describe_file(f) for f in files])))
        rt, status, error = RequestTrace(self, trace_id), "ok", None
        try:
            yield rt
        except Exception as e:
            status, error = "error", repr(e)
            raise
        finally:
            self._write("UPDATE requests SET finished_at=?, routes=?, status=?, output=?, error=?, "
                        "latency_ms=? WHERE trace_id=?",
                        (_now(), _json(rt.routes), status, _json(rt.output), error,
                         (time.perf_counter() - t0) * 1000, trace_id))

    # --- lookup, for the technical person -------------------------------------------------
    # Reads use their own connection: safe from any thread while the agent writes (WAL mode).
    def _read(self, sql: str, params: tuple = ()) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def list_requests(self, limit: int = 20) -> list[dict]:
        return self._read("SELECT trace_id, started_at, agent_version, routes, status, "
                          "round(latency_ms) AS latency_ms, user_text FROM requests "
                          "ORDER BY started_at DESC LIMIT ?", (limit,))

    def get(self, trace_id: str) -> dict | None:
        reqs = self._read("SELECT * FROM requests WHERE trace_id LIKE ?", (trace_id + "%",))
        if not reqs:
            return None
        steps = self._read("SELECT * FROM steps WHERE trace_id=? ORDER BY step_no", (reqs[0]["trace_id"],))
        return {**reqs[0], "steps": steps}
