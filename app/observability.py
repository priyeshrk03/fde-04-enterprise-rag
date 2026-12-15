"""Structured JSON logging, Prometheus-style metrics and a SQLite trace store."""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

LATENCY_BUCKETS_MS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, default=str)


def get_logger(name: str = "rag") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class Metrics:
    """Minimal thread-safe counters and histograms rendered in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self.hist: dict[tuple[str, tuple], list] = {}
        self.help = {
            "rag_requests_total": ("counter", "Query requests by outcome"),
            "rag_abstentions_total": ("counter", "Queries answered with I don't know"),
            "rag_injection_flags_total": ("counter", "Retrieved chunks flagged for prompt injection"),
            "rag_auth_failures_total": ("counter", "Requests rejected for missing or invalid API key"),
            "rag_llm_tokens_total": ("counter", "Estimated or reported LLM tokens"),
            "rag_stage_latency_ms": ("histogram", "Per-stage latency in milliseconds"),
        }

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        with self._lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def observe(self, name: str, value_ms: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            h = self.hist.setdefault(key, [[0] * len(LATENCY_BUCKETS_MS), 0.0, 0])
            for i, bound in enumerate(LATENCY_BUCKETS_MS):
                if value_ms <= bound:
                    h[0][i] += 1
            h[1] += value_ms
            h[2] += 1

    @staticmethod
    def _labels(pairs) -> str:
        return "{" + ",".join(f'{k}="{v}"' for k, v in pairs) + "}" if pairs else ""

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for name, (kind, text) in self.help.items():
                lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]
                if kind == "counter":
                    for (n, labels), v in sorted(self.counters.items()):
                        if n == name:
                            lines.append(f"{name}{self._labels(labels)} {v}")
                else:
                    for (n, labels), (buckets, total, count) in sorted(self.hist.items()):
                        if n != name:
                            continue
                        for bound, c in zip(LATENCY_BUCKETS_MS, buckets, strict=True):
                            lines.append(f"{name}_bucket{self._labels(labels + (('le', str(bound)),))} {c}")
                        lines.append(f"{name}_bucket{self._labels(labels + (('le', '+Inf'),))} {count}")
                        lines.append(f"{name}_sum{self._labels(labels)} {round(total, 3)}")
                        lines.append(f"{name}_count{self._labels(labels)} {count}")
        return "\n".join(lines) + "\n"


class TraceStore:
    """Stores one JSON trace per query, keyed by request id, for later inspection."""

    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS traces (request_id TEXT PRIMARY KEY, ts REAL, user_id TEXT, payload TEXT)"
        )
        self.conn.commit()

    def save(self, trace: dict) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO traces VALUES (?, ?, ?, ?)",
                (trace["request_id"], time.time(), trace["user_id"], json.dumps(trace, default=str)),
            )
            self.conn.commit()

    def get(self, request_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute("SELECT payload FROM traces WHERE request_id = ?", (request_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            rows = self.conn.execute("SELECT payload FROM traces ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [json.loads(r[0]) for r in rows]
