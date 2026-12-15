"""API-key authentication. Keys are stored only as SHA-256 hashes and map to a user and groups."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class User:
    user_id: str
    groups: frozenset[str]


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class ApiKeyAuth:
    def __init__(self, entries: list[dict]) -> None:
        self.entries = [
            (e["key_sha256"], User(e["user_id"], frozenset(g.lower() for g in e["groups"]))) for e in entries
        ]

    @classmethod
    def from_file(cls, path: Path) -> ApiKeyAuth:
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["keys"])

    def authenticate(self, key: str | None) -> User | None:
        if not key:
            return None
        digest = hash_key(key)
        match = None
        for stored, user in self.entries:  # compare against every entry to keep timing uniform
            if hmac.compare_digest(stored, digest):
                match = user
        return match
