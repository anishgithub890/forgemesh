"""Bounded, expiring storage for explicitly reusable generation results."""

import re
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from time import monotonic

from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation


@dataclass(frozen=True)
class CacheScope:
    owner_id: str
    repo_id: str
    commit: str

    def __post_init__(self) -> None:
        if not self.owner_id.strip() or not self.repo_id.strip():
            raise ValueError("Cache scope requires an owner and repository.")
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", self.commit):
            raise ValueError("Cache scope requires a full Git commit ID.")


@dataclass(frozen=True)
class ResponseCacheKey:
    scope: CacheScope
    runtime: str
    model_revision: str
    settings: Settings
    prompt_sha256: str
    schema_sha256: str | None


class ResponseCache:
    def __init__(
        self, *, ttl_seconds: float, max_entries: int, clock: Callable[[], float] = monotonic,
    ) -> None:
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Cache TTL must be positive and finite.")
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Cache capacity must be a positive integer.")
        self._ttl = ttl_seconds
        self._capacity = max_entries
        self._clock = clock
        self._entries: OrderedDict[ResponseCacheKey, tuple[float, Generation]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: ResponseCacheKey) -> Generation | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires, result = entry
            if self._clock() >= expires:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return result

    def put(self, key: ResponseCacheKey, result: Generation) -> None:
        if not result.complete:
            return
        with self._lock:
            now = self._clock()
            for expired in [key for key, (expires, _) in self._entries.items() if expires <= now]:
                del self._entries[expired]
            self._entries[key] = (now + self._ttl, result)
            self._entries.move_to_end(key)
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
