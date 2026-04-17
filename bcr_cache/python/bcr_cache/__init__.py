"""BCR prefix cache (v2) — Python surface.

This package wraps the Rust extension ``bcr_cache._native`` with two
goals:

1. Provide a thread-safe ``BCRCache`` that enforces the single-writer
   invariant declared in the Rust core. The native type is
   ``#[pyclass(unsendable)]`` so it cannot cross Python threads; this
   wrapper serializes writers under a lock.

2. Ship an SGLang ``BasePrefixCache`` adapter, ``SGLangBCRCache``, that
   plugs the fixed implementation into SGLang's scheduler with no changes
   to the scheduler itself. It mirrors the v1 wrapper's public surface.

The underlying Rust module is exposed as ``bcr_cache._native`` for
advanced users who want to bypass the lock (e.g. in single-threaded
benchmarking).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

try:
    from . import _native  # type: ignore
except ImportError as e:  # pragma: no cover - surfaced only when unbuilt
    raise ImportError(
        "bcr_cache native extension not built. Run "
        "`maturin develop --release` from the crate root."
    ) from e

EDGE_SCAN_THRESHOLD: int = int(getattr(_native, "EDGE_SCAN_THRESHOLD", 8))

__all__ = [
    "BCRCache",
    "SGLangBCRCache",
    "BCRStats",
    "EDGE_SCAN_THRESHOLD",
]


@dataclass(frozen=True)
class BCRStats:
    """Snapshot of cache health. See README for what healthy looks like."""

    state_count: int
    live_state_count: int
    edge_count: int
    active_edge_count: int
    free_state_count: int
    free_hole_capacity: int
    state_liveness: float

    @property
    def edge_liveness(self) -> float:
        if self.edge_count == 0:
            return 1.0
        return self.active_edge_count / self.edge_count


class BCRCache:
    """Thread-safe wrapper around the native ``_native.BCRCache``.

    All mutating methods (``insert``, ``evict``) take the write lock.
    Readers (``match_prefix``) also take the lock because the Rust type is
    ``unsendable`` and the underlying graph is not safe to observe mid-write.
    If you can prove single-threaded access in your deployment, use
    ``bcr_cache._native.BCRCache`` directly to avoid the lock overhead.
    """

    __slots__ = ("_inner", "_lock", "_block_size")

    def __init__(self, block_size: int, *, use_freelist: bool = True) -> None:
        if block_size < 1:
            raise ValueError("block_size must be >= 1")
        self._inner = _native.BCRCache(block_size, use_freelist)
        self._lock = threading.Lock()
        self._block_size = int(block_size)

    @property
    def block_size(self) -> int:
        return self._block_size

    def insert(self, tokens: Sequence[int], values: Sequence[int]) -> int:
        """Insert tokens → block values. Returns number of blocks inserted."""
        with self._lock:
            return int(self._inner.insert(list(tokens), list(values)))

    def evict(self, value: int) -> bool:
        """Evict the block keyed by ``value``. Returns True iff a block was removed."""
        with self._lock:
            return bool(self._inner.evict(int(value)))

    def match_prefix(self, tokens: Sequence[int]) -> Tuple[int, List[int]]:
        with self._lock:
            matched_len, matched_values = self._inner.match_prefix(list(tokens))
        return int(matched_len), list(matched_values)

    def assert_invariants(self) -> None:
        """Raise RuntimeError if the graph is internally inconsistent."""
        with self._lock:
            self._inner.assert_invariants()

    def stats(self) -> BCRStats:
        with self._lock:
            return BCRStats(
                state_count=int(self._inner.state_count()),
                live_state_count=int(self._inner.live_state_count()),
                edge_count=int(self._inner.edge_count()),
                active_edge_count=int(self._inner.active_edge_count()),
                free_state_count=int(self._inner.free_state_count()),
                free_hole_capacity=int(self._inner.free_hole_capacity()),
                state_liveness=float(self._inner.state_liveness()),
            )

    def edge_distribution(self) -> dict:
        with self._lock:
            return dict(self._inner.get_edge_distribution())

    # Convenience for code that mixes v1-style attribute names.
    def state_count(self) -> int:
        return self.stats().state_count


# --- SGLang adapter ----------------------------------------------------------
#
# SGLang's BasePrefixCache exposes a small surface: `insert`, `match_prefix`,
# `evict`, `reset`, and a few ref-counting helpers. We reproduce that
# surface exactly so SGLang can swap this in without scheduler changes.
# The adapter *does not* import sglang — we match the protocol structurally,
# which keeps this package installable on machines without sglang.


class SGLangBCRCache:
    """Adapter that exposes :class:`BCRCache` under SGLang's prefix-cache API.

    Only the methods SGLang's scheduler actually calls are implemented.
    The key difference from v1's wrapper is that eviction returns correct
    liveness information (since the v2 core actually reclaims state slots).

    SGLang treats the cache as single-writer within a scheduler tick; we
    add a lock anyway because the cost is negligible and it protects
    against accidental cross-thread use.
    """

    __slots__ = ("_cache", "_refcounts", "_lock")

    def __init__(self, block_size: int = 16) -> None:
        self._cache = BCRCache(block_size=block_size)
        # Ref counts are keyed by block value; SGLang uses them to decide
        # when a block is safe to evict. A dict is fine at the scale we care
        # about (millions of blocks fit in ~100MB of refcount bookkeeping).
        self._refcounts: dict[int, int] = {}
        self._lock = threading.Lock()

    # -- SGLang BasePrefixCache surface -----------------------------------

    def insert(self, token_ids: Sequence[int], block_values: Sequence[int]) -> int:
        with self._lock:
            n = self._cache.insert(token_ids, block_values)
            for v in list(block_values)[:n]:
                self._refcounts[int(v)] = self._refcounts.get(int(v), 0) + 1
            return n

    def match_prefix(self, token_ids: Sequence[int]) -> Tuple[int, List[int]]:
        return self._cache.match_prefix(token_ids)

    def evict(self, value: int) -> bool:
        """Evict the given block. Caller is responsible for ensuring refcount
        has reached zero before calling."""
        with self._lock:
            if self._refcounts.get(int(value), 0) > 0:
                # Not safe to evict. SGLang should not call us here; return
                # False so the scheduler can notice.
                return False
            removed = self._cache.evict(int(value))
            if removed:
                self._refcounts.pop(int(value), None)
            return removed

    def acquire(self, values: Iterable[int]) -> None:
        """Increment refcounts for the given block values."""
        with self._lock:
            for v in values:
                self._refcounts[int(v)] = self._refcounts.get(int(v), 0) + 1

    def release(self, values: Iterable[int]) -> None:
        """Decrement refcounts. A block at refcount 0 is eligible for eviction."""
        with self._lock:
            for v in values:
                iv = int(v)
                cur = self._refcounts.get(iv, 0)
                if cur <= 1:
                    self._refcounts.pop(iv, None)
                else:
                    self._refcounts[iv] = cur - 1

    def reset(self) -> None:
        with self._lock:
            self._cache = BCRCache(block_size=self._cache.block_size)
            self._refcounts.clear()

    # -- Diagnostics ------------------------------------------------------

    def stats(self) -> BCRStats:
        return self._cache.stats()

    def assert_invariants(self) -> None:
        self._cache.assert_invariants()

    def refcount(self, value: int) -> int:
        with self._lock:
            return int(self._refcounts.get(int(value), 0))

    def in_use_block_count(self) -> int:
        with self._lock:
            return sum(1 for c in self._refcounts.values() if c > 0)
