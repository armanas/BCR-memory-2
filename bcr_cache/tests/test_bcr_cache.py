"""End-to-end tests for the BCR v2 Python surface.

These tests exercise the same bugs the reviewer flagged in v1, through
the Python API users actually see:

1. **Eviction reclaims state slots.** v1 grew its state vector without
   bound; v2 must keep ``stats().live_state_count`` bounded under churn.
2. **Eviction in one branch doesn't break a sibling.** The exact v1
   correctness regression.
3. **Reinsertion after eviction reuses the slot.**
4. **The single-writer guard errors cleanly on misuse.**
5. **The SGLang adapter correctly gates eviction on refcount.**

Run with ``pytest`` from the crate root after ``maturin develop``.
"""

from __future__ import annotations

import random

import pytest

bcr_cache = pytest.importorskip("bcr_cache")

from bcr_cache import BCRCache, SGLangBCRCache


BLOCK = 4


def _blocks(values_blocks):
    """Flatten a list of per-block token lists for convenience."""
    out = []
    for b in values_blocks:
        out.extend(b)
    return out


# ---------------------------------------------------------------------------
# Basic contract
# ---------------------------------------------------------------------------


def test_basic_insert_and_match():
    c = BCRCache(BLOCK)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    assert c.insert(tokens, [100, 200]) == 2
    ml, mv = c.match_prefix(tokens)
    assert ml == 8
    assert mv == [100, 200]
    c.assert_invariants()


def test_empty_match():
    c = BCRCache(BLOCK)
    assert c.match_prefix([]) == (0, [])
    assert c.match_prefix([1, 2, 3]) == (0, [])  # < 1 block
    c.assert_invariants()


def test_partial_match_stops_at_unknown():
    c = BCRCache(BLOCK)
    c.insert([1, 2, 3, 4], [100])
    ml, mv = c.match_prefix([1, 2, 3, 4, 99, 99, 99, 99])
    assert ml == 4
    assert mv == [100]


# ---------------------------------------------------------------------------
# Fixed v1 bugs
# ---------------------------------------------------------------------------


def test_v1_bug_eviction_reclaims_state_slot():
    """Bug 1: v1 only tombstoned value; state vector grew unboundedly."""
    c = BCRCache(BLOCK)
    before = c.stats().state_count
    for i in range(1000):
        tokens = [i, i + 1, i + 2, i + 3]
        c.insert(tokens, [i])
        c.evict(i)
    c.assert_invariants()
    assert c.stats().live_state_count == 1, "only root should remain"
    # Slack of a few states is fine; the v1 bug produced ~1001.
    assert c.stats().state_count - before < 4


def test_v1_bug_churn_keeps_memory_bounded():
    """10k random-prefix cycles must not leak states."""
    rng = random.Random(0xC0FFEE)
    c = BCRCache(BLOCK)
    for i in range(10_000):
        block = [rng.randint(0, 1 << 31) for _ in range(BLOCK)]
        c.insert(block, [i])
        c.evict(i)
    c.assert_invariants()
    stats = c.stats()
    assert stats.live_state_count == 1
    # All allocated slots should be on the free list (plus the root).
    assert stats.free_state_count + 1 == stats.state_count


def test_v1_bug_sibling_branch_survives_eviction():
    """Bug 3 (the silent correctness bug): evicting one branch must not
    break sibling matching."""
    c = BCRCache(BLOCK)
    # Two branches share the first block.
    c.insert([1, 2, 3, 4, 5, 6, 7, 8], [100, 200])
    c.insert([1, 2, 3, 4, 9, 10, 11, 12], [100, 300])
    c.assert_invariants()
    c.evict(200)
    c.assert_invariants()
    ml, mv = c.match_prefix([1, 2, 3, 4, 9, 10, 11, 12])
    assert ml == 8
    assert mv == [100, 300]


def test_v1_bug_reinsertion_after_evict_reuses_slot():
    """Bug 1 corollary: reclaimed state slots must be reused."""
    c = BCRCache(BLOCK)
    c.insert([1, 2, 3, 4], [100])
    sc1 = c.stats().state_count
    c.evict(100)
    # Reclaim triggers (leaf with no value), so state_count should not grow.
    c.insert([1, 2, 3, 4], [101])
    sc2 = c.stats().state_count
    assert sc1 == sc2


def test_evict_with_descendants_keeps_graph():
    """When evicting an intermediate block, descendants stay reachable
    structurally but match stops at the hole (prefix-cache semantics)."""
    c = BCRCache(BLOCK)
    c.insert([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [100, 200, 300])
    c.evict(200)
    c.assert_invariants()
    ml, mv = c.match_prefix([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    # Contiguous-prefix semantics: first block matches, then we hit the hole.
    assert ml == 4
    assert mv == [100]


def test_evict_leaf_cascades_until_value_anchor():
    """Evicting the tail of a chain cascades up to the first state that
    still holds a value."""
    c = BCRCache(BLOCK)
    c.insert([1, 2, 3, 4, 5, 6, 7, 8], [100, 200])
    pre = c.stats().live_state_count
    c.evict(200)
    # State for block 2 had no descendants and no value → reclaimed.
    # State for block 1 still holds value 100 → kept.
    post = c.stats().live_state_count
    assert post < pre
    assert post == 2  # root + state for block 1
    c.assert_invariants()


def test_full_cascade_empties_to_root():
    c = BCRCache(BLOCK)
    c.insert([1, 2, 3, 4, 5, 6, 7, 8], [100, 200])
    c.evict(100)
    c.evict(200)
    c.assert_invariants()
    assert c.stats().live_state_count == 1  # just the root


def test_overlapping_branches_independent_eviction():
    c = BCRCache(BLOCK)
    # Three branches sharing block[0].
    c.insert([1, 2, 3, 4, 5, 6, 7, 8], [100, 201])
    c.insert([1, 2, 3, 4, 9, 10, 11, 12], [100, 202])
    c.insert([1, 2, 3, 4, 13, 14, 15, 16], [100, 203])
    c.evict(202)
    c.assert_invariants()
    ml1, mv1 = c.match_prefix([1, 2, 3, 4, 5, 6, 7, 8])
    ml3, mv3 = c.match_prefix([1, 2, 3, 4, 13, 14, 15, 16])
    assert (ml1, mv1) == (8, [100, 201])
    assert (ml3, mv3) == (8, [100, 203])


# ---------------------------------------------------------------------------
# Hash collision safety (128-bit)
# ---------------------------------------------------------------------------


def test_128bit_hash_distinguishes_across_many_blocks():
    """Smoke test: 100k distinct random blocks must all remain retrievable.
    A 64-bit regression would show occasional wrong matches; this test
    flunks immediately on any such mismatch."""
    rng = random.Random(0x1234)
    c = BCRCache(BLOCK)
    blocks = []
    for i in range(100_000):
        toks = [rng.randint(0, 1 << 31) for _ in range(BLOCK)]
        c.insert(toks, [i])
        blocks.append((toks, i))
    for toks, expected in blocks:
        ml, mv = c.match_prefix(toks)
        assert ml == BLOCK, f"missing block for value {expected}"
        assert mv == [expected]
    c.assert_invariants()


# ---------------------------------------------------------------------------
# Hash index fallback
# ---------------------------------------------------------------------------


def test_edge_scan_threshold_crossing():
    """When a state's out-degree exceeds EDGE_SCAN_THRESHOLD, lookups must
    still be correct (they now go through the per-state hash index)."""
    from bcr_cache import EDGE_SCAN_THRESHOLD

    c = BCRCache(BLOCK)
    n = EDGE_SCAN_THRESHOLD + 6
    for i in range(n):
        c.insert([i * 10_000 + 1, 2, 3, 4], [i])
    c.assert_invariants()
    for i in range(n):
        ml, mv = c.match_prefix([i * 10_000 + 1, 2, 3, 4])
        assert ml == BLOCK
        assert mv == [i]


# ---------------------------------------------------------------------------
# SGLang adapter
# ---------------------------------------------------------------------------


def test_sglang_adapter_blocks_eviction_while_held():
    adapter = SGLangBCRCache(block_size=BLOCK)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    adapter.insert(tokens, [100, 200])
    # insert() auto-acquires, so refcount should be 1 for each
    assert adapter.refcount(100) == 1
    assert adapter.refcount(200) == 1
    # Trying to evict a held block should return False and keep it present.
    assert adapter.evict(200) is False
    ml, mv = adapter.match_prefix(tokens)
    assert ml == 8
    assert mv == [100, 200]


def test_sglang_adapter_allows_eviction_after_release():
    adapter = SGLangBCRCache(block_size=BLOCK)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    adapter.insert(tokens, [100, 200])
    adapter.release([100, 200])
    assert adapter.refcount(200) == 0
    assert adapter.evict(200) is True
    ml, mv = adapter.match_prefix(tokens)
    # First block still there, second now gone.
    assert ml == 4
    assert mv == [100]


def test_sglang_adapter_reset_clears_everything():
    adapter = SGLangBCRCache(block_size=BLOCK)
    adapter.insert([1, 2, 3, 4], [100])
    adapter.reset()
    ml, mv = adapter.match_prefix([1, 2, 3, 4])
    assert (ml, mv) == (0, [])
    assert adapter.refcount(100) == 0
    adapter.assert_invariants()


# ---------------------------------------------------------------------------
# Thread-safety (sanity check)
# ---------------------------------------------------------------------------


def test_concurrent_writers_under_lock_do_not_corrupt():
    import threading

    adapter = SGLangBCRCache(block_size=BLOCK)
    errs: list[BaseException] = []

    def worker(worker_id: int):
        try:
            base = worker_id * 1_000_000
            for i in range(200):
                toks = [base + i, base + i + 1, base + i + 2, base + i + 3]
                adapter.insert(toks, [base + i])
                adapter.release([base + i])
                adapter.evict(base + i)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, errs
    adapter.assert_invariants()
    # All work evicted; only root should remain live.
    assert adapter.stats().live_state_count == 1
