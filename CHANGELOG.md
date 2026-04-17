# Changelog

All notable changes to this project are documented in this file.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] — 2026-04-17

Initial public release of the v2 implementation. This is a correctness-focused
rewrite of the v1 `bcr_cache` crate.

### Fixed
- **Eviction now reclaims state and edge slots.** v1 only tombstoned the
  `value` field, which leaked state slots monotonically with the number of
  evict cycles. v2 reclaims via a state free-list and cascades eviction
  through parents that become childless.
  *Verified:* `scripts/compare_v1_v2.py` shows v1 accumulating 10 001 slots
  over 10 000 cycles; v2 stays at 2.
- **Hash collisions on the edge symbol are no longer silent.** v1 used the
  lower 64 bits of Murmur3 x64_128 and compared directly. v2 stores the full
  128 bits as `Symbol128` and compares both halves.
- **Complexity claims are honest.** v1 docstrings read "O(1) per-block state
  transitions"; the code did an O(E) linear scan over the edge run. v2
  documents `O(L/B · E)` with `O(L/B)` bounded for small E and `O(1)`
  expected above `EDGE_SCAN_THRESHOLD = 8` via a per-state `HashMap`.
- **Single-writer contract is enforced.** v1 claimed "lock-free" without any
  atomics or enforcement. v2 adds a Rust-side `writer_guard` that raises on
  reentrant mutation and a Python-side `threading.Lock` wrapper.

### Added
- Pure-Rust `BCRGraph` in `src/core.rs` (PyO3-free, testable with
  `cargo test --no-default-features` and no Python interpreter linking).
- `SGLangBCRCache` Python adapter mirroring SGLang's `BasePrefixCache` surface.
- `assert_invariants()` that walks the graph and reports dangling edges or
  inconsistent `value_to_state` entries. All tests call it after mutation.
- `stats()` exposing `state_count`, `live_state_count`, `free_state_count`,
  `free_hole_capacity`, `state_liveness`, `active_edge_count`, `edge_count`.
- 14 Rust unit tests + 17 Python regression tests (every v1 bug has a
  dedicated `test_v1_bug_*`).
- `scripts/compare_v1_v2.py` — side-by-side churn demonstration.
- `experiments/` — reproducible harnesses for correctness parity, 30-min
  soak, microbench vs. Python dict, and real-LLM serving benchmarks.

### Removed
- The `RustRadixCache` helper class from v1. Port on demand.
- vLLM backend integration (kept in v1 until SGLang integration lands).

### Known limitations
- Worst-case bound on per-block lookup is `O(E)` / `O(1)` expected via
  HashMap; not deterministic `O(1)`. A future v3 could use a treap or skip
  list.
- No atomic CAS primitives; single-writer serialization is required.
- BCR-memory-2 has not been integrated into an SGLang/vLLM scheduler;
  the microbench and algorithm-level numbers are competitive with a
  Python-dict reference, but end-to-end serving parity with SGLang's
  RadixCache has not been measured.

See [TECHNICAL_NOTE.md](TECHNICAL_NOTE.md) for the full comparison to
production prefix caches and honest discussion of what this project is and
is not.
