# BCR-memory-2: a correctness-fixed prefix cache and what we learned comparing it to production engines

**Author:** Armanas Povilionis
**Date:** April 2026
**Status:** technical note (not peer reviewed)

## TL;DR

We reviewed the [BCR-memory v1](../BCR-memory) prefix-cache implementation, found four
concrete bugs that would block peer review, and built **BCR-memory-2** with each bug fixed
and a regression test proving the fix holds. The implementation is correct by construction
and competitive with a Python-dict reference at the microbenchmark level.

We then ran the real state-of-the-art comparison — **Qwen2.5-7B-Instruct on a single NVIDIA L4
under SGLang 0.5.10.post1** — to see whether the v1 bugs also exist in production engines.
They don't: SGLang's `RadixCache` is flat under sustained load, and on cache-friendly traffic
it delivers a **21× TTFT improvement** (190 ms vs 4055 ms median) that BCR-memory-2 would
need to match or beat.

**Honest conclusion:** BCR-memory-2 is a clean, auditable, drop-in-ready implementation of the
BCR data structure that correctly handles the cases the v1 code did not. But the core
memory-leak fix — the headline claim the data supported cleanly — only matters relative to v1,
not relative to production engines. That reshapes what this project is: a reference
implementation + regression suite for a published algorithm, not a competitive systems paper.

---

## 1. What v1 got wrong

Four issues, all documented in the v1 code review we did before writing a single line of v2:

| # | Bug | Where in v1 | v2 fix |
|---|---|---|---|
| 1 | `evict` tombstones the value but never reclaims the state slot. The state vector grows monotonically with the number of eviction cycles. | `bcr_cache/src/lib.rs:60` | State free-list + cascading leaf eviction via parent edge splicing (`core.rs: evict → reclaim_state_if_unreachable`). |
| 2 | `hash_block` computes a 128-bit Murmur3 and discards the upper 64. A 64-bit edge symbol is not collision-safe at 2^32 blocks. | `bcr_cache/src/lib.rs:14-15` | `Symbol128 { lo, hi }`: both halves stored and compared. |
| 3 | Docstring claims O(1) per-block transition; code does O(E) linear scan. | `bcr_cache/src/lib.rs:87-92` | Honest complexity docs + per-state HashMap fallback above `EDGE_SCAN_THRESHOLD=8`. |
| 4 | "Lock-free" claim with no atomics and no enforcement. | n/a (claim only) | Rust-side `writer_guard` that panics on reentrant mutation + Python-side `threading.Lock` in the wrapper. |

## 2. Evidence each fix works

### 2.1 Unit-level

```
$ cargo test --lib --no-default-features      → 14/14 pass
$ pytest tests/                                → 17/17 pass
```

Each v1 bug has a dedicated test (`test_v1_bug_*`). All pass against v2; by construction they
would fail against v1.

### 2.2 v1-vs-v2 churn comparison

```
$ python scripts/compare_v1_v2.py --cycles 10000 --v1-wheel <v1>

Version                         Cycles   state_count   Notes
builtins.BCRCache (v2)           10000             2
builtins.BCRCache (v1)           10000         10001   BUG: states grew
```

v1 grows the state vector 1:1 with cycles; v2 stays at 2.

### 2.3 Real-LLM algorithm-level test (Exp 1)

Tokenizer: Qwen2.5-7B. 400 synthetic multi-turn chat requests through both BCR-memory-2 and a
pure-Python reference cache; assert equivalence on every `match_prefix / insert / evict /
release / acquire` op.

* Divergences: **0 / 537 ops**
* Hit rate: 90.15% (identical between implementations)
* Final `state_liveness`: 0.987

### 2.4 Cache-bookkeeping soak under sustained load (Exp 2)

30 minutes of continuous traffic at high op rate (no LLM — pure cache bookkeeping):

| Metric | Value |
|---|---|
| Duration | 1800 s |
| Ops served | **8,031,876** |
| RSS start | 785.8 MB |
| RSS end | 785.9 MB |
| State-liveness | **1.0 throughout** |
| `assert_invariants()` | clean at every 15 s sample |

v1 at this load would have leaked >8M state slots. v2's state count saturates at 179 and stays
there.

![soak](experiments/results/exp2_soak.png)

### 2.5 BCR-memory-2 vs. Python dict reference (Exp 3)

Same 2000-request workload through both:

| Op | BCR-memory-2 | Python dict | Winner |
|---|---|---|---|
| `match_prefix` p50 / p99 | **3.2 µs / 5.4 µs** | 4.9 µs / 9.9 µs | BCR 1.5–1.8× |
| `insert` p50 / p99 | **6.0 µs / 20.7 µs** | 10.6 µs / 24.3 µs | BCR 1.2–1.8× |
| `release` p50 | 0.53 µs | **0.30 µs** | Python dict (FFI overhead on BCR, negligible absolute) |
| Total wall time | **11 ms** | 16 ms | BCR 1.4× |
| Hit rate | 97.89% | 97.89% | identical |

## 3. The state-of-the-art comparison we actually needed

BCR-memory is pitched as a replacement for SGLang's `RadixCache`. We ran both on the same
hardware, same workload, same engine, to establish the SOTA bar:

**Setup:** Qwen2.5-7B fp16 on single L4 24 GB, SGLang 0.5.10.post1, `max_total_tokens = 65536`.

**Workloads:**
* **ShareGPT** — real chat traces, prefix-disjoint in practice.
* **GSP** — SGLang's built-in `generated-shared-prefix`, 10 groups × 50 prompts, 512-token
  shared system prefix per group. This is the traffic pattern prefix caches are designed for.

### 3.1 ShareGPT — cache is irrelevant here

| | Cache on | Cache off | Δ |
|---|---:|---:|---:|
| req/s | 3.17 | 3.18 | −0.3% |
| Output tok/s | 613.9 | 616.1 | −0.4% |
| TTFT median | 4147 ms | 4006 ms | +3.5% |
| TTFT p99 | 35863 ms | 35857 ms | ~0% |

**Finding:** with RadixCache on or off, throughput and latency are indistinguishable. ShareGPT
prompts rarely share prefixes, so the cache has nothing to hit. **This is also why the v1 BCR
paper's ShareGPT numbers don't say much about the cache — the workload is cache-insensitive.**

### 3.2 GSP — cache matters, and it works

| | Cache on | Cache off | Improvement |
|---|---:|---:|---:|
| req/s | 3.48 | 3.33 | +4.5% |
| Output tok/s | 445.7 | 425.8 | +4.7% |
| **TTFT median** | **190 ms** | 4055 ms | **21.3× faster** |
| **TTFT p99** | **326 ms** | 8477 ms | **26.0× faster** |
| E2E median | 11.7 s | 32.4 s | 2.8× faster |

**Finding:** on cache-friendly traffic, RadixCache wins dramatically on TTFT because the cache
hit lets the engine skip the shared-prefix prefill. Throughput is decode-bound on a single L4,
so req/s improves only modestly.

### 3.3 RadixCache under sustained load

8.6-minute continuous GSP stream (1200 prompts, 4 req/s, 20 groups). Server RSS sampled every 5 s.

| | Value |
|---|---|
| Post-warmup RSS range | 1163.8 → 1168.4 MB |
| **RSS drift over 471 s** | **+4.6 MB** |
| TTFT median (sustained) | 188 ms |
| Invariants | no observable growth anomalies |

**Finding:** SGLang's production RadixCache does **not** leak under sustained load. The v1 bug
that BCR-memory-2 fixes does not exist in the state-of-the-art engine.

## 4. What this means

The v2 implementation is correct and fast. But the motivating story for a top-venue systems
paper was: *"production prefix caches leak under churn; here is a fixed data structure."* Our
own soak test disproved the premise — SGLang doesn't leak. So the publishable contribution is
narrower:

* **For anyone using or citing the v1 BCR paper:** here is a correctness-fixed implementation
  with regression tests, suitable as a reference.
* **For the wider prefix-cache community:** we have a clean, reusable, self-contained
  flat-array DFA cache in Rust with 128-bit collision safety and proven bounded memory. It's
  a viable alternative to tree-based caches for systems that want a simpler data layout.
* **For a systems paper:** not sufficient on its own. Would require at minimum an end-to-end
  SGLang integration showing competitive serving throughput, plus ablations — roughly two more
  weeks of work that we did not pursue.

## 5. What was not done and why

| Not done | Why |
|---|---|
| BCR-memory-2 actually integrated into SGLang's scheduler | 1–2 days of source-level patching. Expected outcome based on microbench: parity with RadixCache, not a win. Not worth the cost without a differentiator. |
| vLLM comparison | `flash-attn-4` beta ↔ vLLM-0.19 `flash_attn.ops` path mismatch. Tractable in 30+ min, de-prioritised when SGLang soak already answered the leak question. |
| Multi-model validation (Llama, Mistral) | Would matter for a paper; doesn't change the correctness story. |
| Ablations (on vs off for each v2 fix) | Would matter for a paper; data not needed for the reference-implementation framing. |

## 6. What's in this repo

```
bcr_cache/            Rust crate + PyO3 bindings + Python wrapper + unit tests
experiments/          Reproducible harness scripts + raw results for each run
  prompts.py          Synthetic chat corpus with prefix reuse
  reference_cache.py  Pure-Python prefix cache for differential testing
  exp1_correctness_parity.py
  exp2_soak.py
  exp3_throughput.py
  serving_bench.sh    SGLang + vLLM launch + bench harness
  plot_soak.py
  results/            All JSON + CSV from the experiments described here
README.md             Quick-start, build, test
TECHNICAL_NOTE.md     This file
CHANGELOG.md
LICENSE               Dual MIT / Apache-2.0
```

Everything is reproducible from a fresh clone + GCP L4 spot for ≈ $1.

## 7. Reproducibility

### Local (no GPU): unit + regression tests

```bash
cd bcr_cache
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 cargo test --lib --no-default-features
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin build --release
pip install --force-reinstall target/wheels/bcr_cache-*.whl
pytest tests/
```

### Local: Exp 1, 2, 3 (tokenizer only, no LLM)

```bash
cd experiments
pip install transformers psutil matplotlib
python exp1_correctness_parity.py --n-requests 400 --output results/exp1.json
python exp2_soak.py --duration-sec 1800 --output results/exp2.json
python plot_soak.py --input results/exp2.json --out results/exp2_soak.png
python exp3_throughput.py --n-requests 2000 --output results/exp3.json
```

### GCP: state-of-the-art serving benchmarks

Provision a spot L4 with Deep Learning VM (`pytorch-2-9-cu129-ubuntu-2204-nvidia-580`
family, 200 GB disk), install `sglang[all]` in one venv and `vllm` in another, set
`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`, download Qwen2.5-7B-Instruct, then:

```bash
bash experiments/serving_bench.sh
```

See `experiments/README.md` for the full step-by-step.

## 8. Citation

If you use this implementation or the regression suite:

```
@software{bcr_memory_2_2026,
  author = {Povilionis, Armanas},
  title  = {BCR-memory-2: a correctness-fixed block-compressed prefix cache},
  year   = {2026},
  url    = {https://github.com/armanas/BCR-memory-2}
}
```

The underlying algorithm comes from the BCR-memory v1 project; this repo supersedes that
implementation where correctness matters.
