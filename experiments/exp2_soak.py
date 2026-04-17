"""Exp 2 — soak test under sustained traffic.

Replays a long request stream against BCR-memory-2 and samples memory
consumption every 15 seconds. The v1 version would leak state slots
under this workload and RSS would grow linearly. v2 should stay flat.

Metrics sampled:
* RSS of the current process (psutil).
* `BCRCache.stats()`: state_count, live_state_count, free_state_count,
  state_liveness, active_edge_count, edge_count.

We tokenize with Qwen2.5 but do not load the model — this is a pure
cache-bookkeeping soak test.

Output: JSON with the time series, plus pass/fail based on:
1. `live_state_count` bounded across the run (never exceeds, say, 10×
   its post-warmup value).
2. RSS growth limited to a small, sub-linear factor.
3. `assert_invariants()` clean at every snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt, generate_stream  # noqa: E402

from bcr_cache import SGLangBCRCache  # noqa: E402


@dataclass
class Sample:
    t_sec: float
    rss_mb: float
    live_state_count: int
    state_count: int
    free_state_count: int
    state_liveness: float
    active_edge_count: int
    edge_count: int
    requests_served: int
    invariants_ok: bool


def sample_now(start_t: float, cache: SGLangBCRCache, process, n_served: int) -> Sample:
    import psutil  # type: ignore

    rss_mb = process.memory_info().rss / (1024 * 1024)
    s = cache.stats()
    ok = True
    try:
        cache.assert_invariants()
    except Exception:
        ok = False
    return Sample(
        t_sec=time.time() - start_t,
        rss_mb=rss_mb,
        live_state_count=s.live_state_count,
        state_count=s.state_count,
        free_state_count=s.free_state_count,
        state_liveness=s.state_liveness,
        active_edge_count=s.active_edge_count,
        edge_count=s.edge_count,
        requests_served=n_served,
        invariants_ok=ok,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default=os.path.expanduser("~/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--duration-sec", type=float, default=1800.0, help="total soak length")
    ap.add_argument("--sample-interval-sec", type=float, default=15.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    bcr = SGLangBCRCache(block_size=args.block_size)

    import psutil  # type: ignore
    process = psutil.Process()

    # We stream requests forever (wrapping) until duration elapses.
    stream = generate_stream(100_000, seed=0xBC2E)
    next_block_id = 1
    allocated: List[int] = []

    samples: List[Sample] = []
    start = time.time()
    next_sample_at = start
    n_served = 0
    i = 0

    # Mild eviction pressure: once we have > 4000 allocated blocks, evict
    # the oldest 200 each step. Roughly simulates KV-memory pressure.
    evict_high_water = 4000
    evict_step = 200

    while True:
        now = time.time()
        if now - start >= args.duration_sec:
            break
        if now >= next_sample_at:
            s = sample_now(start, bcr, process, n_served)
            samples.append(s)
            next_sample_at = now + args.sample_interval_sec
            if not s.invariants_ok:
                print(
                    f"INVARIANT VIOLATION at t={s.t_sec:.1f}s, requests={n_served}",
                    file=sys.stderr,
                )
                break

        spec = stream[i % len(stream)]
        i += 1
        prompt = build_prompt(spec)
        tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]

        bcr_len, bcr_vals = bcr.match_prefix(tokens)
        complete_blocks = len(tokens) // args.block_size
        to_assign = max(0, complete_blocks - bcr_len // args.block_size)
        new_values = list(range(next_block_id, next_block_id + to_assign))
        next_block_id += to_assign
        if to_assign > 0:
            full_values = list(bcr_vals) + new_values
            bcr.insert(tokens[: complete_blocks * args.block_size], full_values)
        bcr.release(new_values)
        allocated.extend(new_values)
        n_served += 1

        # Eviction pressure.
        if len(allocated) > evict_high_water:
            to_drop = allocated[:evict_step]
            allocated = allocated[evict_step:]
            for v in to_drop:
                if bcr.refcount(v) == 0:
                    bcr.evict(v)

    # Final sample.
    samples.append(sample_now(start, bcr, process, n_served))

    # Post-run pass/fail analysis.
    if len(samples) < 4:
        verdict = {"pass": False, "reason": "too few samples"}
    else:
        warmup = samples[len(samples) // 4]  # 25% mark
        final = samples[-1]
        rss_growth_ratio = final.rss_mb / max(warmup.rss_mb, 1.0)
        live_ratio = final.live_state_count / max(warmup.live_state_count, 1)
        verdict = {
            "pass": (
                all(s.invariants_ok for s in samples)
                and rss_growth_ratio < 1.30  # under 30% growth post-warmup
                and live_ratio < 1.50
            ),
            "rss_growth_ratio": rss_growth_ratio,
            "live_state_growth_ratio": live_ratio,
            "warmup_rss_mb": warmup.rss_mb,
            "final_rss_mb": final.rss_mb,
        }

    out = {
        "config": vars(args),
        "n_requests": n_served,
        "n_samples": len(samples),
        "verdict": verdict,
        "samples": [s.__dict__ for s in samples],
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp2] duration={final.t_sec:.1f}s  requests={n_served}  "
          f"rss_start={warmup.rss_mb:.1f}MB  rss_final={final.rss_mb:.1f}MB  "
          f"pass={verdict['pass']}")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
