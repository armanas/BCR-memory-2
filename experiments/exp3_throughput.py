"""Exp 3 — cache-bookkeeping throughput vs. a reference.

Measures how much wall-clock time the *prefix cache* spends on its own
bookkeeping (insert / match_prefix / evict) during a realistic request
stream. Compares BCR-memory-2 against a simple Python-dict reference.

This is NOT end-to-end serving throughput — that would require a real
LLM in the loop, and our goal here is to isolate the cache's
contribution. If BCR-memory-2's per-op overhead is within, say, 2×
of the Python dict, it's a clean win (we get correctness + bounded
memory + 128-bit collision safety for essentially no cost).

Output: JSON with per-op timing percentiles.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt, generate_stream  # noqa: E402
from reference_cache import ReferenceCache  # noqa: E402

from bcr_cache import SGLangBCRCache  # noqa: E402


def time_cache(
    name: str,
    cache,
    tokens_stream: List[List[int]],
    block_size: int,
) -> dict:
    """Drive the cache through the stream, timing each op class."""
    t_match: List[float] = []
    t_insert: List[float] = []
    t_release: List[float] = []
    t_evict: List[float] = []
    next_block_id = 1
    allocated: List[int] = []
    evict_hw, evict_step = 4000, 200
    hits_tokens = 0
    total_tokens = 0

    wall_start = time.perf_counter()
    for tokens in tokens_stream:
        t0 = time.perf_counter()
        mlen, mvals = cache.match_prefix(tokens)
        t_match.append(time.perf_counter() - t0)
        hits_tokens += mlen
        total_tokens += (len(tokens) // block_size) * block_size

        complete_blocks = len(tokens) // block_size
        to_assign = max(0, complete_blocks - mlen // block_size)
        new_values = list(range(next_block_id, next_block_id + to_assign))
        next_block_id += to_assign
        if to_assign > 0:
            full = list(mvals) + new_values
            t0 = time.perf_counter()
            cache.insert(tokens[: complete_blocks * block_size], full)
            t_insert.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cache.release(new_values)
        t_release.append(time.perf_counter() - t0)
        allocated.extend(new_values)

        if len(allocated) > evict_hw:
            to_drop = allocated[:evict_step]
            allocated = allocated[evict_step:]
            t0 = time.perf_counter()
            for v in to_drop:
                if cache.refcount(v) == 0:
                    cache.evict(v)
            t_evict.append(time.perf_counter() - t0)

    wall_elapsed = time.perf_counter() - wall_start

    def pct(lst, p):
        if not lst:
            return 0.0
        return float(statistics.quantiles(lst, n=100)[p - 1]) if len(lst) >= 2 else lst[0]

    def us_stats(label, lst):
        return {
            "n": len(lst),
            "p50_us": pct(lst, 50) * 1e6,
            "p95_us": pct(lst, 95) * 1e6,
            "p99_us": pct(lst, 99) * 1e6,
            "mean_us": (sum(lst) / len(lst) * 1e6) if lst else 0.0,
            "total_sec": sum(lst),
        }

    return {
        "impl": name,
        "wall_elapsed_sec": wall_elapsed,
        "hit_rate": hits_tokens / max(total_tokens, 1),
        "match": us_stats("match", t_match),
        "insert": us_stats("insert", t_insert),
        "release": us_stats("release", t_release),
        "evict": us_stats("evict", t_evict),
        "total_cache_time_sec": sum(t_match) + sum(t_insert) + sum(t_release) + sum(t_evict),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default=os.path.expanduser("~/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--n-requests", type=int, default=2000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    stream = generate_stream(args.n_requests, seed=0xBC2E)
    tokens_stream = []
    for spec in stream:
        tokens_stream.append(
            tokenizer(build_prompt(spec), add_special_tokens=False)["input_ids"]
        )

    results = []
    for name, factory in [
        ("BCR-memory-2", lambda: SGLangBCRCache(block_size=args.block_size)),
        ("Reference (Python dict)", lambda: ReferenceCache(block_size=args.block_size)),
    ]:
        # reference cache needs an insert() compatible signature; wrap if needed
        cache = factory()
        if name.startswith("Reference"):
            # Monkey-shim: release/refcount already match; insert/match_prefix already match.
            pass
        r = time_cache(name, cache, tokens_stream, args.block_size)
        results.append(r)
        print(
            f"[{name}] wall={r['wall_elapsed_sec']:.2f}s  "
            f"match p50={r['match']['p50_us']:.1f}us p99={r['match']['p99_us']:.1f}us  "
            f"insert p50={r['insert']['p50_us']:.1f}us p99={r['insert']['p99_us']:.1f}us  "
            f"hit_rate={r['hit_rate']:.2%}"
        )

    with open(args.output, "w") as f:
        json.dump(
            {"n_requests": args.n_requests, "block_size": args.block_size, "results": results},
            f,
            indent=2,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
