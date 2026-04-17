"""Exp 1 — correctness parity on real Qwen-tokenized traffic.

Tokenizes a sequence of real chat prompts with the Qwen2.5 tokenizer,
then drives BOTH BCR-memory-2's `SGLangBCRCache` and a pure-Python
`ReferenceCache` through the exact same sequence of cache operations
(insert / match / acquire / release / evict). After every operation,
we assert that both caches return the same `(matched_len,
matched_values)`. Any divergence is a BCR-memory-2 correctness bug.

This doesn't load the model itself — we only need the tokenizer to get
realistic token streams. That keeps the test fast (~30 s) while still
using the same token space the real LLM would use.

Output: JSON on stdout with pass/fail + hit-rate parity info.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import PromptSpec, build_prompt, generate_stream  # noqa: E402
from reference_cache import ReferenceCache  # noqa: E402

from bcr_cache import SGLangBCRCache  # noqa: E402


@dataclass
class Summary:
    n_requests: int = 0
    n_ops: int = 0
    n_divergences: int = 0
    first_divergence: dict | None = None
    bcr_total_hits_tokens: int = 0
    bcr_total_request_tokens: int = 0
    ref_total_hits_tokens: int = 0
    stats_snapshots: List[dict] = field(default_factory=list)

    def hit_rate(self, which: str) -> float:
        n = self.bcr_total_request_tokens
        if n == 0:
            return 0.0
        t = self.bcr_total_hits_tokens if which == "bcr" else self.ref_total_hits_tokens
        return t / n


def token_ids_for(tokenizer, prompt: str) -> List[int]:
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def process_request(
    tokens: List[int],
    block_size: int,
    bcr: SGLangBCRCache,
    ref: ReferenceCache,
    next_block_id: int,
    summary: Summary,
    op_log: List[str],
) -> Tuple[int, int]:
    """Run one request through both caches, asserting equivalence at
    every step. Returns (bcr_matched_len, ref_matched_len)."""
    # 1. Lookup.
    bcr_len, bcr_vals = bcr.match_prefix(tokens)
    ref_len, ref_vals = ref.match_prefix(tokens)
    summary.n_ops += 1
    if (bcr_len, bcr_vals) != (ref_len, ref_vals):
        summary.n_divergences += 1
        if summary.first_divergence is None:
            summary.first_divergence = {
                "op": "match_prefix",
                "tokens_head": tokens[:16],
                "bcr": [bcr_len, bcr_vals],
                "ref": [ref_len, ref_vals],
            }

    summary.bcr_total_request_tokens += (len(tokens) // block_size) * block_size
    summary.bcr_total_hits_tokens += bcr_len
    summary.ref_total_hits_tokens += ref_len

    # 2. Insert blocks beyond the matched prefix (simulating KV allocation
    # for the uncached suffix). We use fresh block IDs for each new block.
    complete_blocks = len(tokens) // block_size
    to_assign = max(0, complete_blocks - bcr_len // block_size)
    new_values = list(range(next_block_id, next_block_id + to_assign))
    next_block_id += to_assign

    if to_assign > 0:
        # Insert the FULL prefix up through the newly-allocated blocks so
        # the path is materialized. The cached blocks already have values;
        # reinserting them with the same value is a no-op (value match).
        full_values_up_to_matched = list(bcr_vals)  # already cached
        full_values = full_values_up_to_matched + new_values
        n_inserted_bcr = bcr.insert(tokens[: complete_blocks * block_size], full_values)
        n_inserted_ref = ref.insert(tokens[: complete_blocks * block_size], full_values)
        summary.n_ops += 1
        if n_inserted_bcr != n_inserted_ref:
            summary.n_divergences += 1
            if summary.first_divergence is None:
                summary.first_divergence = {
                    "op": "insert",
                    "tokens_head": tokens[:16],
                    "bcr": n_inserted_bcr,
                    "ref": n_inserted_ref,
                }
        op_log.append(f"insert +{to_assign} blocks (match={bcr_len // block_size})")

    # 3. Release the request's refcounts (simulating "request complete").
    # We release only the newly-allocated blocks; matched-and-reused ones
    # stay at higher refcount because they're in use by other requests
    # or will be hit again soon.
    bcr.release(new_values)
    ref.release(new_values)

    return bcr_len, ref_len, next_block_id


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", default=os.path.expanduser("~/models/Qwen2.5-7B-Instruct"))
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--n-requests", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0xBC2E)
    ap.add_argument("--output", default="-")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    bcr = SGLangBCRCache(block_size=args.block_size)
    ref = ReferenceCache(block_size=args.block_size)

    summary = Summary()
    stream = generate_stream(args.n_requests, seed=args.seed)
    next_block_id = 1
    op_log: List[str] = []

    # Every 50 requests, also run a full evict pass on a handful of blocks
    # to exercise eviction paths under real prefix topology.
    evict_cadence = 50
    evict_sample = 3

    import random
    rng = random.Random(args.seed)
    allocated_values: List[int] = []

    for i, spec in enumerate(stream):
        prompt = build_prompt(spec)
        tokens = token_ids_for(tokenizer, prompt)
        bcr_matched, ref_matched, next_block_id = process_request(
            tokens, args.block_size, bcr, ref, next_block_id, summary, op_log
        )
        # Track allocated values for later eviction (approximate — we
        # recompute newly-assigned range inside process_request so we keep
        # the count via diffs).
        allocated_values = list(range(1, next_block_id))

        if (i + 1) % evict_cadence == 0 and allocated_values:
            # Evict a few random free blocks.
            sample = rng.sample(
                allocated_values,
                min(evict_sample, len(allocated_values)),
            )
            for v in sample:
                if bcr.refcount(v) == 0 and ref.refcount(v) == 0:
                    b_ok = bcr.evict(v)
                    r_ok = ref.evict(v)
                    if b_ok != r_ok:
                        summary.n_divergences += 1
                        if summary.first_divergence is None:
                            summary.first_divergence = {
                                "op": "evict",
                                "value": v,
                                "bcr": b_ok,
                                "ref": r_ok,
                            }

        if (i + 1) % 50 == 0:
            bcr.assert_invariants()
            snap = bcr.stats()
            summary.stats_snapshots.append(
                {
                    "i": i + 1,
                    "state_count": snap.state_count,
                    "live_state_count": snap.live_state_count,
                    "free_state_count": snap.free_state_count,
                    "state_liveness": snap.state_liveness,
                    "active_edge_count": snap.active_edge_count,
                    "edge_count": snap.edge_count,
                }
            )

    summary.n_requests = args.n_requests
    elapsed = time.time() - t0

    final_stats = bcr.stats()
    out = {
        "model_path": args.model_path,
        "block_size": args.block_size,
        "n_requests": summary.n_requests,
        "n_ops": summary.n_ops,
        "n_divergences": summary.n_divergences,
        "first_divergence": summary.first_divergence,
        "hit_rate_bcr": summary.hit_rate("bcr"),
        "hit_rate_ref": summary.hit_rate("ref"),
        "elapsed_sec": elapsed,
        "final_stats": {
            "state_count": final_stats.state_count,
            "live_state_count": final_stats.live_state_count,
            "free_state_count": final_stats.free_state_count,
            "state_liveness": final_stats.state_liveness,
            "active_edge_count": final_stats.active_edge_count,
        },
        "stats_snapshots": summary.stats_snapshots,
        "pass": summary.n_divergences == 0,
    }
    text = json.dumps(out, indent=2)
    if args.output == "-":
        print(text)
    else:
        with open(args.output, "w") as f:
            f.write(text)
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
