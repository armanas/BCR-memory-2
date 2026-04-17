"""Side-by-side churn benchmark for v1 vs v2.

This script makes the correctness fix *visible*: it runs the same
insert/evict workload against v1's ``bcr_cache.BCRCache`` (loaded from the
v1 wheel) and v2's ``bcr_cache.BCRCache`` (loaded from this package), and
prints the growth of the state vector under sustained churn.

In v1, ``state_count`` grows linearly with the number of cycles because
``evict`` only tombstones the value field and never reclaims the state
slot. In v2, ``state_count`` stays bounded near the working-set size,
with everything else on the free list.

Usage::

    # Build + install v2.
    cd ../../BCR-memory-2/bcr_cache && maturin build --release && \
        pip install --force-reinstall target/wheels/bcr_cache-*.whl
    python scripts/compare_v1_v2.py

The script deliberately imports v2 via the installed package, so if you
want a v1 comparison you must provide a second wheel via ``--v1-wheel``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def _load_module_from_wheel(wheel_path: Path, alias: str) -> Any:
    """Unpack a wheel into a temp dir and load its ``bcr_cache`` module."""
    import tempfile
    import zipfile

    tmp = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(wheel_path) as z:
        z.extractall(tmp)
    # The .so for v1 sits at top-level; for v2 it's inside python/bcr_cache/.
    # Try both.
    candidates = list(tmp.rglob("_native*.so")) + list(tmp.rglob("bcr_cache*.so"))
    if not candidates:
        raise RuntimeError(f"no .so in {wheel_path}")

    # Find the init.py (v2) or the .so itself (v1) and import it as `alias`.
    init_py = next(iter(tmp.rglob("bcr_cache/__init__.py")), None)
    if init_py is not None:
        spec = importlib.util.spec_from_file_location(
            alias, init_py, submodule_search_locations=[str(init_py.parent)]
        )
    else:
        # v1 case: the .so is the module itself.
        so = candidates[0]
        spec = importlib.util.spec_from_file_location(alias, so)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot spec {wheel_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Measurement:
    label: str
    cycles: int
    state_count: int
    live_state_count: int | None
    notes: str = ""


def run_churn(cache_factory: Callable[[], Any], cycles: int, block_size: int = 4) -> Measurement:
    rng = random.Random(0xC0FFEE)
    cache = cache_factory()
    label = type(cache).__module__ + "." + type(cache).__name__
    for i in range(cycles):
        block = [rng.randint(0, 1 << 31) for _ in range(block_size)]
        cache.insert(block, [i])
        cache.evict(i)

    state_count = int(cache.state_count()) if hasattr(cache, "state_count") else -1
    live = int(cache.live_state_count()) if hasattr(cache, "live_state_count") else None
    return Measurement(label=label, cycles=cycles, state_count=state_count, live_state_count=live)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--v1-wheel",
        type=Path,
        default=None,
        help="Path to v1 wheel (bcr_cache-0.2.0-*.whl). If omitted, only v2 runs.",
    )
    ap.add_argument("--cycles", type=int, default=10_000)
    args = ap.parse_args()

    results = []

    # v2 — always from the installed package.
    import bcr_cache as v2

    def make_v2():
        # We want the raw native type so we're comparing apples to apples.
        return v2._native.BCRCache(4, True)

    results.append(run_churn(make_v2, args.cycles))

    # v1 — optional.
    if args.v1_wheel is not None:
        v1 = _load_module_from_wheel(args.v1_wheel, alias="bcr_cache_v1")
        # v1 wheel exports the class at the package root.
        BCRCacheV1 = getattr(v1, "BCRCache", None) or getattr(
            getattr(v1, "_native", v1), "BCRCache"
        )

        def make_v1():
            try:
                return BCRCacheV1(4, True)
            except TypeError:
                return BCRCacheV1(4)

        results.append(run_churn(make_v1, args.cycles))

    print(f"\n{'Version':<40}  {'Cycles':>8}  {'state_count':>12}  {'live':>6}  Notes")
    print("-" * 88)
    for r in results:
        live_s = "n/a" if r.live_state_count is None else str(r.live_state_count)
        notes = "BUG: states grew" if r.state_count > r.cycles * 0.9 else ""
        print(
            f"{r.label:<40}  {r.cycles:>8}  {r.state_count:>12}  {live_s:>6}  {notes}"
        )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
