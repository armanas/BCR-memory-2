"""Plot the soak test time series from exp2_soak.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="exp2_soak.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(Path(args.input).read_text())
    samples = data["samples"]
    t = [s["t_sec"] / 60.0 for s in samples]  # minutes

    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)

    axes[0].plot(t, [s["rss_mb"] for s in samples], marker="o", linewidth=1)
    axes[0].set_ylabel("RSS (MB)")
    axes[0].set_title(
        f"BCR-memory-2 soak — requests={data['n_requests']}  "
        f"verdict={'PASS' if data['verdict']['pass'] else 'FAIL'}"
    )
    axes[0].grid(alpha=0.3)

    axes[1].plot(t, [s["live_state_count"] for s in samples], label="live", linewidth=1)
    axes[1].plot(t, [s["state_count"] for s in samples], label="total", linewidth=1)
    axes[1].plot(t, [s["free_state_count"] for s in samples], label="free", linewidth=1)
    axes[1].set_ylabel("state slots")
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t, [s["state_liveness"] for s in samples], color="tab:green", linewidth=1)
    axes[2].set_ylabel("state liveness (live/total)")
    axes[2].set_xlabel("time (min)")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
