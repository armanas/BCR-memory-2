# experiments/

All empirical evidence behind TECHNICAL_NOTE.md. Each experiment is a single
Python script with a single JSON output. Every run is reproducible from a
fresh clone.

## Contents

| File | Purpose | Runtime |
|---|---|---|
| `prompts.py` | Shared synthetic chat corpus with controlled prefix reuse | — |
| `reference_cache.py` | Pure-Python trivially-correct prefix cache for differential testing | — |
| `exp1_correctness_parity.py` | Drive BCR-memory-2 and the reference cache through 400 real Qwen-tokenized multi-turn prompts; assert identical output on every cache op | ~30 s |
| `exp2_soak.py` | 30-minute sustained cache-bookkeeping workload with 15 s RSS + state-count sampling | 30 min |
| `exp3_throughput.py` | Microbench BCR-memory-2 vs. the Python-dict reference on 2000 requests | ~1 s |
| `plot_soak.py` | Generate the RSS/state-liveness time-series plot from `exp2.json` | ~1 s |
| `serving_bench.sh` | GCP/L4 real-LLM harness: launch SGLang (+/- `RadixCache`) and vLLM (+/- prefix cache), run `sglang.bench_serving` against each | ~15 min per run |

## Local reproduction (CPU, tokenizer only)

```bash
pip install transformers psutil matplotlib

python exp1_correctness_parity.py --n-requests 400 --output results/exp1.json
python exp2_soak.py --duration-sec 1800 --sample-interval-sec 15 \
                    --output results/exp2.json
python plot_soak.py --input results/exp2.json --out results/exp2_soak.png
python exp3_throughput.py --n-requests 2000 --output results/exp3.json
```

The scripts default to `--model-path ~/models/Qwen2.5-7B-Instruct` because we
need the Qwen tokenizer to get realistic token streams. To use a different
tokenizer, pass `--model-path /path/to/any/hf/model/dir`. The model weights
are not loaded — only the tokenizer.

## GPU reproduction (real LLM serving, GCP/L4)

```bash
# 1. Provision an L4 VM (spot ~$0.30/hr).
gcloud compute instances create bcr-bench \
  --zone=us-east1-c \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB --boot-disk-type=pd-balanced \
  --provisioning-model=SPOT --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --metadata=install-nvidia-driver=True --scopes=cloud-platform

# 2. SSH in, set up two virtualenvs (sglang and vllm have conflicting torch
#    pins; keep them separated):
#      ~/sglangenv: sglang[all] + torch 2.9
#      ~/bcrenv:    vllm + torch 2.10
#    Both need bcr_cache installed from this repo.

# 3. Download Qwen2.5-7B-Instruct into ~/models (needs an HF token for
#    non-public models; Qwen is public).

# 4. Run:
bash serving_bench.sh
```

The script writes `sglang_{on,off}.json`, `vllm_{on,off}.json`, and their
corresponding `*_rss.csv` time series under `results/serving/`.

## What each experiment tells you

### Exp 1 — correctness parity

If `n_divergences > 0` in `exp1.json`, BCR-memory-2 disagrees with the
reference cache somewhere. This is how we catch silent mispredictions that
unit tests might not cover because they use synthetic tokens.

### Exp 2 — soak test

The test the v1 implementation would fail. If `verdict.pass == true` and
`verdict.rss_growth_ratio` is close to 1.0, the state-slot reclamation is
working. The `exp2_soak.png` plot shows state count saturating (the
healthy behaviour); v1 would show a linearly-growing curve.

### Exp 3 — microbench

Prefix-cache ops have very small absolute runtimes, so these numbers are
useful only in relative terms. BCR-memory-2 should be at worst 2× a Python
dict on `match_prefix` and `insert`.

### `serving_bench.sh` + the real-LLM runs

These are the state-of-the-art comparison. They do not involve
BCR-memory-2 directly — SGLang and vLLM each use their own prefix cache.
The runs establish:

1. The baseline a BCR-memory-2 integration would need to match.
2. Whether production engines leak under sustained load (the soak RSS
   trajectory in `gsp_soak10_rss.csv`).

## Raw results

Every JSON and CSV produced by the runs described in TECHNICAL_NOTE.md is
checked in under `results/`. Regenerate by running the scripts above.
