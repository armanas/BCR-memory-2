#!/usr/bin/env bash
# Runs all three experiments back to back on the current VM.
set -euxo pipefail

EXPDIR="$(cd "$(dirname "$0")" && pwd)"
OUTDIR="${EXPDIR}/results"
mkdir -p "${OUTDIR}"

source ~/bcrenv/bin/activate

cd "${EXPDIR}"

echo "=== Exp 1: correctness parity ==="
python3 exp1_correctness_parity.py \
    --n-requests 400 \
    --output "${OUTDIR}/exp1_correctness_parity.json"

echo "=== Exp 2: soak (30 min) ==="
python3 exp2_soak.py \
    --duration-sec 1800 \
    --sample-interval-sec 15 \
    --output "${OUTDIR}/exp2_soak.json"

echo "=== Exp 3: throughput ==="
python3 exp3_throughput.py \
    --n-requests 2000 \
    --output "${OUTDIR}/exp3_throughput.json"

echo "=== All experiments complete. Results in ${OUTDIR} ==="
ls -la "${OUTDIR}"
