#!/usr/bin/env bash
# Real LLM serving benchmarks: SGLang RadixCache + vLLM prefix cache.
#
# For each engine × prefix-cache-setting combination, we:
#   1. Boot the engine's OpenAI server with Qwen2.5-7B
#   2. Run sglang.bench_serving as the client (works against sglang AND vllm)
#   3. Sample server RSS every 10s during the run — detects cache leaks
#   4. Kill the engine cleanly
#
# Four runs total:
#   sglang_on  — SGLang + RadixCache (production default)
#   sglang_off — SGLang + RadixCache disabled
#   vllm_on    — vLLM + automatic prefix caching (production default)
#   vllm_off   — vLLM without prefix caching
#
# Metrics captured (per run):
#   * Request throughput (req/s), token throughput (output tok/s)
#   * TTFT p50 / p99 (ms)
#   * End-to-end latency p50 / p99 (ms)
#   * Cache hit rate (where engine reports it)
#   * Server RSS time series
set -eo pipefail

MODEL="${HOME}/models/Qwen2.5-7B-Instruct"
OUT="${HOME}/bcr-memory-2/experiments/results/serving"
NUM_PROMPTS=${NUM_PROMPTS:-500}
REQUEST_RATE=${REQUEST_RATE:-8}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-4096}
SEED=1234
mkdir -p "${OUT}"

wait_server() {
  local url="$1"
  for i in $(seq 1 120); do
    if curl -sf -o /dev/null "${url}"; then
      echo "server up at ${url} (waited ${i}s)"
      return 0
    fi
    sleep 2
  done
  echo "server FAILED to come up at ${url} after 240s"
  return 1
}

sample_rss() {
  # pid out_file interval_sec total_sec
  local pid="$1"; local f="$2"; local int="$3"; local total="$4"
  local t0=$(date +%s)
  echo "t_sec,rss_mb" > "$f"
  while kill -0 "$pid" 2>/dev/null; do
    local now=$(date +%s)
    local dt=$((now - t0))
    [ "$dt" -ge "$total" ] && break
    local rss
    rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d " ")
    if [ -n "$rss" ]; then
      echo "$dt,$(echo "scale=1; $rss/1024" | bc)" >> "$f"
    fi
    sleep "$int"
  done
}

kill_server() {
  local pid="$1"
  kill -INT "$pid" 2>/dev/null || true
  for i in $(seq 1 45); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 1
  done
  kill -9 "$pid" 2>/dev/null || true
  # Also kill child processes (vLLM spawns them)
  pkill -9 -P "$pid" 2>/dev/null || true
}

run_bench() {
  # Args: engine(sglang|vllm), tag, server_base_url, backend_for_bench
  local engine="$1"; local tag="$2"; local url="$3"; local backend="$4"
  local result_file="${OUT}/${engine}_${tag}.json"
  local bench_log="${OUT}/${engine}_${tag}_bench.log"
  source "${HOME}/sglangenv/bin/activate"
  python3 -m sglang.bench_serving \
    --backend "${backend}" \
    --base-url "${url}" \
    --dataset-name sharegpt \
    --num-prompts "${NUM_PROMPTS}" \
    --request-rate "${REQUEST_RATE}" \
    --seed "${SEED}" \
    --output-file "${result_file}" \
    --tokenizer "${MODEL}" \
    > "${bench_log}" 2>&1
  deactivate
}

run_sglang() {
  local tag="$1"
  local extra_flags="$2"
  local port=30000
  local rss_file="${OUT}/sglang_${tag}_rss.csv"
  local server_log="${OUT}/sglang_${tag}_server.log"
  echo "--- sglang ${tag} ---"
  source "${HOME}/sglangenv/bin/activate"
  python3 -m sglang.launch_server \
    --model-path "${MODEL}" \
    --port ${port} \
    --host 127.0.0.1 \
    --mem-fraction-static 0.85 \
    --dtype float16 \
    --chunked-prefill-size 8192 \
    ${extra_flags} \
    > "${server_log}" 2>&1 &
  local server_pid=$!
  deactivate
  echo "sglang(${tag}) pid=${server_pid}"
  sample_rss "${server_pid}" "${rss_file}" 10 3600 &
  local sampler_pid=$!
  trap "kill_server ${server_pid}; kill ${sampler_pid} 2>/dev/null; wait 2>/dev/null" EXIT

  if wait_server "http://127.0.0.1:${port}/v1/models"; then
    run_bench sglang "${tag}" "http://127.0.0.1:${port}" sglang || echo "bench failed for sglang_${tag}"
  fi
  kill_server "${server_pid}"
  kill "${sampler_pid}" 2>/dev/null || true
  wait 2>/dev/null || true
  trap - EXIT
  sleep 5  # let GPU memory drain
}

run_vllm() {
  local tag="$1"
  local extra_flags="$2"
  local port=8000
  local rss_file="${OUT}/vllm_${tag}_rss.csv"
  local server_log="${OUT}/vllm_${tag}_server.log"
  echo "--- vllm ${tag} ---"
  source "${HOME}/bcrenv/bin/activate"
  python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --port ${port} \
    --host 127.0.0.1 \
    --max-model-len ${MAX_MODEL_LEN} \
    --gpu-memory-utilization 0.85 \
    --dtype float16 \
    --no-enable-log-requests \
    ${extra_flags} \
    > "${server_log}" 2>&1 &
  local server_pid=$!
  deactivate
  echo "vllm(${tag}) pid=${server_pid}"
  sample_rss "${server_pid}" "${rss_file}" 10 3600 &
  local sampler_pid=$!
  trap "kill_server ${server_pid}; kill ${sampler_pid} 2>/dev/null; wait 2>/dev/null" EXIT

  if wait_server "http://127.0.0.1:${port}/v1/models"; then
    run_bench vllm "${tag}" "http://127.0.0.1:${port}" vllm || echo "bench failed for vllm_${tag}"
  fi
  kill_server "${server_pid}"
  kill "${sampler_pid}" 2>/dev/null || true
  wait 2>/dev/null || true
  trap - EXIT
  sleep 5
}

echo "=== 1/4 SGLang + RadixCache ON ==="
run_sglang on ""

echo "=== 2/4 SGLang + RadixCache OFF ==="
run_sglang off "--disable-radix-cache"

echo "=== 3/4 vLLM + prefix cache ON ==="
run_vllm on "--enable-prefix-caching"

echo "=== 4/4 vLLM + prefix cache OFF ==="
run_vllm off "--no-enable-prefix-caching"

echo "=== all runs complete ==="
ls -la "${OUT}"
