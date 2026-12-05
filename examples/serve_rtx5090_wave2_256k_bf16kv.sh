#!/usr/bin/env bash
# Wave 2 SM120 Champion A: 1x RTX 5090 (32 GB, <= 575 W)
# Untouched official thinkingmachines/Inkling-2-Mini + SM120 Wave 2 UVA+FP8 overlay
# 321,198 unquantized BF16 KV tokens (1.23x @ 256K, +56.4% vs 205K) + Vision + DFlash2 k=7
# Verified: 549.3 LMX R1 (sustained 8.04 ms/step, 613.3 median / 700.2 peak), 72/72 (100%) 240K recall,
#           79.21% MMLU-1140, 89.02% HumanEval+, 96.0% GSM8K-200, 54 C max
# Note: Set INKLING_SM120_NVFP4_KV=1 + --kv-cache-dtype fp8 --kv-cache-memory-bytes 9800000000 --max-model-len 1048576
#       to fit 1,055,806 NVFP4 KV tokens (1.01x @ 1M) + Vision + DFlash2 on the exact same untouched official weights.
set -euo pipefail

VENV="${VENV:-/path/to/inkling-wave2/.venv-vllm}"
OVERLAY="${OVERLAY:-/path/to/overlay_sm120_wave2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8014}"

export PYTHONPATH="$OVERLAY"
export FLASHINFER_CUDA_ARCH_LIST="12.0f"
export TORCH_CUDA_ARCH_LIST="12.0"
export FLASHINFER_DISABLE_VERSION_CHECK=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_READY_TIMEOUT_S=900
export VLLM_NO_USAGE_STATS=1
export VLLM_USE_RUST_FRONTEND=1

export INKLING_SM120_FP8_ATTN=1
export INKLING_SM120_INT8_LM_HEAD=1
export INKLING_SM120_NVFP4_KV=0
export INKLING_SM120_DFLASH2_INT8=1
export INKLING_SM120_LOOP_BLEND=1
export INKLING_SM120_SPLITK_GEMV=1
export INKLING_SM120_NATIVE_MXFP8=1
export INKLING_SM120_TUNED_NVFP4=1
export INKLING_SM120_NVFP4_SPLITK=0
export VLLM_SCONV_TAIL=1
export VLLM_UVA_EMBED_TOKENS=1
export VLLM_UVA_DFLASH2_SELECTOR=1
export VLLM_SM120_FI_TOPK=1

exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
  --model thinkingmachines/Inkling-2-Mini \
  --served-model-name thinkingmachines/Inkling-2-Mini \
  --host "$HOST" --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 262144 --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --block-size 32 --gpu-memory-utilization 0.96 \
  --disable-extensible-kv-cache --enable-prefix-caching --async-scheduling \
  --limit-mm-per-prompt '{"image": 2, "video": 0}' \
  --compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --compilation-config.max_cudagraph_capture_size=128 --disable-flashinfer-autotune \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --speculative-config '{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7}'
