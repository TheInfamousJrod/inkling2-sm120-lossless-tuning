#!/usr/bin/env bash
# Production launch script for thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2
# on 1x NVIDIA GeForce RTX 5090 (32 GB GDDR7, SM120 Blackwell) with 204,800 lossless BF16 KV.
#
# Prerequisites:
#   1. vLLM 0.34.1rc1+ with FlashInfer sm120f JIT cache
#   2. DFlash2 fixes (inkling2-dflash2-vllm/apply_dflash2_patches.py) + VLLM_SCONV_TAIL=1
#   3. SM120 Turbo overlay (python3 apply_sm120_turbo.py --vllm-dir "$OVERLAY/vllm")
set -euo pipefail

OVERLAY="${OVERLAY:?Set OVERLAY to the parent directory containing your patched vllm/ package}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8010}"
MAX_LEN="${MAX_LEN:-204800}"

export PYTHONPATH="$OVERLAY:${PYTHONPATH:-}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export FLASHINFER_DISABLE_VERSION_CHECK=1

# Lossless SM120 optimizations (target model weights and target lm_head remain 100% untouched)
export VLLM_SCONV_TAIL=1
export VLLM_SM120_DFLASH_LM_HEAD=nvfp4
export VLLM_SM120_DFLASH_BODY=fp8
export VLLM_SM120_MXFP8_NATIVE=1

exec python -m vllm.entrypoints.openai.api_server \
  --model thinkingmachines/Inkling-2-Mini \
  --served-model-name inkling-2-mini \
  --host "$HOST" --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 16 \
  --block-size 32 \
  --gpu-memory-utilization 0.985 \
  --enable-prefix-caching \
  --compilation-config.mode=0 \
  --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --compilation-config.max_cudagraph_capture_size=96 \
  --disable-flashinfer-autotune \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7}'
