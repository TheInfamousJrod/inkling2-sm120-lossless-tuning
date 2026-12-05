# Inkling-2-Mini SM120 Blackwell Wave 2 Tuning & Launch Recipe (1x RTX 5090 32 GB)

Reproducible bare-metal serving recipe upgrading 1x RTX 5090 (32 GB SM120) `Inkling-2-Mini` from `200K` BF16 KV / `514.5 R1` / `467.1 C1` to two verified Wave 2 champions:

1. **Champion B (`jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV`, Full 1M Context + Vision + DFlash2 `k=7`):** `1,163,352` NVFP4 KV tokens (`1.11x` @ 1M), `7.82 ms/step` sustained median, **568.5 tok/s** APPROVED LocalMaxxing `reasoning-v1` (`572.6` shootout), **498.0 tok/s** APPROVED `code-v1` (`566.5` shootout), **2,152.1 tok/s** `c=12`, **571.3 tok/s** SPEED-Bench `1k c4`, **19,003 tok/s** 10K prefill, **81/81 (100%)** cold + warm recall through `1,008K` (`306.4 tok/s` decode @ 1M), **79.56% MMLU-1140** (`907/1140`), **97.5% GSM8K-200**, **88.41% HumanEval+** (`145/164`), `52 C` max (`<= 575 W`).
2. **Champion A (Untouched Official `thinkingmachines/Inkling-2-Mini`, `321K` Lossless BF16 KV + Vision + DFlash2 `k=7`):** `321,198` unquantized BF16 KV tokens (`1.23x` @ 256K, `+56.4%` over prior `205,422`), `8.04 ms/step` sustained (`613.3` median / `700.2` peak), **549.3 tok/s** APPROVED LocalMaxxing `reasoning-v1` (`+34.8` over prior `514.5`), **72/72 (100%)** cold + warm recall through `240K`, **79.21% MMLU-1140** (`903/1140`), **89.02% HumanEval+** (`146/164`), `54 C` max.
   - The exact same untouched official weights also fit **full 1M context (`1,055,806` KV tokens, `1.01x` @ 1M) with Vision + DFlash2** when `INKLING_SM120_NVFP4_KV=1` is toggled ON.

---

## 1. Wave 2 SM120 Overlay Architecture (`overlay_sm120_wave2`)

Built cleanly on top of `vLLM 0.34.1rc1` (`torch 2.14 cu130`, `triton 3.8`, `flashinfer 0.7.6`) by combining 5 complementary layers:

1. **CIRU Blackwell v3 SM120 Kernels (`jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV`):**
   - Online per-row FP8 dense attention across all 48 logical layers (`INKLING_SM120_FP8_ATTN=1`, `-644 MB`, `-0.50 ms/step`).
   - Per-row INT8 W8A16 `lm_head` (`INKLING_SM120_INT8_LM_HEAD=1`, `-463 MB`, `-0.25 ms/step`, or leave `0` for lossless BF16 target `lm_head`).
   - SM120 NVFP4 KV cache (`INKLING_SM120_NVFP4_KV=1` over `--kv-cache-dtype fp8`, `56.25%` of FP8 bytes including sibling `1/8` E4M3 scale buffer, zero hybrid block-alignment bloat).
   - SM120 fused `loop_sm120`, 3-stage PDL split-K `gemv`, native MXFP8 + tuned NVFP4 `moe_sm120`, SM120 Triton KV write (`flash_attn.py`), and `PAD_SLOT_ID` prefill skip (`dflash/speculator.py`).
2. **Bit-Exact THP UVA Host Offload (`-1,133 MB` VRAM, Zero Math Change):**
   - `VLLM_UVA_EMBED_TOKENS=1`: offloads `inkling2.embed_tokens.weight` (`883.4 MiB` BF16) to 2 MB THP pinned host RAM via CUDA UVA zero-copy (`_allocate_huge_page_storage` + `get_accelerator_view_from_cpu_tensor`).
   - `VLLM_UVA_DFLASH2_SELECTOR=1`: offloads `dflash2.predecessor_codebook` (`98.2 MiB`) and `successor_codebook` (`98.2 MiB`) to THP UVA host RAM.
   - Reclaiming `1.13 GB` is what unlocks **full 1M context WITH both Vision AND DFlash2 `k=7`** on a single 32 GB GPU (standard CIRU 1M had to disable both Vision and DFlash2) AND expands untouched official BF16 KV from `205K` to `321K`.
3. **FlashInfer `batched_topk` + BF16 Post-TopK Softcap (`VLLM_SM120_FI_TOPK=1`):**
   - Upgrades CIRU's `qwen3_dflash2.py` `compute_candidates` from FP32 full-vocab logits + full-vocab `tanh` + `torch.topk` (`35 us`) to BF16 logits (2x smaller write) -> `flashinfer.top_k` (`13 us`) -> monotonic scale + `softcap * tanh` applied only to the 16 winning candidates.
4. **Upstream `vllm#70473` Correctness Fix + NVFP4 KV Short-Conv Alignment:**
   - Adds `same_step_hits=False` deferral to `SlidingWindowManager` and `InklingConvState` (`vllm/models/inkling/nvidia/sconv_swa_attn.py`), fixing silent concurrent prefix-cache divergence on short-conv states.
   - Fixes `VLLM_SCONV_TAIL=1` `hit_alignment_tokens` multiplier (`block_size * 4` when `INKLING_SM120_NVFP4_KV=1`) so tail eviction works cleanly at 1M NVFP4 KV.
5. **Ablation Findings:**
   - Leave `INKLING_SM120_NVFP4_SPLITK=0`: enabling `NVFP4_SPLITK=1` slightly helped isolated `c=1` step time (`8.04 ms`) but triggered intermittent Triton JIT stalls during `SPEED-Bench` batching (`1k c4` dropped `571.3 -> 421.5`).
   - Water-cooled RTX 5090 OC (`+300 MHz` core / `+5500` mem, `16,551 MHz` GDDR7, `<= 575 W` cap) ran 858s of 1M + SPEED-Bench + MMLU + GSM8K soak at `52 C` max with `1.34-1.91 st/s` sustained decode spread.

---

## 2. Launch Command: Champion B (CIRU Blackwell v3, 1M NVFP4 KV + Vision + DFlash2)

```bash
export PYTHONPATH="/path/to/overlay_sm120_wave2"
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
export INKLING_SM120_NVFP4_KV=1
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

python -m vllm.entrypoints.openai.api_server \
  --model jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV \
  --served-model-name jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV \
  --host 127.0.0.1 --port 8014 \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 1048576 --max-num-batched-tokens 2048 --max-num-seqs 16 \
  --kv-cache-dtype fp8 --kv-cache-memory-bytes 10800000000 --gpu-memory-utilization 0.88 \
  --disable-extensible-kv-cache --enable-prefix-caching --async-scheduling \
  --limit-mm-per-prompt '{"image": 2, "video": 0}' \
  --compilation-config.mode=0 --compilation-config.cudagraph_mode=FULL_DECODE_ONLY \
  --compilation-config.max_cudagraph_capture_size=128 --disable-flashinfer-autotune \
  --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
  --speculative-config '{"method":"dflash","model":"incoai/Inkling-2-Mini-DFlash2","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}'
```

---

## 3. Launch Command: Champion A (Untouched Official `thinkingmachines/Inkling-2-Mini`, `321K` Lossless BF16 KV + Vision)

Change only:
- `--model thinkingmachines/Inkling-2-Mini --served-model-name thinkingmachines/Inkling-2-Mini`
- `export INKLING_SM120_NVFP4_KV=0`
- Remove `--kv-cache-dtype fp8 --kv-cache-memory-bytes 10800000000` and use `--max-model-len 262144 --block-size 32 --gpu-memory-utilization 0.96`
- Optional lossless BF16 target `lm_head` (`301,551` BF16 KV tokens, NLL `0.8924` / `97.24%` top-1): set `INKLING_SM120_INT8_LM_HEAD=0`, `VLLM_SM120_TURBO_DFLASH=1`, `VLLM_SM120_DFLASH_BODY=none`, `VLLM_SM120_DFLASH_LM_HEAD=fp8`.
- Optional 1M on untouched official weights (`1,055,806` NVFP4 KV tokens, `1.01x` @ 1M + Vision + DFlash2): keep `INKLING_SM120_NVFP4_KV=1` with `--kv-cache-memory-bytes 9800000000`.
