# SPDX-License-Identifier: Apache-2.0
"""Native SM120 Blackwell Triton FP8/NVFP4 acceleration for DFlash2 draft models.

Target model weights and target lm_head remain 100% untouched.
Controlled via environment variables:
  VLLM_SM120_DFLASH_LM_HEAD = nvfp4 | fp8 | off (default: off)
  VLLM_SM120_DFLASH_BODY    = fp8 | nvfp4 | ll_bf16 | off (default: off)
"""

from __future__ import annotations

import functools
import os
import torch
from torch import nn

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import current_stream
from vllm.models.inkling2.nvidia.ops.nvfp4 import (
    _block_error,
    _block_scales,
    _pack_roundtrip,
)
from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
    sm12x_bf16_ll_gemm,
    use_sm12x_bf16_ll_gemm,
)

_MAX_TILES = 4096


@functools.cache
def _fp8_counter(stream: int) -> torch.Tensor:
    return torch.zeros(_MAX_TILES, dtype=torch.int32, device="cuda")


@triton.jit
def _quantize_nvfp4_rows_kernel(
    X, OutFP4, OutScale, RowScale, M, K: tl.constexpr, GROUPS: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    if row >= M:
        return
    amax = 0.0
    for off in tl.static_range(0, K, 1024):
        idx = off + tl.arange(0, 1024)
        vals = tl.load(X + row.to(tl.int64) * K + idx, idx < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
    decoder_scale = tl.where(amax > 0.0, amax * (1.0 / 1536.0), 1.0)
    encoder_scale = tl.where(amax > 0.0, 1536.0 / amax, 1.0)
    tl.store(RowScale + row, decoder_scale)
    for off in tl.static_range(0, K, 1024):
        g_off = off // 16
        g_ids = g_off + tl.arange(0, 64)
        e_ids = tl.arange(0, 16)
        col = g_ids[:, None] * 16 + e_ids[None, :]
        g_valid = g_ids < GROUPS
        vals = tl.load(
            X + row.to(tl.int64) * K + col, g_valid[:, None], other=0.0
        ).to(tl.float32)
        bmax = tl.max(tl.abs(vals), axis=1)
        s6, s4, inv6, inv4 = _block_scales(bmax, encoder_scale, decoder_scale)
        v2 = tl.reshape(vals, (64, 8, 2))
        p6, r6 = _pack_roundtrip(v2 * inv6[:, None, None])
        p4, r4 = _pack_roundtrip(v2 * inv4[:, None, None])
        err6 = _block_error(
            vals, tl.reshape(r6, (64, 16)) * (s6 * decoder_scale)[:, None]
        )
        err4 = _block_error(
            vals, tl.reshape(r4, (64, 16)) * (s4 * decoder_scale)[:, None]
        )
        use4 = err4 < err6
        packed = tl.where(use4[:, None], p4, p6)
        bscale = tl.where(use4, s4, s6).to(tl.float8e4nv)
        p_col = g_ids[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(
            OutFP4 + row.to(tl.int64) * (K // 2) + p_col, packed, g_valid[:, None]
        )
        tl.store(OutScale + row.to(tl.int64) * GROUPS + g_ids, bscale, g_valid)
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _nvfp4_mm_sm120_kernel(
    X_fp4, X_scale, X_row, W_fp4, W_scale, W_row, Out,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    col_mask = cols < N
    row_mask = rows < M
    acc = tl.zeros((BN, BM), tl.float32)
    for k in range(0, K, BK):
        kp = (k // 2) + tl.arange(0, BK // 2)
        kg = (k // 16) + tl.arange(0, BK // 16)
        w = tl.load(
            W_fp4 + cols[:, None].to(tl.int64) * (K // 2) + kp[None, :],
            col_mask[:, None] & (kp[None, :] < K // 2),
            other=0, eviction_policy="evict_first",
        )
        ws = tl.load(
            W_scale + cols[:, None].to(tl.int64) * (K // 16) + kg[None, :],
            col_mask[:, None] & (kg[None, :] < K // 16),
            other=0.0, eviction_policy="evict_first",
        )
        a = tl.load(
            X_fp4 + rows[None, :].to(tl.int64) * (K // 2) + kp[:, None],
            row_mask[None, :] & (kp[:, None] < K // 2),
            other=0,
        )
        as_ = tl.load(
            X_scale + rows[:, None].to(tl.int64) * (K // 16) + kg[None, :],
            row_mask[:, None] & (kg[None, :] < K // 16),
            other=0.0,
        )
        acc = tl.dot_scaled(w, ws, "e2m1", a, as_, "e2m1", acc)
    wr = tl.load(W_row + cols, col_mask, other=0.0)
    xr = tl.load(X_row + rows, row_mask, other=0.0)
    acc = acc * wr[:, None] * xr[None, :]
    tl.store(
        Out + rows[None, :].to(tl.int64) * N + cols[:, None],
        acc.to(Out.dtype.element_ty),
        row_mask[None, :] & col_mask[:, None],
    )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fp8_mm_fused_splitk_kernel(
    X_bf16, W_fp8, W_scale, Y, P, C,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K_PER_SPLIT: tl.constexpr, SPLIT: tl.constexpr,
):
    """Fused BF16->FP8 per-split dynamic quant + atomic split-K reduction (zero aux launches)."""
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    s = tl.program_id(1)
    rows = tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < N
    k_start = s * K_PER_SPLIT
    k_end = tl.minimum(k_start + K_PER_SPLIT, K)
    amax = tl.zeros((BM,), tl.float32)
    for off in range(0, K_PER_SPLIT, BK):
        kp = k_start + off + tl.arange(0, BK)
        xv = tl.load(
            X_bf16 + rows[:, None].to(tl.int64) * K + kp[None, :],
            row_mask[:, None] & (kp[None, :] < k_end), other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=1))
    x_sc = tl.where(amax > 0.0, amax * (1.0 / 448.0), 1.0)
    x_inv = tl.where(amax > 0.0, 448.0 / amax, 1.0)

    acc = tl.zeros((BM, BN), tl.float32)
    for off in range(0, K_PER_SPLIT, BK):
        kp = k_start + off + tl.arange(0, BK)
        k_mask = kp < k_end
        w = tl.load(
            W_fp8 + cols[None, :].to(tl.int64) * K + kp[:, None],
            col_mask[None, :] & k_mask[:, None], other=0.0, eviction_policy="evict_first",
        )
        xf = tl.load(
            X_bf16 + rows[:, None].to(tl.int64) * K + kp[None, :],
            row_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)
        x = (xf * x_inv[:, None]).to(tl.float8e4nv)
        acc = tl.dot(x, w, acc)
    acc = acc * x_sc[:, None]

    is_last = True
    if SPLIT > 1:
        offs = rows[:, None] * N + cols[None, :]
        mask = row_mask[:, None] & col_mask[None, :]
        tl.store(P + (s * BM * N + offs), acc, mask)
        tl.debug_barrier()
        is_last = tl.atomic_add(C + pid_n, 1, sem="acq_rel", scope="gpu") == SPLIT - 1
        if is_last:
            acc = tl.zeros((BM, BN), tl.float32)
            for i in tl.static_range(SPLIT):
                acc += tl.load(P + (i * BM * N + offs), mask, cache_modifier=".cg")
            tl.atomic_xchg(C + pid_n, 0, sem="relaxed", scope="gpu")
    if is_last:
        ws = tl.load(W_scale + cols, col_mask, other=1.0)
        acc = acc * ws[None, :]
        tl.store(
            Y + rows[:, None].to(tl.int64) * N + cols[None, :],
            acc.to(Y.dtype.element_ty), row_mask[:, None] & col_mask[None, :],
        )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fp8_mm_splitk_sm120_kernel(
    X_fp8, X_scale, W_fp8, W_scale, Out,
    M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    col_mask = cols < N
    row_mask = rows < M
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        kp = k + tl.arange(0, BK)
        k_mask = kp < K
        x = tl.load(
            X_fp8 + rows[:, None].to(tl.int64) * K + kp[None, :],
            row_mask[:, None] & k_mask[None, :], other=0.0,
        )
        w = tl.load(
            W_fp8 + cols[None, :].to(tl.int64) * K + kp[:, None],
            col_mask[None, :] & k_mask[:, None], other=0.0, eviction_policy="evict_first",
        )
        acc = tl.dot(x, w, acc)
    ws = tl.load(W_scale + cols, col_mask, other=1.0)
    xs = tl.load(X_scale + rows, row_mask, other=1.0)
    acc = acc * ws[None, :] * xs[:, None]
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc.to(Out.dtype.element_ty), row_mask[:, None] & col_mask[None, :],
    )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _quantize_fp8_rows_kernel(X, OutFP8, RowScale, M, K: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    if row >= M:
        return
    amax = 0.0
    for off in tl.static_range(0, K, 1024):
        idx = off + tl.arange(0, 1024)
        vals = tl.load(X + row.to(tl.int64) * K + idx, idx < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
    scale = tl.where(amax > 0.0, amax * (1.0 / 448.0), 1.0)
    inv = tl.where(amax > 0.0, 448.0 / amax, 1.0)
    tl.store(RowScale + row, scale)
    for off in tl.static_range(0, K, 1024):
        idx = off + tl.arange(0, 1024)
        mask = idx < K
        vals = tl.load(X + row.to(tl.int64) * K + idx, mask, other=0.0).to(tl.float32)
        q = tl.clamp(vals * inv, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(OutFP8 + row.to(tl.int64) * K + idx, q, mask)
    tl.extra.cuda.gdc_launch_dependents()


def quantize_nvfp4_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = x.shape
    out_fp4 = torch.empty((M, K // 2), dtype=torch.uint8, device=x.device)
    out_sc = torch.empty((M, K // 16), dtype=torch.float8_e4m3fn, device=x.device)
    row_sc = torch.empty((M,), dtype=torch.float32, device=x.device)
    _quantize_nvfp4_rows_kernel[(M,)](
        x.contiguous(), out_fp4, out_sc, row_sc, M, K=K, GROUPS=K // 16, num_warps=4, launch_pdl=True
    )
    return out_fp4, out_sc, row_sc


def quantize_fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    out_fp8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    row_sc = torch.empty((M,), dtype=torch.float32, device=x.device)
    _quantize_fp8_rows_kernel[(M,)](
        x.contiguous(), out_fp8, row_sc, M, K=K, num_warps=4, launch_pdl=True
    )
    return out_fp8, row_sc


def nvfp4_linear_forward(
    x: torch.Tensor, w_fp4: torch.Tensor, w_sc: torch.Tensor, w_row: torch.Tensor,
    out_dtype: torch.dtype, bn: int = 128, bk: int = 256, num_stages: int = 3,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N = w_fp4.shape[0]
    x_fp4, x_sc, x_row = quantize_nvfp4_rows(x2)
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    bm = 16 if M <= 16 else (32 if M <= 32 else 64)
    _nvfp4_mm_sm120_kernel[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
        x_fp4, x_sc, x_row, w_fp4, w_sc, w_row, out,
        M, N=N, K=K, BM=bm, BN=bn, BK=bk,
        num_warps=4, num_stages=num_stages, launch_pdl=True,
    )
    return out.view(*orig_shape[:-1], N)


def fp8_linear_forward(
    x: torch.Tensor, w_fp8: torch.Tensor, w_sc: torch.Tensor, out_dtype: torch.dtype,
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2.shape
    N = w_fp8.shape[0]
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    # Narrow-N low-M (o_proj, down_proj, fc, conv kernel_projection, selector):
    # Fused quant + atomic split-K eliminates 2 auxiliary kernel launches per linear.
    if M <= 16 and N <= 4096 and K >= 1024:
        bn = 64 if N >= 2048 else 32
        bk = 256
        split = 4 if K >= 2048 else 2
        k_tiles = triton.cdiv(K, bk)
        k_per_split = triton.cdiv(k_tiles, split) * bk
        actual_split = triton.cdiv(K, k_per_split)
        n_tiles = triton.cdiv(N, bn)
        partials = (
            torch.empty((actual_split, 16, N), dtype=torch.float32, device=x.device)
            if actual_split > 1 else out
        )
        ctr = _fp8_counter(current_stream().cuda_stream)
        _fp8_mm_fused_splitk_kernel[(n_tiles, actual_split)](
            x2, w_fp8, w_sc, out, partials, ctr,
            M, N=N, K=K, BM=16, BN=bn, BK=bk, K_PER_SPLIT=k_per_split, SPLIT=actual_split,
            num_warps=4, num_stages=3, launch_pdl=True,
        )
        return out.view(*orig_shape[:-1], N)
    # Wide-N (qkv_proj, fused_kv, gate_up, lm_head):
    # Separate row-quant once + split=1 avoids redundant amax passes across 96..1563 CTAs.
    x_fp8, x_sc = quantize_fp8_rows(x2)
    bm = 16 if M <= 16 else (32 if M <= 32 else 64)
    bn = 64 if N <= 16384 else 128
    _fp8_mm_splitk_sm120_kernel[(triton.cdiv(N, bn), triton.cdiv(M, bm))](
        x_fp8, x_sc, w_fp8, w_sc, out,
        M, N=N, K=K, BM=bm, BN=bn, BK=256,
        num_warps=4, num_stages=3, launch_pdl=True,
    )
    return out.view(*orig_shape[:-1], N)


class SM120DFlashLinearWrapper(nn.Module):
    """Drop-in replacement for a vLLM LinearBase or raw weight inside DFlash2 (TP=1)."""

    def __init__(
        self,
        orig_linear: nn.Module | None,
        mode: str,
        *,
        weight_tensor: torch.Tensor | None = None,
        bias_tensor: torch.Tensor | None = None,
        return_bias: bool | None = None,
    ) -> None:
        super().__init__()
        if orig_linear is not None:
            w = orig_linear.weight.data
            self.return_bias = getattr(orig_linear, "return_bias", True) if return_bias is None else return_bias
            bias = getattr(orig_linear, "bias", None)
            self.skip_bias_add = getattr(orig_linear, "skip_bias_add", False)
            self.prefix = getattr(orig_linear, "prefix", "")
            self.tp_size = getattr(orig_linear, "tp_size", 1)
            self.tp_rank = getattr(orig_linear, "tp_rank", 0)
            self.params_dtype = getattr(orig_linear, "params_dtype", torch.bfloat16)
            self.output_sizes = getattr(orig_linear, "output_sizes", [w.shape[0]])
        else:
            assert weight_tensor is not None
            w = weight_tensor
            self.return_bias = False if return_bias is None else return_bias
            bias = bias_tensor
            self.skip_bias_add = False
            self.prefix = ""
            self.tp_size = 1
            self.tp_rank = 0
            self.params_dtype = w.dtype
            self.output_sizes = [w.shape[0]]

        assert w.ndim == 2 and w.dtype == torch.bfloat16
        self.mode = mode
        self.bias_param = bias
        N, K = w.shape
        self.out_features = N
        self.in_features = K
        self.input_size = K
        self.output_size = N
        self.input_size_per_partition = K
        self.output_size_per_partition = N

        if mode == "ll_bf16":
            self.register_buffer("weight_buf", w.contiguous(), persistent=False)
        elif mode == "fp8":
            w_fp8, w_sc = quantize_fp8_rows(w.contiguous())
            self.register_buffer("w_fp8", w_fp8, persistent=False)
            self.register_buffer("w_sc", w_sc, persistent=False)
            if orig_linear is not None:
                orig_linear.weight.data = orig_linear.weight.data.new_empty((0,))
        elif mode == "nvfp4":
            assert K % 16 == 0
            w_fp4, w_sc, w_row = quantize_nvfp4_rows(w.contiguous())
            self.register_buffer("w_fp4", w_fp4, persistent=False)
            self.register_buffer("w_sc", w_sc, persistent=False)
            self.register_buffer("w_row", w_row, persistent=False)
            self.bn = 64 if N <= 6144 else 128
            self.bk = 256
            self.ns = 3
            if orig_linear is not None:
                orig_linear.weight.data = orig_linear.weight.data.new_empty((0,))
        else:
            raise ValueError(f"Unknown DFlash body mode: {mode}")

    def forward(self, x: torch.Tensor):
        if self.mode == "ll_bf16":
            if use_sm12x_bf16_ll_gemm(x, self.weight_buf):
                y = sm12x_bf16_ll_gemm(x, self.weight_buf)
            else:
                y = torch.nn.functional.linear(x, self.weight_buf)
        elif self.mode == "fp8":
            y = fp8_linear_forward(x, self.w_fp8, self.w_sc, x.dtype)
        else:
            y = nvfp4_linear_forward(
                x, self.w_fp4, self.w_sc, self.w_row, x.dtype,
                bn=self.bn, bk=self.bk, num_stages=self.ns,
            )
        if self.bias_param is not None and not self.skip_bias_add:
            y = y + self.bias_param
        if self.return_bias:
            return y, (self.bias_param if self.skip_bias_add else None)
        return y


def apply_sm120_dflash_optimizations(dflash_model: nn.Module) -> None:
    """Apply optional SM120 NVFP4/FP8 optimizations strictly to the DFlash2 drafter."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    if get_tensor_model_parallel_world_size() != 1:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        return

    body_mode = os.environ.get("VLLM_SM120_DFLASH_BODY", "off").lower().strip()
    lm_mode = os.environ.get("VLLM_SM120_DFLASH_LM_HEAD", "off").lower().strip()

    if body_mode in ("fp8", "nvfp4", "ll_bf16"):
        m = dflash_model.model
        wrapped = 0
        # 1. Context fused KV projection (_fused_kv_weight: [10240, 2304] BF16 -> FP8)
        if getattr(m, "_fused_kv_weight", None) is not None and m._fused_kv_weight.dtype == torch.bfloat16:
            m._context_kv_proj = SM120DFlashLinearWrapper(
                None, body_mode,
                weight_tensor=m._fused_kv_weight,
                bias_tensor=getattr(m, "_fused_kv_bias", None),
                return_bias=False,
            )
            m._fused_kv_weight = None
            m._fused_kv_bias = None
            wrapped += 1
        # 2. Target-hidden fusion linear (fc: [2304, 9216])
        if hasattr(m, "fc") and hasattr(m.fc, "weight") and m.fc.weight.dtype == torch.bfloat16:
            m.fc = SM120DFlashLinearWrapper(m.fc, body_mode)
            wrapped += 1
        # 3. All 5 decoder layers (attn, mlp, plus attention_conv and mlp_conv kernel_projection)
        for layer in getattr(m, "layers", []):
            targets = [
                (layer.self_attn, "qkv_proj"),
                (layer.self_attn, "o_proj"),
                (layer.mlp, "gate_up_proj"),
                (layer.mlp, "down_proj"),
            ]
            if hasattr(layer, "attention_conv"):
                targets.append((layer.attention_conv, "kernel_projection"))
            if hasattr(layer, "mlp_conv"):
                targets.append((layer.mlp_conv, "kernel_projection"))
            for parent, attr in targets:
                mod = getattr(parent, attr, None)
                if mod is not None and hasattr(mod, "weight") and mod.weight.dtype == torch.bfloat16:
                    setattr(parent, attr, SM120DFlashLinearWrapper(mod, body_mode))
                    wrapped += 1
        # 4. Candidate selector hidden_projection ([256, 2304])
        sel = getattr(m, "candidate_selector", None)
        if sel is not None and hasattr(sel, "hidden_projection") and hasattr(sel.hidden_projection, "weight"):
            if sel.hidden_projection.weight.dtype == torch.bfloat16:
                sel.hidden_projection = SM120DFlashLinearWrapper(sel.hidden_projection, body_mode)
                wrapped += 1
        print(f"[sm120_dflash_opt] Wrapped {wrapped} DFlash2 body/conv/kv/selector linears with mode={body_mode}", flush=True)

    if lm_mode in ("nvfp4", "fp8") and hasattr(dflash_model, "lm_head") and hasattr(dflash_model, "candidate_logits_processor"):
        org_vocab = dflash_model.candidate_logits_processor.org_vocab_size
        w_full = dflash_model.lm_head.weight.data[:org_vocab].contiguous()
        scale = float(getattr(dflash_model.candidate_logits_processor, "scale", 1.0))
        soft_cap = getattr(dflash_model.candidate_logits_processor, "soft_cap", None)
        top_k = dflash_model.model.candidate_selector.top_k

        if lm_mode == "nvfp4":
            w_fp4, w_sc, w_row = quantize_nvfp4_rows(w_full)
            dflash_model.register_buffer("_sm120_lm_fp4", w_fp4, persistent=False)
            dflash_model.register_buffer("_sm120_lm_sc", w_sc, persistent=False)
            dflash_model.register_buffer("_sm120_lm_row", w_row, persistent=False)
        else:
            w_fp8, w_sc = quantize_fp8_rows(w_full)
            dflash_model.register_buffer("_sm120_lm_fp8", w_fp8, persistent=False)
            dflash_model.register_buffer("_sm120_lm_sc", w_sc, persistent=False)

        # Note: dflash_model.lm_head shares its weight tensor with target_model.lm_head.
        # Keep the original weight intact so target verification stays 100% untouched BF16/FP32.
        from flashinfer import top_k as fi_top_k
        orig_compute_candidates = dflash_model.compute_candidates

        def _fast_compute_candidates(hidden_states: torch.Tensor):
            if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[0] > 64:
                return orig_compute_candidates(hidden_states)
            # Output BF16 logits (2x smaller write) -> FlashInfer SM120 batched_topk (13 us).
            # Apply scale/softcap only to the top_k winners since both are monotonic for scale > 0.
            if lm_mode == "nvfp4":
                logits = nvfp4_linear_forward(
                    hidden_states,
                    dflash_model._sm120_lm_fp4,
                    dflash_model._sm120_lm_sc,
                    dflash_model._sm120_lm_row,
                    torch.bfloat16,
                    bn=128, bk=256, num_stages=3,
                )
            else:
                logits = fp8_linear_forward(
                    hidden_states,
                    dflash_model._sm120_lm_fp8,
                    dflash_model._sm120_lm_sc,
                    torch.bfloat16,
                )
            vals, ids = fi_top_k(logits, top_k)
            vals = vals.float()
            if scale != 1.0:
                vals.mul_(scale)
            if soft_cap is not None:
                vals.div_(soft_cap).tanh_().mul_(soft_cap)
            return ids.to(torch.int64), vals

        dflash_model.compute_candidates = _fast_compute_candidates
        print(
            f"[sm120_dflash_opt] Enabled SM120 {lm_mode} drafter lm_head + FlashInfer batched_topk "
            f"(org_vocab={org_vocab}, target lm_head untouched BF16/FP32)",
            flush=True,
        )
