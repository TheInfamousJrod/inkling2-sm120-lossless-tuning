#!/usr/bin/env python3
"""Apply SM120 Blackwell lossless serving optimizations to a vLLM 0.34.1rc1+ overlay tree.

Patches applied (all target weights remain 100% untouched):
  1. Installs sm120_dflash_opt.py and hooks DFlash2 drafter acceleration
     (env-gated: VLLM_SM120_DFLASH_LM_HEAD=nvfp4|fp8, VLLM_SM120_DFLASH_BODY=fp8|nvfp4|ll_bf16).
  2. Native SM120 hardware MXFP8 tl.dot_scaled(..., "e4m3") MoE kernel in moe_sm120.py
     plus evict_first and PDL overlap on _expert_gemm (env-gated: VLLM_SM120_MXFP8_NATIVE=1).
  3. Single-dot fast path (if b_lo == b_hi) on _qkv_bmm_kernel and evict_first on _ll_gemm_kernel.
  4. Fused lossless SM120 target lm_head + softcap + org_vocab slice in logits_processor.py.
  5. PDL gdc_launch_dependents() completion on attn_res, sconv, and dflash2_grouped_conv.

Usage:
  python3 apply_sm120_turbo.py --vllm-dir /path/to/overlay/vllm
"""
import argparse
import shutil
from pathlib import Path


def must_replace(path: Path, old: str, new: str, label: str) -> None:
    s = path.read_text(encoding="utf-8")
    if new in s:
        print(f"  [already] {label}")
        return
    c = s.count(old)
    assert c == 1, f"{label}: expected 1 match in {path}, got {c}"
    path.write_text(s.replace(old, new, 1), encoding="utf-8")
    print(f"  [patched] {label}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-dir", required=True, help="Path to copied vllm/ package directory")
    args = ap.parse_args()
    dst = Path(args.vllm_dir).resolve()
    here = Path(__file__).resolve().parent
    assert (dst / "models/inkling2/nvidia/ops/moe_sm120.py").is_file(), f"Not an Inkling2 vLLM tree: {dst}"

    # 1. Install sm120_dflash_opt.py and hook into dflash/utils.py
    shutil.copy2(here / "sm120_dflash_opt.py", dst / "models/inkling2/nvidia/ops/sm120_dflash_opt.py")
    must_replace(
        dst / "v1/worker/gpu/spec_decode/dflash/utils.py",
        "    return dflash_model",
        """    from vllm.models.inkling2.nvidia.ops.sm120_dflash_opt import (
        apply_sm120_dflash_optimizations,
    )
    apply_sm120_dflash_optimizations(dflash_model)
    return dflash_model""",
        "dflash/utils.py hook sm120_dflash_opt",
    )

    # 2. Native SM120 MXFP8 tl.dot_scaled(e4m3) + evict_first + PDL in moe_sm120.py
    p_moe = dst / "models/inkling2/nvidia/ops/moe_sm120.py"
    must_replace(
        p_moe,
        "import torch\n",
        """import os as _os
import torch
_SM120_MXFP8_NATIVE = _os.environ.get("VLLM_SM120_MXFP8_NATIVE", "1") == "1"
""",
        "moe_sm120 imports",
    )
    must_replace(
        p_moe,
        """    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):""",
        """    tl.extra.cuda.gdc_wait()
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):""",
        "moe_sm120 _expert_gemm gdc_wait",
    )
    must_replace(
        p_moe,
        """        w = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed[:, None],
            (cols[None, :] < N) & (packed[:, None] < K // 2),
            other=0,
        )
        w_scale = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups[None, :],
            (cols[:, None] < N) & (groups[None, :] < K // 16),
            other=0.0,
        )""",
        """        w = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed[:, None],
            (cols[None, :] < N) & (packed[:, None] < K // 2),
            other=0,
            eviction_policy="evict_first",
        )
        w_scale = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups[None, :],
            (cols[:, None] < N) & (groups[None, :] < K // 16),
            other=0.0,
            eviction_policy="evict_first",
        )""",
        "moe_sm120 _expert_gemm evict_first",
    )
    must_replace(
        p_moe,
        """    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        valid[:, None] & (cols[None, :] < N),
    )""",
        """    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        valid[:, None] & (cols[None, :] < N),
    )
    tl.extra.cuda.gdc_launch_dependents()""",
        "moe_sm120 _expert_gemm gdc_launch_dependents",
    )
    must_replace(
        p_moe,
        """        num_warps=num_warps,
        num_stages=2,
    )""",
        """        num_warps=num_warps,
        num_stages=2,
        launch_pdl=True,
    )""",
        "moe_sm120 _expert_gemm launch_pdl",
    )
    must_replace(
        p_moe,
        "def bmm(",
        """@triton.jit
def _mxfp8_gemm_native(
    Act, ActScale, Weight, WeightScale, ExpertScale, Out, Tiles,
    MAX_CTAS: tl.constexpr, N: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr,
    BN: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)
    tl.extra.cuda.gdc_wait()
    pid_t = tl.program_id(1)
    tile = pid_t // T_BLOCKS
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + (pid_t % T_BLOCKS) * BT + tl.arange(0, BT)
    row_mask = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N
    weight = Weight + expert * N * K
    weight_scale = WeightScale + expert * N * (K // 32)
    acc = tl.zeros((BN, BT), tl.float32)
    for k in range(0, K, BK):
        kp = k + tl.arange(0, BK)
        kg = (k // 32) + tl.arange(0, BK // 32)
        w = tl.load(
            weight + cols[:, None].to(tl.int64) * K + kp[None, :],
            col_mask[:, None], other=0.0, eviction_policy="evict_first",
        )
        ws = tl.load(
            weight_scale + cols[:, None].to(tl.int64) * (K // 32) + kg[None, :],
            col_mask[:, None], other=127, eviction_policy="evict_first",
        )
        a = tl.load(
            Act + rows[None, :].to(tl.int64) * K + kp[:, None],
            row_mask[None, :], other=0.0,
        )
        as_ = tl.load(
            ActScale + _scale_offsets(rows[:, None], kg[None, :], K // 32, TILE),
            row_mask[:, None], other=127,
        )
        acc = tl.dot_scaled(w, ws, "e4m3", a, as_, "e4m3", acc)
    acc = acc * tl.load(ExpertScale + expert)
    tl.store(
        Out + rows[None, :].to(tl.int64) * N + cols[:, None],
        acc.to(tl.bfloat16),
        row_mask[None, :] & col_mask[:, None],
    )
    tl.extra.cuda.gdc_launch_dependents()


def bmm(""",
        "moe_sm120 add _mxfp8_gemm_native",
    )
    must_replace(
        p_moe,
        """        _mxfp8_gemm[
            (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
        ](""",
        """        _mxfp8_fn = _mxfp8_gemm_native if _SM120_MXFP8_NATIVE else _mxfp8_gemm
        _mxfp8_fn[
            (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
        ](""",
        "moe_sm120 dispatch _mxfp8_gemm_native",
    )

    # 3. ll_gemm_sm120.py: evict_first, single-dot _qkv_bmm_kernel, and fused target lm_head softcap
    p_ll = dst / "models/inkling2/nvidia/ops/ll_gemm_sm120.py"
    must_replace(
        p_ll,
        "from vllm.triton_utils import tl, triton",
        "from vllm.triton_utils import tl, tldevice, triton",
        "ll_gemm_sm120 import tldevice",
    )
    must_replace(
        p_ll,
        """        # Issuing W's copies before X's measured faster.
        w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0)""",
        """        # Issuing W's copies before X's measured faster.
        w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0, eviction_policy="evict_first")""",
        "ll_gemm_sm120 evict_first",
    )
    must_replace(
        p_ll,
        """    x_lo, sx_lo = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
    x_hi, sx_hi = _segment_input(b_hi, XQ, XK, XV, SXQ, SXK, SXV)
    rows = tl.arange(0, MP)
    cols = n0 + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    x_lo += rows[:, None] * sx_lo + ks[None, :]
    x_hi += rows[:, None] * sx_hi + ks[None, :]
    w_ptrs = W + (cols[None, :] * SWN + ks[:, None])
    acc_lo = tl.zeros((MP, BN), tl.float32)
    acc_hi = tl.zeros((MP, BN), tl.float32)
    for _ in range(0, K, BK):
        x_mask = (rows[:, None] < M) & (ks[None, :] < K)
        w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0)
        acc_lo += tl.dot(tl.load(x_lo, x_mask, other=0), w)
        acc_hi += tl.dot(tl.load(x_hi, x_mask, other=0), w)
        x_lo += BK
        x_hi += BK
        w_ptrs += BK
        ks += BK
    segment = (cols >= S1).to(tl.int32) + (cols >= S2).to(tl.int32)
    acc = tl.where((segment == b_lo)[None, :], acc_lo, acc_hi)""",
        """    x_lo, sx_lo = _segment_input(b_lo, XQ, XK, XV, SXQ, SXK, SXV)
    rows = tl.arange(0, MP)
    cols = n0 + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    x_lo += rows[:, None] * sx_lo + ks[None, :]
    w_ptrs = W + (cols[None, :] * SWN + ks[:, None])
    if b_lo == b_hi:
        acc = tl.zeros((MP, BN), tl.float32)
        for _ in range(0, K, BK):
            x_mask = (rows[:, None] < M) & (ks[None, :] < K)
            w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0, eviction_policy="evict_first")
            acc += tl.dot(tl.load(x_lo, x_mask, other=0), w)
            x_lo += BK
            w_ptrs += BK
            ks += BK
    else:
        x_hi, sx_hi = _segment_input(b_hi, XQ, XK, XV, SXQ, SXK, SXV)
        x_hi += rows[:, None] * sx_hi + ks[None, :]
        acc_lo = tl.zeros((MP, BN), tl.float32)
        acc_hi = tl.zeros((MP, BN), tl.float32)
        for _ in range(0, K, BK):
            x_mask = (rows[:, None] < M) & (ks[None, :] < K)
            w = tl.load(w_ptrs, (cols[None, :] < N) & (ks[:, None] < K), other=0, eviction_policy="evict_first")
            acc_lo += tl.dot(tl.load(x_lo, x_mask, other=0), w)
            acc_hi += tl.dot(tl.load(x_hi, x_mask, other=0), w)
            x_lo += BK
            x_hi += BK
            w_ptrs += BK
            ks += BK
        segment = (cols >= S1).to(tl.int32) + (cols >= S2).to(tl.int32)
        acc = tl.where((segment == b_lo)[None, :], acc_lo, acc_hi)""",
        "ll_gemm_sm120 _qkv_bmm_kernel single-dot + evict_first",
    )
    if "def sm12x_bf16_lm_head_softcap(" not in p_ll.read_text(encoding="utf-8"):
        with p_ll.open("a", encoding="utf-8") as f:
            f.write("""

@triton.jit
def _ll_gemm_softcap_kernel(
    X, W, Bias, Y, M, N, K, SXM, SWN, SYM,
    SOFTCAP, SCALE,
    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr, HAS_SCALE: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    rows = tl.arange(0, MP)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    row_mask = rows < M
    col_mask = cols < N
    x_ptrs = X + (rows[:, None] * SXM + ks[None, :])
    w_ptrs = W + (cols[None, :] * SWN + ks[:, None])
    acc = tl.zeros((MP, BN), tl.float32)
    for _ in range(0, K, BK):
        w = tl.load(w_ptrs, col_mask[None, :] & (ks[:, None] < K), other=0, eviction_policy="evict_first")
        x = tl.load(x_ptrs, row_mask[:, None] & (ks[None, :] < K), other=0)
        acc += tl.dot(x, w)
        x_ptrs += BK
        w_ptrs += BK
        ks += BK
    if Bias is not None:
        acc += tl.load(Bias + cols, col_mask, other=0).to(tl.float32)[None, :]
    if HAS_SOFTCAP:
        acc = SOFTCAP * tldevice.tanh(acc * (1.0 / SOFTCAP))
    if HAS_SCALE:
        acc = acc * SCALE
    tl.store(
        Y + (rows[:, None] * SYM + cols[None, :]),
        acc.to(Y.dtype.element_ty),
        row_mask[:, None] & col_mask[None, :],
    )
    tl.extra.cuda.gdc_launch_dependents()


def sm12x_bf16_lm_head_softcap(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    soft_cap: float | None = None,
    scale: float = 1.0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = weight.shape[0]
    out = x.new_empty((m, n), dtype=out_dtype)
    if m > 0:
        bn, bk = 32, 256
        _ll_gemm_softcap_kernel[(triton.cdiv(n, bn),)](
            x2, weight, bias, out, m, n, k,
            x2.stride(0), weight.stride(0), out.stride(0),
            float(soft_cap) if soft_cap is not None else 1.0,
            float(scale),
            BN=bn, BK=bk, MP=_MP,
            HAS_SOFTCAP=soft_cap is not None,
            HAS_SCALE=scale != 1.0,
            num_warps=4, num_stages=3, launch_pdl=True,
        )
    return out.view(*lead, n)
""")
        print("  [patched] ll_gemm_sm120 add sm12x_bf16_lm_head_softcap")

    # 4. Hook fused target lm_head softcap + org_vocab slice in logits_processor.py (TP=1, BF16, M<=16)
    p_lp = dst / "model_executor/layers/logits_processor.py"
    must_replace(
        p_lp,
        """        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(
                hidden_states, lm_head, embedding_bias, skip_gather
            )
        if logits is not None:
            if self.soft_cap is not None:
                # In place unless the caller owns the logits, so that no second
                # logits-sized tensor is live.
                if self.logits_as_input:
                    logits = logits / self.soft_cap
                else:
                    logits.div_(self.soft_cap)
                logits.tanh_().mul_(self.soft_cap)

            if self.scale != 1.0:
                logits *= self.scale
        return logits""",
        """        if (
            not self.logits_as_input
            and self.soft_cap is not None
            and getattr(lm_head, "tp_size", 0) == 1
            and embedding_bias is None
            and hasattr(lm_head, "weight")
            and lm_head.weight.dtype == torch.bfloat16
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and 0 < hidden_states.shape[0] <= 16
            and torch.cuda.get_device_capability()[0] == 12
        ):
            from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
                sm12x_bf16_lm_head_softcap,
            )
            w = lm_head.weight[: self.org_vocab_size]
            return sm12x_bf16_lm_head_softcap(
                hidden_states, w, None,
                soft_cap=self.soft_cap, scale=self.scale, out_dtype=torch.float32,
            )
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(
                hidden_states, lm_head, embedding_bias, skip_gather
            )
        if logits is not None:
            if self.soft_cap is not None:
                # In place unless the caller owns the logits, so that no second
                # logits-sized tensor is live.
                if self.logits_as_input:
                    logits = logits / self.soft_cap
                else:
                    logits.div_(self.soft_cap)
                logits.tanh_().mul_(self.soft_cap)

            if self.scale != 1.0:
                logits *= self.scale
        return logits""",
        "logits_processor.py fused SM120 target lm_head + softcap",
    )

    # 5. PDL gdc_launch_dependents() completion on attn_res, sconv, and dflash2_grouped_conv
    p_ar = dst / "models/inkling2/nvidia/ops/attn_res.py"
    must_replace(
        p_ar,
        """    tl.store(out + da, acc_a.to(Out.dtype.element_ty), mask_a)
    tl.store(out + db, acc_b.to(Out.dtype.element_ty), mask_b)""",
        """    tl.store(out + da, acc_a.to(Out.dtype.element_ty), mask_a)
    tl.store(out + db, acc_b.to(Out.dtype.element_ty), mask_b)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()""",
        "attn_res.py gdc_launch_dependents",
    )
    p_sc = dst / "models/inkling2/nvidia/ops/sconv.py"
    must_replace(
        p_sc,
        """    tl.store(out_ptr + offs, y, mask=mask)


def short_conv(""",
        """    tl.store(out_ptr + offs, y, mask=mask)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def short_conv(""",
        "sconv.py gdc_launch_dependents",
    )
    p_df2 = dst / "model_executor/models/qwen3_dflash2.py"
    must_replace(
        p_df2,
        """        ELEMENT_BLOCK=element_block,
        num_warps=4,
    )""",
        """        ELEMENT_BLOCK=element_block,
        num_warps=4,
        launch_pdl=True,
    )""",
        "qwen3_dflash2.py grouped_conv launch_pdl",
    )

    print("SM120_TURBO_PATCHES_APPLIED_OK")


if __name__ == "__main__":
    main()
