# inkling2-sm120-lossless-tuning

Lossless SM120 (NVIDIA GeForce RTX 5090 & 1x/2x RTX 5060 Ti 16 GB / Blackwell) inference optimizations and serving recipe for the **untouched official [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** checkpoint paired with [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (`k=7`) on vLLM `0.34.1rc1+`, with **204,800 tokens (200K) of lossless BF16 KV cache** on a single 32 GB GPU (plus `1x` and `2x RTX 5060 Ti 16 GB` verified benchmarks below).

All target model weights (NVFP4 + MXFP8 coda tail), target `lm_head` weights, and KV cache remain **100% untouched and lossless**. Every optimization targets kernel efficiency, drafter memory traffic, CUDA-graph launch/overlap overhead, and safe NVML clock/GDDR7 ECC tuning within the factory 575 W power cap.

## Wave 2 SM120 Upgrade (CIRU + THP UVA + `vllm#70473`: 1M + Vision + DFlash2 & 321K Official BF16 KV)

Full Wave 2 architecture notes and launch commands live in [`docs/WAVE2_CIRU_UVA_1M.md`](docs/WAVE2_CIRU_UVA_1M.md). Combining bit-exact THP UVA host offload (`embed_tokens` + DFlash2 `candidate_selector`, reclaiming `1.13 GB` VRAM), CIRU Blackwell v3 kernels (`FP8` dense attention + `NVFP4` KV), BF16 FlashInfer `batched_topk` with post-topk softcap, and upstream `vllm#70473` short-conv prefix-cache deferral yields two verified Wave 2 champions on a single 32 GB RTX 5090 (`<= 575 W` cap):

| Wave 2 Configuration (1x RTX 5090, <= 575 W) | Context / KV Pool | Step (ms) | LMX R1 / C1 (Verified) | SPEED-Bench 1k c1/c2/c4 & 16k c1 | Recall | MMLU / GSM8K / HumanEval+ | Max Temp |
| --- | --- | ---: | --- | --- | --- | --- | ---: |
| **Champion B (`jcbtc/Inkling-2-Mini-CIRU-512K-1M-NVFP4-KV`)** | **1M** (`1,163,352` NVFP4 KV) + Vision + DF2 | **7.82** | **578.9** / **543.8** (local c12: 2,152.1) | **407.1 / 615.6 / 712.9** & **250.5** | **81/81 (100%)** @ 1,008K | **79.56%** / 97.5% / 88.41% | **52 C** |
| **Champion A (`thinkingmachines/Inkling-2-Mini` Official)** | **256K** (`308K-321K` BF16 KV, +56.4%) + Vision + DF2 | **8.04** | **549.3** / **441.0** (`cmxlh463z000woq01zwejivgh`) | 203.6 / 413.0 / 421.5 & 155.5* | **72/72 (100%)** @ 240K | 79.21% / 96.0% / **89.02%** | 54 C |
| **Prime v1.1 (`nokeepai/Inkling-2-Mini-Prime`, `ea1732e3`)** | **1M** (`1,055,806` NVFP4 KV) + Vision + DF2 | **7.96** | 353.5 / **610.9** (local c4: 1,041.2) | **352.6 / 504.4 / 565.7** & **212.0** | **1M LMX KV sweep** | **79.91%** / **99.0%** / **91.85%** | **46 C** |
| *Wave 1 Reference (`thinkingmachines/Inkling-2-Mini`, 100% lossless)* | 200K (`205,422` BF16 KV) + Vision + DF2 | 8.22-8.68 | 514.5 / 467.1 (local c12: 2,209.7) | 199.6 / 441.0 / 430.5 & 162.2 | 36/36 (100%) @ 184K | 79.12% / 98.0% / - | 47 C |

### Dec 19, 2026: `2x RTX 5060 Ti 16 GB` `vLLM` Cross-Pollination (`humming v0.1.21.post1` + `PR#75384` + `PR#75861` Ablation, `0` Xids)

Testing `vLLM 0.35.0rc1.dev840+g962c5de10` with `humming v0.1.21.post1`, `PR#75384`, `_w13_align_cache`, and `PR#75861` (`VLLM_SM120_36_SPLITS=4`, Card A OC `+375/+5750` `P0 16,876 MHz`, Card B stock `P0 14,001 MHz`, `160K` BF16 KV + Vision, `iters=7`, `verifiedRun=True`, `APPROVED`):

| Model / Drafter (`RedHatAI` Dec 18) | `#75861` | Verified `R1 / C1` (tok/s) | Prefill `R1 / C1` | Greedy Parity | Power / Max Core / VRAM | LocalMaxxing IDs |
| --- | :---: | ---: | ---: | --- | --- | --- |
| **`thinkingmachines/Inkling-2-Mini`** (`rh3l-fp8`) | `ON` | `257.1` / **`218.9`** (`+7.3%` vs `204.1` scout) | 2,643.9 / 2,153.3 | `128/128`, `0.000000` | `201.1 W` / `46 / 50 C` | `C1`: `cmxv67i12008epc01nghlwnm9` |
| **`nokeepai/Inkling-2-Mini-Prime`** (`rh3l-bf16`) | `OFF` | `167.7` / **`279.1`** (`+3.6%` vs `269.5` scout) | 2,637.4 / 2,084.9 | `128/128`, `0.000000` | `201.8 W` / `45 / 48 C` | `C1`: `cmxv67ixf008ipc01kvmsb19q` |

Controlled `splits=4` `f7` ablation showed `#75861` itself is roughly neutral on 36-SM RTX 5060 Ti: Base `rh3l-fp8` `#75861=0` scored `253.9 R1 / 204.8 C1` (vs `257.1 / 218.9` ON), while Prime `rh3l-bf16` `#75861=1` scored `164.5 R1 / 232.1 C1` (vs `167.7 / 279.1` OFF). `splits=9` probes trailed (`244.7/229.2` Base FP8, `164.6/260.3` Prime BF16, `167.3/228.7` Prime FP8). The verified `C1` gains come from the combined `humming v0.1.21.post1` + `PR#75384` + `_w13_align_cache` stack paired with higher `C1` draft acceptance (`41.99%` Base, `54.17%` Prime).

### Dec 15, 2026: `1x` & `2x RTX 5060 Ti 16 GB` (SM120) Verified Benchmarks (`stock 180 W/card`, `0` Xids)

Both RTX 5060 Ti 16 GB cards (`36` SMs, `16,384 MiB` ReBAR, `393.3/393.6 GB/s` 1 GiB D2D) ran at stock `180 W` power limit (`360 W` total, zero OC/UV) with live `P0 14,001 MHz` GDDR7 (`CudaNoStablePerfLimit`, `0x166c5e=0`). Dual-card runs used `PCIe Gen4 x8` under a shared root complex (`PHB`, host Gen4 limit) with patched `595.112.07-p2p` BAR1-P2P (`14.05 GB/s` uni and serialized combined bi). Offloaded overflow experts, embeddings, and THP UVA tables sat on 8-channel DDR4-2667 ECC host RAM (`~170.7 GB/s` theoretical; dual-channel desktop RAM will see slower host-offload bandwidth). All 6 runs below are odd `7-iter` `b=1`, `out=1024`, Thinking ON, `verifiedRun=True`, `APPROVED`:

| Tier / Engine / Stack | Model & KV / Ctx | Quality Gate | Verified `R1 / C1` (tok/s) | Prefill `R1 / C1` (tok/s) | Power / Temp | LocalMaxxing IDs |
| --- | --- | --- | ---: | ---: | --- | --- |
| **`1x 5060 Ti` `Basalt v0.7.3`** (`DSpark-BF16`, `10.4 GiB` VRAM + `6.6 GiB` RAM, `98.3-99.1%` hit) | `jesdga` `NVFP4-MX8` (verbatim release bits), `64K` FP8 KV | Pub. KLD `0.00297 / 97.83%` top-1 | **131.9** / **160.0** | 573.8 / 477.6 | `124.7 W` / `45 C` | `cmxp3bs97003cmw01atzsia2s` / `cmxp3bt37003fmw01r8261i44` |
| **`2x 5060 Ti` `vLLM dev840 TP=2`** (`RedHatAI` 3L `k=7`, `CustomAllReduce`) | `thinkingmachines/Inkling-2-Mini`, `160K` (`170,066` BF16 KV) | `0.8806` NLL / `96.93%` top-1 (977t) | **204.7** / **217.2** | 2,539.5 / 2,107.8 | `192.4 W` / `36/37 C` | `cmxp3bva7003rmw01lfp9h17n` / `cmxp3c064003umw011nmchsep` |
| **`2x 5060 Ti` `vLLM dev840 TP=2`** (`RedHatAI` 3L `k=7`, `CustomAllReduce`) | `nokeepai/Inkling-2-Mini-Prime` v1.1 (`ea1732e3`), `160K` BF16 KV | `0.8816` NLL / `97.54%` top-1 (977t) | **166.8** / **212.5** | 2,511.1 / 2,135.8 | `192.6 W` / `37/38 C` | `cmxp3c5zv003xmw01uymasxrn` / `cmxp3ckh60040mw01cixot1qe` |

- **`BAR1-P2P` `CustomAllReduce` vs `PyNCCL` & Probes:** On `2x 5060 Ti` Base (`rh3l` `160K`), the matched-acceptance settled comparison puts `CustomAllReduce` (`204.7 R1 / 217.2 C1`, `iters=7`, `42.45% / 43.09%` accept) **`+15.0%` R1 / `+15.2%` C1** ahead of `PyNCCL` (`178.0 R1 / 188.5 C1`, `iters=3`, `39.75% / 39.95%` accept) at equal power (`192.4` vs `190.9 W`). The earlier `iters=3` `CustomAR` probe reached `252.8 R1` (`+42.0%`) / `204.2 C1` (`+8.3%`), partly from higher DFlash2 acceptance (`54.03%` vs `39.75%`). Against the prior `2x 5060 Ti` `Strata v0.1.70` `ot=256` run (`90.3 tok/s`), the verified `iters=7` `ot=1024` Base champion is **`2.27x` R1 / `2.41x` C1**. Local `iters=3` probes: `2x` Base `262K` FP8 KV (`328,499` pool) reached `232.6 R1 / 218.7 C1 / 421.4 C4` (`0.8831` NLL / `98.16%` top-1); local `C4` reached `450.9` (Base `rh3l`), `469.3` (Base `incoai`), and `499.9` (Prime `rh3l`).
- **Why `Basalt` won `1x 16 GB`:** `1x` `Basalt` beats `llama.cpp b13335` CUDA + DSpark on 3-bit GGUFs (`73.9/86.5` `UD-Q3_K_XL`, `98.2/87.3` `GSQ-RCO-IQ3_S`) while keeping official release NVFP4/MXFP8 bits verbatim. Adding the second card with `vLLM TP=2` boosts Base decode `+55.2% R1 / +35.8% C1`, prefill `4.43x`, and cuts TTFT `4.40x` (`115.9` vs `510.6 ms`).

### Dec 12-13, 2026 SM120 Cross-Engine Breakthroughs (`Basalt + RedHatAI 3L`, `FlashRT`, & Official Wave 2 BF16-KV, `<= 575 W`, `31-41 C`, `0` Hardware Xids)

| Engine / Stack (`1x RTX 5090`) | Model & KV / Ctx | Exact NLL vs BF16 Gold (`0.8787`) | Verified `b=1` R1 / C1 (`7-iter`, `out=1024`) | Concurrency / KV Sweep / Notes |
| --- | --- | --- | --- | --- |
| **`Basalt v0.7.3+rh3l`** (`RedHatAI` 3L port, 3 arch fixes + `prompt.cpp:137` 5-tap VMM fix) | `thinkingmachines/Inkling-2-Mini`, **`1M NVFP4 KV` + Vision** (`21.6 GiB`) | **`0.8764`** (`-0.0023`, **`97.03%`** top-1) | **`556.7`** (`cmxkzls2b007npe018ynhrv8s`) / `511.2` | **`+67.0` (+13.7%)** vs Dec 11 Basalt `489.7`; `32 C / 481.2 W`; `1M` KV sweep `328.3..150.0` (`16K..1,008K`); Prime `1M` local **`C4 = 1,177.1`** (`0.8734 / 97.75%`). |
| **`FlashRT` (`fp8=True`)** (`flash_rt_inkling2`, `sm_120a` CUDA 13.2, `incoai` DF2 `adaptive=True`)* | `thinkingmachines/Inkling-2-Mini`, `FP8 / 8K*` (`22.2-23.1 GiB`) | **`0.8800`** (`+0.0013`, **`96.83%`** top-1) | **`608.1`** (`cmxkzlt59007rpe016gudjinj`) / **`614.2`** (`cmxkzltvi007upe01cobqun3e`) | All-time `1x 5090` Official `R1`; `36-37 C / 507-512 W`. At `max_seq=131072`: `513.8 R1 / 478.0 C1`. |
| **`FlashRT` (`fp8=True`)** (`flash_rt_inkling2`, `sm_120a` CUDA 13.2, `incoai` DF2 `adaptive=True`)* | `nokeepai/Inkling-2-Mini-Prime`, `FP8 / 8K*` (`22.2-23.2 GiB`) | **`0.8823`** (`+0.0036`, **`96.62%`** top-1) | **`468.0`** (`cmxkzluxc0080pe01aq8ystme`) / **`683.8`** (`cmxkzlug0007xpe014mh4uy0y`) | All-time `1x 5090` Prime `C1` (`+72.9` vs Wave 2 `610.9`) & `R1`; `38 C / 499-518 W`. At `max_seq=131072`: `574.2 C1 / 382.2 R1`. |
| **`FlashRT` (`fp8=False`, Native BF16)** (`flash_rt_inkling2`, `incoai` DF2 `adaptive=True`)* | `thinkingmachines/Inkling-2-Mini`, `BF16 / 8K*` (`22.2 GiB`) | **`0.8791`** (`+0.0004`, **`97.75%`** top-1) | **`564.8`** (`cmxkzlx9i0084pe01vy67js53`) / - | Native BF16 decode tier (zero target re-quantization); `41 C / 565.6 W`. At `max_seq=131072`: `414.5 R1`. |
| **`FlashRT` (`fp8=False`, Native BF16)** (`flash_rt_inkling2`, `incoai` DF2 `adaptive=True`)* | `nokeepai/Inkling-2-Mini-Prime`, `BF16 / 8K*` (`22.2 GiB`) | **`0.8843`** (`+0.0056`, **`96.52%`** top-1) | - / **`630.8`** (`cmxkzm3u80087pe01r95ajebl`) | Native BF16 Prime tier (beats Wave 2 NVFP4 `610.9`); `41 C / 571.8 W`. At `max_seq=131072`: `499.4 C1`. |
| **`vLLM Wave 2 Official BF16-KV`** (`0.34.1rc1+sm120-wave2-bf16kv`, `incoai` DF2 `k=7`) | `thinkingmachines/Inkling-2-Mini`, **`256K` (`308K` lossless BF16 KV) + Vision** (`30.4 GiB`) | Official lossless weights (`Vision PASS`) | `549.3` (Dec 5) / **`441.0`** (`cmxlh463z000woq01zwejivgh`) | Completes verified 7-iter `code-v1` receipt for Official Wave 2 lossless BF16-KV (`98.65 ms` TTFT, `31 C / 417.9 W`). |

- **`Basalt v0.7.3+rh3l` Engineering Notes:** Porting `RedHatAI/Inkling-2-Mini-speculator.dflash2` (3L) to Basalt required three architectural fixes (`sample_from_anchor: true` -> `sample_off=0`, storing padded `mask_token_id=200058` as `dflash2.mask_embed`, and passing raw `embed_tokens` without `embed_norm` when `sample_from_anchor=true`) plus fixing a 4-slot hardcoded tap arena in `prompt.cpp:137` (`kDsMaxTargets * R * E`) for 5-tap layers (`[0,41,42,47,48]`).
- *\*`FlashRT` Explicit Tradeoff Disclosure:* Peak `FlashRT` runs use `max_seq=8192`, greedy (`T=0`) decoding only, text-only (no vision), and single-sequence (`c=1`). Raising `max_seq` to `131,072` fits on 32 GB (`28.5-29.5 GiB`) but adds `+1.11 to +1.27 ms/step` static CUDA-graph KV overhead (`513.8` Official FP8 `R1`, `574.2` Prime FP8 `C1`). For full `1M` context, Vision, `T=1.0` sampling, and `c=4..16` concurrency, `Basalt` and `vLLM Wave 2` remain the full-feature stacks.

### Dec 11, 2026 SM120 Cross-Engine & Official Prime Matrix Update (`<= 575 W`, `30-36 C`, `0` Xids)

| Engine / Stack (`1x RTX 5090`) | Model & KV / Ctx | Exact NLL vs Pure BF16 Gold | Verified `b=1` R1 / C1 (`out=1024`) | Matrix / Concurrency / Notes |
| --- | --- | --- | --- | --- |
| **`Basalt v0.7.3`** (Native SM120, `incoai` 5L DF2) | `thinkingmachines/Inkling-2-Mini`, `512K FP8 KV` + Vision (`23.3 GiB`) | **`0.8536`** (`-0.0034`, **`97.53%`** top-1) | `483.6` / **`636.7`** (`cmxjepoqv008zqs01dp0vvshk`) | **#1 Verified Official C1 (`+110.5` over prior leader)**; local `901.5 R4 / 991.9 C4` (`1M NVFP4`: `1,039.5 C4`). |
| **`Basalt v0.7.3`** (Native SM120, `incoai` 5L DF2) | `nokeepai/Inkling-2-Mini-Prime`, `512K FP8 KV` + Vision (`21.3 GiB`) | **`0.8731`** (`-0.0056`, **`97.13%`** top-1) | **`453.9`** (`cmxjf9hdo009cqs01w6k074lx`) / `576.6` | **#1 Verified Prime R1 (`+100.4` / `+28.4%` over Wave 2 `353.5`)**. |
| **`vLLM Wave 2 Prime`** (`0.34.1rc1` + `sm120-wave2-prime`) | `nokeepai/Inkling-2-Mini-Prime`, `512K NVFP4 KV` (`644.9K` pool) + Vision | `0.8875` (`+0.0088`, `95.70%` top-1) | `c1_0=275.9` (`115.5 st/s`) | **First-ever Official `1x 5090` Prime 15/15 Matrix (`cmxjgvdxn00bpqs01cvza2t1u`)**: `c8_0=1,022.5`, `c8_16k=919.8`, `pf_32k=16,952`. |
| `vLLM dev839` + `superninjv` + `RedHatAI` 3L FP8 | `thinkingmachines/Inkling-2-Mini`, `163K FP8 KV` + Vision | `0.8840` (`+0.0053`, `96.72%` top-1) | `457.7` / `396.9` (local) | Eliminated mid-run Triton recompile stalls; local **`911.6 C4 / 1,488.6-1,499.6 C8`**. |
| **`ExLlamaV3 v1.7.2`** (`#713`, `incoai` 5L DF2) | `peasantsmith/Inkling-2-Mini-exl3-4.0bpw`, `131K Q8 KV` (`21.4 GiB`) | **`0.8800`** (`+0.0013`, **`96.83%`** top-1) | **`226.9`** (`cmxu3rz54000ro9015huj93wa`) / **`230.4`** (`cmxu3s6g4000uo90148yj5awu`) | Ultra-compact `524K Q4` fits in `24.6 GB`; SM120-native Basalt/vLLM run `2.5x-2.8x` faster. |
| *Quality-Gate Rejection: `Alexintosh/Frankengine`* | `thinkingmachines/Inkling-2-Mini` (`ingine-serve`) | **FAIL: `1.88-1.89`** (`+1.00`, `68-70%` top-1) | Rejected (0 submits) | Failed both 977-tok BF16 gold gate AND its own `ingine-validate` decode suite (`KL 3.121 / 51.5%`, repetition loops). |

*Set `INKLING_SM120_NVFP4_SPLITK=0` in Wave 2 launch scripts to avoid Triton JIT batch stalls. Toggling `INKLING_SM120_NVFP4_KV=1` on untouched official `thinkingmachines/Inkling-2-Mini` also fits full **1M context (`1,055,806` KV tokens, `1.01x` @ 1M) + Vision + DFlash2** on a single 32 GB card.

## Headline Results (Wave 1: 100% Weight-Lossless, 1x Water-Cooled RTX 5090, <= 575 W Cap, 200K BF16 KV)

| Benchmark | Concurrency | Throughput | TTFT | LocalMaxxing Run / Notes |
| --- | :---: | ---: | ---: | --- |
| Greedy decode (`tools/bench_decode.py`, `reason` 256 tok) | 1 | **678.1 tok/s** | 88 ms | 8.17 ms/step, bit-exact SHA256 vs stock clocks |
| Greedy decode (`tools/bench_decode.py`, `reason` 1024 tok) | 1 | **631.5 tok/s** (633.1 peak) | 89 ms | 8.22 ms/step, bit-exact SHA256 (`bca1d17221889667`) |
| Greedy decode (`tools/bench_decode.py`, `code` 1024 tok) | 1 | **444.1 tok/s** | 89 ms | 8.63 ms/step, bit-exact SHA256 (`a646e0d726adebe7`) |
| LocalMaxxing `reasoning-v1` (`verified=true`) | 1 | **514.5 tok/s** | 95.7 ms | `cmx3uog3t001zpc01q81r5syn` (APPROVED, verified) |
| LocalMaxxing `code-v1` (`verified=true`) | 1 | **467.1 tok/s** | 94.7 ms | `cmx3uogw50022pc01u41njezn` (APPROVED, verified) |
| Local multi-stream `reasoning-v1` (non-LMX) | 4 | **1,082.7 tok/s** (1,249.0 peak) | 192.0 ms | Local multi-stream benchmark (LMX speed tests are `b=1` only) |
| Local multi-stream `reasoning-v1` (non-LMX) | 8 | **1,756.9 tok/s** (1,774.5 peak) | 289.3 ms | Local multi-stream benchmark |
| Local multi-stream `code-v1` (non-LMX) | 8 | **1,673.5 tok/s** (1,743.0 peak) | 198.9 ms | Local multi-stream benchmark |
| Local multi-stream `reasoning-v1` (non-LMX) | 12 | **2,209.7 tok/s** (2,362.9 peak) | 287.7 ms | Local multi-stream benchmark |
| LocalMaxxing 15-cell Inference Matrix (prefill) | 1 | **16,959 tok/s @ 32K** / **11,148 tok/s @ 128K** | 1.90 s / 11.54 s | [`cmx3ujjcv001bpc01alyyzvvv`](https://www.localmaxxing.com/en/inference-benchmarks/cmx3ujjcv001bpc01alyyzvvv) |

### KV-Cache Context Sweep (204,800 Lossless BF16 KV)

| Context Prompt | Output tok/s | TTFT | LocalMaxxing ID |
| ---: | ---: | ---: | --- |
| 16,384 tok | 344.0 tok/s | 140.7 ms | `cmx3uohk60025pc01tbgg1krb` |
| 32,768 tok | 357.8 tok/s | 196.1 ms | `cmx3uojxi0028pc010p3e7o8u` |
| 65,536 tok | 274.7 tok/s | 273.7 ms | `cmx3uokrs002bpc01objkubja` |
| 131,072 tok | 253.9 tok/s | 491.9 ms | `cmx3uor1u002epc01naywk13v` |
| 180,224 tok | 260.5 tok/s | 657.6 ms | `cmx3uorsn002kpc019i8b990f` |

## What This Overlay Optimizes

Every optimization in [`apply_sm120_turbo.py`](apply_sm120_turbo.py) and [`sm120_dflash_opt.py`](sm120_dflash_opt.py) is reversible and controlled via environment variables:

1. **SM120 FP8 DFlash2 Body, Conv, KV, and Selector Linears (`VLLM_SM120_DFLASH_BODY=fp8`)**
   - Quantizes all 33 DFlash2 drafter linear projections (5-layer draft body, gated conv projections, selector, and `_fused_kv_weight` split into `_context_kv_proj`) to FP8 at load time.
   - Uses a fused atomic split-K FP8 kernel (`_fp8_mm_fused_splitk_kernel`) for narrow-N projections and separate row-quantized FP8 GEMM for wide-N projections.
   - Because speculative verification is mathematically exact against the untouched target model, drafter quantization cannot alter target output distribution.
2. **SM120 NVFP4 DFlash2 `lm_head` + FlashInfer `batched_topk` (`VLLM_SM120_DFLASH_LM_HEAD=nvfp4`)**
   - Packs a dedicated NVFP4 copy of the drafter `lm_head` (`BN=128, BK=256, num_stages=3`, BF16 output) while leaving the shared target `lm_head.weight` completely untouched.
   - Replaces PyTorch `torch.topk` (35 us) with FlashInfer `batched_topk` (13.3 us) for draft argmax selection.
3. **Native SM120 Hardware MXFP8 MoE Kernel (`VLLM_SM120_MXFP8_NATIVE=1`)**
   - Replaces the software BF16-dequantization fallback on Inkling-2-Mini's MXFP8 coda-tail MoE experts with native SM120 `tl.dot_scaled(..., "e4m3")` tensor-core MMA (`1,641 GB/s`, saving ~60 us/step).
4. **Target Kernel Streaming & Launch-Overlap Polish**
   - **Single-dot `_qkv_bmm_kernel` fast path:** adds an `if b_lo == b_hi:` branch eliminating redundant split-batch masking (`1,575 GB/s`, saving ~17 us/step, bit-exact).
   - **Fused target `lm_head` + softcap + `org_vocab` slice (`_ll_gemm_softcap_kernel`):** folds `30.0 * tanh(x / 30.0)` and `org_vocab=200058` slicing directly into the lossless BF16 `lm_head` epilogue (`501.6 us` at OC clocks, `1,838 GB/s`, eliminating 3 full-vocab elementwise passes, saving ~19 us/step).
   - **`eviction_policy="evict_first"`** on `_expert_gemm` and `_ll_gemm_kernel` streaming weights so large single-use weight slabs do not thrash L2 activations and KV lines.
   - **Programmatic Dependent Launch (PDL) `gdc_launch_dependents()`** completed on `_expert_gemm`, `_mxfp8_gemm_native`, `_attn_res_row_kernel`, `_sconv_kernel`, and `_dflash2_grouped_conv_kernel`.
5. **Memory Budget & Long-Context Geometry**
   - Uses `VLLM_SCONV_TAIL=1` + `--compilation-config.max_cudagraph_capture_size=96` (0.27 GiB CUDA-graph overhead, keeping `c=1..12` inside captured CUDA graphs) to fit **205,422 lossless BF16 KV tokens** (`--max-model-len 204800`) inside 32 GB GDDR7.

## Ablation Progression (`tools/bench_decode.py`, Greedy `temp=0`, 1024 tok)

| Stage | `reason` (1024 tok) | `code` (1024 tok) | Step Time | Context / KV | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| Baseline vLLM + DFlash2 (`k=7`, stock clocks) | 504.5 tok/s | 339.8 tok/s | 10.00 ms | 204,800 BF16 | Upstream SM120 kernels + DFlash2 bugfixes |
| + Phase 1 (NVFP4 DFlash `lm_head`, FP8 DFlash body, PDL, FlashInfer `batched_topk`) | 561.7 tok/s (+11.3%) | 396.2 tok/s (+16.6%) | 9.21 ms | 204,800 BF16 | Target model untouched |
| + Phase 2 (Native MXFP8 MoE, single-dot QKV BMM, fused target `lm_head` softcap, `evict_first`, full PDL) | 580.3 tok/s (+15.0%) | 407.2 tok/s (+19.9%) | 8.96 ms | 204,800 BF16 | Target model untouched |
| + Safe Water-Cooled OC (`+300 MHz` core, `+5500` effective GDDR7, `<= 575 W` cap) | **631.5 tok/s (+25.2%)** | **444.1 tok/s (+30.7%)** | **8.22 ms** | 204,800 BF16 | Bit-exact greedy SHA256 vs stock clocks; 26-47 C |

### Rejected Alternatives (Measured Head-to-Head)

- **Built-in DSpark (`k=7`) vs DFlash2 (`k=7`):** DSpark measured 386.9 tok/s (`reason`) / 318.3 tok/s (`code`) / 359.0 tok/s (`reasoning-v1`) / 190,202 KV tokens. DFlash2 beat DSpark by **+33% to +55%** across every workload while freeing **+15K more lossless BF16 KV tokens**.
- **FP8 KV cache (262K / 343K tokens) vs Lossless BF16 KV (204,800 tokens):** Enabling FP8 KV added **+1.00 ms/step** (~41 tok/s slower at `c=1`) on Inkling-2-Mini's attention path. Lossless BF16 KV at 200K delivers both higher speed and zero KV quantization error.
- **Custom SM120a CUDA C++ (`nvcc 13.1 -arch=sm_120a`, `cvt.rn.f16x2.e2m1x2`) vs Triton `_expert_gemm`:** A cold-L2 multi-buffer CUDA-graph microbenchmark proved upstream Triton `_expert_gemm` already achieves **1,617 GB/s** (`w13`) and **1,525 GB/s** (`w2`) at stock clocks (86% to 95% of physical GDDR7 streaming bandwidth), confirming the NVFP4 MoE inner loop is hardware memory-bandwidth bound rather than codegen bound.

## Quality & Long-Context Verification Gate (`vllm-honest-bench`)

Verified end-to-end on the overclocked champion configuration (`204,800` lossless BF16 KV, `3,270 MHz` core / `16,551 MHz` GDDR7, `<= 575 W` cap):

| Check | Result |
| --- | --- |
| MMLU-1140 (letter-logit) | **79.12%** (902 / 1140, 0 errors) |
| GSM8K-200 (chat) | **98.0%** (invalid rate 0.010) |
| Golden answers | **14 / 14 PASS** |
| Format integrity & repetition census | **PASS** (max 1x across 265 words) |
| Agentic + multimodal suite | **4 / 4 PASS** (`tool_roundtrip`, `parallel_tools`, `json_schema`, `vision_input`) |
| Long-context cold / warm needle recall (16K) | **9/9 cold, 9/9 warm** (454.4 tok/s decode) |
| Long-context cold / warm needle recall (32K) | **9/9 cold, 9/9 warm** (418.5 tok/s decode, 0.156 s warm TTFT) |
| Long-context cold / warm needle recall (64K) | **6/6 cold, 3/3 warm** (478.2 tok/s decode, 8,877 tok/s prefill) |
| Long-context cold / warm needle recall (128K) | **6/6 cold, 6/6 warm** (411.8 tok/s decode, 8,996 tok/s prefill, 0.423 s warm TTFT) |
| Long-context cold / warm needle recall (184K) | **6/6 cold, 6/6 warm** (394.2 tok/s decode, 7,982 tok/s prefill) |
| Sustained GPU telemetry (17.5 min run, 351 s active) | Avg 432 W (575 W cap), SM avg 3,165 MHz, **max 47 C** |

## Quickstart

### 1. Tested Software Stack

- **GPU:** 1x NVIDIA GeForce RTX 5090 (32 GB GDDR7, SM120 Blackwell)
- **vLLM:** `0.34.1rc1.dev406+gb85d60658` (or newer Inkling-2-Mini build)
- **PyTorch / Triton / FlashInfer:** `torch 2.14.0+cu130`, `triton 3.8.0`, `flashinfer 0.7.6` (with `sm120f` cubins; set `FLASHINFER_DISABLE_VERSION_CHECK=1`)
- **DFlash2 base fixes:** apply [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm) (`apply_dflash2_patches.py`) first on a copied `vllm/` overlay directory so DFlash2 CUDA-graph capture, token-masking, and `VLLM_SCONV_TAIL=1` support are active.

### 2. Build the Patched Overlay

```bash
# Copy site-packages/vllm into a standalone overlay directory
export OVERLAY="$PWD/overlay_sm120_turbo"
mkdir -p "$OVERLAY"
cp -a "$(python -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).parent)')" "$OVERLAY/vllm"

# Step 1: Apply upstream DFlash2 bugfixes + VLLM_SCONV_TAIL=1 from inkling2-dflash2-vllm
python3 /path/to/inkling2-dflash2-vllm/apply_dflash2_patches.py --vllm-dir "$OVERLAY/vllm"

# Step 2: Apply SM120 Turbo lossless overlay from this repo
python3 apply_sm120_turbo.py --vllm-dir "$OVERLAY/vllm"
```

### 3. Serve at 200K Lossless BF16 Context

```bash
OVERLAY="$PWD/overlay_sm120_turbo" bash examples/serve_rtx5090_200k.sh
```

> **Tip (Warmup):** If measuring cold-start TTFT immediately after startup, send 2-3 cache-busted warmup prompts across 64 to 384 tokens so Triton JIT and FlashInfer caches finish compiling before timing.

### 4. Benchmark Deterministic Speed & Bit-Exactness

```bash
python3 tools/bench_decode.py --base-url http://127.0.0.1:8010 --model inkling-2-mini --max-tokens 1024
```

### 5. Optional Safe NVML Clock & GDDR7 ECC Tuning (`<= 575 W`)

`tools/tune_5090_clocks.py` sweeps GDDR7 memory offsets and graphics clock offsets via `nvmlDeviceSetClockOffsets` (P0 and P2), enforces the factory `<= 575 W` power limit and a `65 C` safety ceiling, verifies deterministic BF16 GEMM checksums at every step, and detects GDDR7 ECC retry plateaus automatically:

```bash
# Automated ECC-clean sweep (backs off for stability margin)
sudo python3 tools/tune_5090_clocks.py --sweep

# Or apply a known-good profile explicitly
sudo python3 tools/tune_5090_clocks.py --gpc 300 --mem 5500

# Read-only streaming bandwidth & telemetry check (no sudo)
python3 tools/tune_5090_clocks.py --check

# Reset to stock 0/0 offsets anytime
sudo python3 tools/tune_5090_clocks.py --reset
```

On our water-cooled RTX 5090, GDDR7 scaled linearly with zero ECC retries up to `+6000` effective (`1,836.6 GB/s`, +20.4% vs stock `1,525.6 GB/s`). Backing off to `+300 MHz` core / `+5500` effective memory (`3,270-3,300 MHz` core / `16,551 MHz` GDDR7, `1,812.4 GB/s`, +18.8%) produced bit-exact greedy SHA256 outputs while running at 26-47 C under sustained load.

## Repository Layout

- [`sm120_dflash_opt.py`](sm120_dflash_opt.py) - SM120 FP8 drafter body/conv/kv/selector kernels, NVFP4 drafter `lm_head` kernel, and FlashInfer `batched_topk` hook.
- [`apply_sm120_turbo.py`](apply_sm120_turbo.py) - Idempotent patcher applying the complete SM120 Turbo v2 overlay to a copied `vllm/` directory.
- [`examples/serve_rtx5090_200k.sh`](examples/serve_rtx5090_200k.sh) - Wave 1 100% weight-lossless serving script (204,800 BF16 KV, `CG=96`, DFlash2 `k=7`).
- [`examples/serve_rtx5090_wave2_1m_ciru_nvfp4kv.sh`](examples/serve_rtx5090_wave2_1m_ciru_nvfp4kv.sh) - Wave 2 Champion B serving script (1M NVFP4 KV, `1,163,352` tokens + Vision + DFlash2 `k=7`, `568.5 tok/s` R1).
- [`examples/serve_rtx5090_wave2_256k_bf16kv.sh`](examples/serve_rtx5090_wave2_256k_bf16kv.sh) - Wave 2 Champion A serving script (untouched official weights, `321,198` BF16 KV + Vision + DFlash2 `k=7`, `549.3 tok/s` R1).
- [`docs/WAVE2_CIRU_UVA_1M.md`](docs/WAVE2_CIRU_UVA_1M.md) - Full Wave 2 CIRU + THP UVA + FlashInfer `batched_topk` + `vllm#70473` build and ablation notes.
- [`tools/tune_5090_clocks.py`](tools/tune_5090_clocks.py) - Safe NVML clock-offset & GDDR7 ECC/bandwidth sweep utility (`<= 575 W` cap).
- [`tools/bench_decode.py`](tools/bench_decode.py) - Deterministic greedy decode speed, acceptance rate, step-time, and SHA256 probe.

## Related Repositories, Mirrors & Credits

- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Benchmark Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning`](https://huggingface.co/datasets/ronburgundyswanson/inkling2-sm86-sm120-lossless-tuning) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning) - Qwen4-35B-A3B SM86 & SM120 (1x RTX 5090 1M + Vision) tuning toolkit.
- [`TheInfamousJrod/inkling2-dflash2-vllm`](https://github.com/TheInfamousJrod/inkling2-dflash2-vllm) - Upstream DFlash2 vLLM bugfixes and SM86 (RTX 3090) serving recipe.
- [`TheInfamousJrod/inkling2-sm86-lossless-tuning`](https://github.com/TheInfamousJrod/inkling2-sm86-lossless-tuning) - Lossless SM86 (RTX 3090) tuning toolkit.
- [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) - Official base checkpoint.
- [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) - DFlash2 speculative draft model.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
