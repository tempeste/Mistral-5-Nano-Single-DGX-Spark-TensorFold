# Mistral 5 Nano on one DGX Spark with TensorFold

![Mistral 5 Nano on one DGX Spark with TensorFold](docs/hero.png)

**8 conversations of up to 1,048,576 tokens (8.39M KV)** plus **native Pixtral 30-layer ViT vision** on a single NVIDIA DGX Spark (GB10 SM12.1, 121 GiB UMA, TP=1) with **two modes in one image**:
- **Default (Lossless weights):** Exact LBF11 BF16 dense/head + native MXFP4 routed experts (`~90%` of GB10's 215 GB/s lossless memory-bandwidth roofline).
- **Opt-in Turbo (`TF_NEMOCHONK_DENSE_FP8=1 TF_NEMOCHONK_W2_SPARSE=1 TF_NEMOCHONK_ADAPTIVE_TOPK=0`):** Per-128-weight FP8 on heavy dense projections (`cos = 0.99966`, keeping `lm_head`, attention, and router in BF16) + load-time transposed `W2^T` `ReLU²`-sparse MXFP4 MoE (`cos = 0.99936`, skipping ~65–75% of zero expert `W2` reads) + full exact top-10 routing.

## At a Glance (1× DGX Spark, TP=1)

| Metric | Stock TensorFold | Default Lossless (`rc10`) | Opt-in Turbo (`rc10`) | Notes |
| --- | ---: | ---: | ---: | --- |
| Context pool (`PRESET=8x1m`) | `8 × 256K` | **`8 × 1,048,576`** | **`8 × 1,048,576`** | `98.1 GiB` VRAM, `~13 GiB` free (`--no-drafts`; pass `VISION=1` if needed) |
| Interactive preset (`PRESET=8x400k`) | — | **`8 × 409,600`** | **`8 × 409,600`** | `79.1 GiB` VRAM Turbo w/ vision + batched MTP (`~29 GiB` free) |
| Native Vision (Pixtral 30-layer ViT) | Unsupported (CUDA) | **Supported (`--vision`)** | **Supported (`--vision`)** | Up to `1540×1540`, 4 images/req, zero idle scratch VRAM |
| Decode `C=1` (prose / code / JSON) | `26.0 tok/s` | **`39.1 / 49.6 / 58.7`** | **`50.2 / 63.1 / 74.2`** | Turbo peaks at **`74.6 tok/s`** (`68.9` low-think JSON) |
| Decode `C=8` (prose / code / JSON) | `109.8 tok/s` | **`131.4 / 175.4 / 178.9`** | **`162.6 / 190.5 / 230.1`** | Turbo `C=8` JSON wall: **`217.4 tok/s`** |
| Cold real-code prefill (`cached=0`) | `1,783–2,168` | **`2,782–3,010 tok/s`** | **`2,782–3,010 tok/s`** | Opt-in `TF_NEMOCHONK_LARGE_PREFILL=1` |
| Long-context recall (`100K`–`900K`) | — | **100% (`8/8` + 2-hop)** | **100% (`8/8` + 2-hop)** | Verified at `100K`, `200K`, `512K`, and `900K` |
| Agentic & real PR bugfix suite | `6/6` | **PASS** (`121.6s` SWE) | **2/2 PASS** (**`54.3s`** SWE) | Parallel tools, strict JSON, execution-graded PR `#7538` |

![Stock TensorFold vs rc9 on a single DGX Spark](docs/chart.svg)

![Decode by workload: default Lossless vs opt-in Turbo](docs/workloads.svg)

## Quick Start

### 1. Download the checkpoint

```bash
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ~/models/hf/NemoChonk-Nano-95B-A7B-Preview
```

### 2. Build the container image

```bash
docker build -t tensorfold-mistral5-nano:rc10 .
```

### 3. Run a preset

```bash
# Default Lossless + 8 x 1,048,576 FP8 KV (8.39M KV tokens, --no-drafts, ~98.1 GiB VRAM, ~13 GiB free)
PRESET=8x1m ./start.sh

# Default Lossless + Fast Interactive + Native Vision (8 x 409,600 FP8 KV + batched MTP + --vision)
PRESET=8x400k TF_NEMOCHONK_LARGE_PREFILL=1 ./start.sh

# Opt-in Turbo + Native Vision (up to 74.2 C=1 / 230.1 C=8, full exact top-10 routing, ~79.1 GiB VRAM, ~29 GiB free)
PRESET=8x400k TF_NEMOCHONK_LARGE_PREFILL=1 \
  TF_NEMOCHONK_DENSE_FP8=1 TF_NEMOCHONK_W2_SPARSE=1 TF_NEMOCHONK_ADAPTIVE_TOPK=0 ./start.sh

# Single-stream 1M context + Turbo + Native Vision:
PRESET=1x1m-mtp TF_NEMOCHONK_LARGE_PREFILL=1 \
  TF_NEMOCHONK_DENSE_FP8=1 TF_NEMOCHONK_W2_SPARSE=1 TF_NEMOCHONK_ADAPTIVE_TOPK=0 ./start.sh

# Stop cleanly:
./stop.sh
```

> Set `VISION=0` to disable the Pixtral vision encoder (~3.1 GiB VRAM), or `TF_NEMOCHONK_KV_FP8=0` for pure BF16 KV cache (fits up to `8 × 256K` on 1× Spark).

## GB10 121 GiB UMA Safety Rules (Built into `start.sh`)

DGX Spark shares 121 GiB unified memory between CUDA and Ubuntu. `start.sh` enforces:
1. `--memory=112g --memory-swap=112g --oom-score-adj=900` (reserves `>= 9 GiB` outside the container for kernel/SSH/driver pinned allocations).
2. `TENSORFOLD_MEMORY_RESERVE_GIB=8` and `MEM_FLOOR_GIB=10` (preflight aborts if `MemAvailable < 10 GiB`).
3. 1-second host watchdog (`uma_watchdog.sh`) that stops the container immediately if `MemAvailable < 4096 MiB`.
4. Never sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Upstream Contributions in `ashhart/TensorFold`

- [PR #11343](https://github.com/ashhart/TensorFold/pull/11343) (**merged**): parse leading Mistral `[TOOL_CALLS]` without `[THINK]`
- [PR #11342](https://github.com/ashhart/TensorFold/pull/11342) (**merged**): omit stray `[TOOL_CONTENT]` in Tekken v15 tool results (Server, Vulkan, MLX)
- [PR #11336](https://github.com/ashhart/TensorFold/pull/11336) (open): opt-in `TF_NEMOCHONK_IX_MMA_LONG_CTX=1` to keep DSA indexer MMA active at 1M context (>2.3× faster 512K/900K prefill)

## Verified Patches (`patches/`)

| Patch | Purpose |
| --- | --- |
| `002-fp8-kv-cache.patch` | Per-32-element OCP FP8 E4M3FN DSA KV cache (`TF_NEMOCHONK_KV_FP8=1`, `5,664 B/tok`, `cos = 0.999663`). |
| `003-ix-scores-1m-mma.patch` | Keeps DSA indexer Tensor Core MMA active at `--context 1048576` (`512K` >600s timeout → `263.0s`). |
| `004-lbf11-direct-mma-r8-16.patch` | Uses direct LBF11 MMA for `rows = 8..16` (eliminates 2.3× double-weight-read cliff). |
| `005-tekken-v15-results.patch` | Removes stray `[TOOL_CONTENT]` in Tekken v15 tool history (merged upstream in #11342). |
| `006-direct-mistral-calls.patch` | Parses leading `[TOOL_CALLS]` without `[THINK]` (merged upstream in #11343). |
| `007-batched-mtp-c8.patch` | Batches multi-slot MTP drafting (`f.draft_streams = true`, 1 MTP pass instead of 8 serial passes) + calibrated `width = 9..16` costs. |
| `008-opt-in-lbf11-head-mma.patch` | Opt-in fused LBF11 MMA `lm_head` for `8..16` greedy rows (`TF_NEMOCHONK_HEAD_MMA=1`, 16-row head `13.32 → 5.82 ms`). |
| `009-skip-folded-experts.patch` | Bit-exact skipping of zero-weight folded experts under `TF_NEMOCHONK_ADAPTIVE_TOPK=1` (0-ULP across 357,120 BF16 outputs). |
| `010-mtp-depth-calibration.patch` | Opt-in `TF_NEMOCHONK_MTP_DEPTH` (1–6) and `TF_NEMOCHONK_MTP_PROFILE` for GB10-calibrated solo MTP depth. |
| `011-shared-mtp-cap.patch` | Opt-in `TF_NEMOCHONK_BATCH_ONE=1` capping shared multi-stream rounds to 1 draft/stream so batched MTP always fires (`3.37 ms` avg). |
| `012-opt-in-large-prefill.patch` | Opt-in `TF_NEMOCHONK_LARGE_PREFILL=1` (`8,192`-row prefill chunks, `2,757–2,858+ tok/s` cold real-code prefill). |
| `013-gdp-one-row.patch` | Uses 1-output-per-warp LBF11 kernel for `GDP_QKVG` at `rows = 2..5` (0-ULP across 2,075,136 BF16 values, `+3.6%` solo `C=1`). |
| `014-lbf11-tiles.patch` | 40-register 12 KiB LBF11 MMA tile for narrower projections at `r=8..16` (0-ULP across 24.5M words, `-1.19 ms` on 16-row verify). |
| `015-gdp-batch.patch` | Batched multi-stream `gdp_dec` kernel (0-ULP across 256 cases, `-0.46 ms` / `-15.9%` on 16-row GDP decode). |
| `016-sparse-graphs.patch` | Enables multi-stream (`C=8`) and sparse long-context (`> 2,048` tokens) CUDA graph replay via 4,096-aligned `sparse_len` keys. |
| `017-packed-groups.patch` | Specializes small-row LBF11 split-K loops (`gate_down` `151 → 180 GB/s`, `latent_up` `126 → 141 GB/s`, 0-ULP across 26.7M words). |
| `018-gdp-staged.patch` | Pre-stages independent conv/gate inputs and parallelizes output norms in `gdp_dec` (`r=5` `1.16 → 0.92 ms`, `r=16` `2.41 → 2.12 ms`, 0-ULP across 768 cases). |
| `019-limit-staging.patch` | Restricts register staging at `r=8..16` to `shared_W1` and `DSA_QKV` to avoid register pressure on narrower tiles (`46.25 ms` `r=5`, `69.51 ms` `r=16`). |
| `020-transposed-w2.patch` | Opt-in `TF_NEMOCHONK_W2_SPARSE=1` (default `0`): transposes MXFP4 `W2` from `[L, I]` to `[I, L]` at load time (`cos = 0.99936`, zero extra VRAM) so 82% zero `ReLU²` neurons skip ~65–75% of `W2` reads. |
| `021-vector-w2.patch` | Vectorized `W2^T` sparse kernel (`r=5` `W2` `6.29 → 2.92 ms`, `r=16` `W2` `16.10 → 6.91 ms`, `-9.47 ms` whole 16-row graph). |
| `022-opt-in-dense-fp8.patch` | Opt-in `TF_NEMOCHONK_DENSE_FP8=1` (default `0`): per-128-weight FP8 on heavy dense projections (`cos = 0.99966`, `-1 GiB` VRAM), keeping `lm_head`, attention, and router in BF16. |
| `023-pixtral-cuda-vision.patch` | Native SM12.1 CUDA Pixtral 30-layer ViT vision encoder (`--vision`, images up to `1540×1540`, `2×2` patch merge, 2D RoPE, bidirectional FlashAttention, zero idle scratch VRAM), rebased from [`ashhart/TensorFold#11344`](https://github.com/ashhart/TensorFold/pull/11344) by `@cantkow`. |

## Detailed Benchmarks & Quality Verification

### Decode by Workload (`scripts/bench_workloads.py`, `rc9`, `PRESET=8x400k`)

| Workload | Lossless `C=1` off / low | Turbo `C=1` off / low | Lossless `C=8` off / low | Turbo `C=8` off / low |
| --- | ---: | ---: | ---: | ---: |
| **Prose** (continuous technical essay) | 39.1 / 37.8 | **50.2 / 47.5** | 131.4 / 140.3 | **162.6 / 174.1** |
| **Code** (TypeScript LRU cache) | 49.6 / 40.5 | **63.1 / 50.5** | 175.4 / 155.6 | **190.5 / 188.2** |
| **Structured JSON** (12 service configs) | 58.7 / 55.4 | **74.2 / 68.9** | 178.9 / 170.9 | **230.1 / 175.4** |

### Long-Context Recall & SWE PR Gate (`pingdotgg/t3code` corpus)

| Test | Lossless (`rc9`) | Opt-in Turbo (`rc9`) | Result |
| --- | ---: | ---: | --- |
| `100K` (`81K` tok) multi-needle + 2-hop | `34.1s` | `34.8s` | **`8/8` + 2-hop PASS** |
| `200K` multi-needle + 2-hop (BF16 / FP8 KV) | `175.7s / 94.6s` | — | **`8/8` + 2-hop PASS** (`6/6` padded) |
| `512K` (`434K` tok) multi-needle + 2-hop | `263.0s` | **`229.8s`** | **`8/8` + 2-hop PASS** |
| `900K` (`752K` tok) multi-needle + 2-hop | `540.8s` | **`501.1s`** | **`8/8` + 2-hop PASS** |
| Public 6-task agentic suite | `6/6` | **`6/6`** | **PASS** |
| Execution-graded `t3code` PR `#7538` (`23/23` tests) | `121.6s` (1/1) | **`54.3s` & `65.6s` (2/2)** | **PASS** |

## Credits

- **[Mistral AI](https://mistral.ai) & [NVIDIA](https://www.nvidia.com) (Nemotron Coalition):** For releasing `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano).
- **[Ash Hart / TensorFold](https://github.com/ashhart/TensorFold):** For building the native Zig/CUDA TensorFold engine (`tensorfold-nemochonk`), LBF11 lossless BF16 packing, and reviewing/merging our upstream fixes ([#11342](https://github.com/ashhart/TensorFold/pull/11342), [#11343](https://github.com/ashhart/TensorFold/pull/11343)).
- **[@cantkow](https://github.com/cantkow):** For authoring the SM12.1 CUDA Pixtral 30-layer ViT vision encoder in [`ashhart/TensorFold#11344`](https://github.com/ashhart/TensorFold/pull/11344), which powers native image input in this recipe (`023-pixtral-cuda-vision.patch`).
- **[MiaAI-Lab](https://x.com/MiaAI_lab):** For inspiring the `ReLU²`-sparse MXFP4 MoE (`W2^T`) + FP8 dense direction and the prose/code/structured-JSON decode benchmark split.
- **[Ping Labs (`pingdotgg/t3code`)](https://github.com/pingdotgg/t3code):** For the public TypeScript codebase used as our long-context corpus and execution-graded PR benchmark.
