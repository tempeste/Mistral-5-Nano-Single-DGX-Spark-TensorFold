# Mistral 5 Nano on one DGX Spark with TensorFold

![Mistral 5 Nano on one DGX Spark with TensorFold](docs/hero.png)

**8 conversations of up to 1,048,576 tokens (8.39M KV)** on a single NVIDIA DGX Spark (GB10 SM12.1, 121 GiB UMA, TP=1) with **100% lossless model weights** (exact LBF11 BF16 dense/head + native MXFP4 routed experts), FP8 KV cache, and 18 open CUDA patches.

## At a Glance (1× DGX Spark, TP=1)

| Metric | Stock TensorFold | This recipe (`rc8`) | Notes |
| --- | ---: | ---: | --- |
| Context pool (`PRESET=8x1m`) | `8 × 256K` | **`8 × 1,048,576`** | `98.1 GiB` VRAM, `~13 GiB` free (`--no-drafts`) |
| Interactive preset (`PRESET=8x400k`) | — | **`8 × 409,600`** | `77.1 GiB` VRAM, `~33 GiB` free (batched MTP) |
| Decode `C=1` (prose / code / JSON) | `26.0 tok/s` | **`39.1 / 49.6 / 58.7`** | Up to **`60.1 tok/s`** low-think reasoning |
| Decode `C=8` (prose / code / JSON) | `109.8 tok/s` | **`131.4 / 175.4 / 178.9`** | **`147.4 tok/s`** on warmed 5K+ real code |
| Cold real-code prefill (`cached=0`) | `1,783–2,168` | **`2,782–3,010 tok/s`** | Opt-in `TF_NEMOCHONK_LARGE_PREFILL=1` |
| Weights & KV precision | BF16 + MXFP4 | **Lossless weights + FP8 KV** | Set `TF_NEMOCHONK_KV_FP8=0` for pure BF16 KV |
| Quality & long-context recall | — | **100% recall to 900K** | Passes parallel tool-calling, strict JSON & real PR bugfix tests |

![Stock TensorFold vs rc8 on a single DGX Spark](docs/chart.svg)

![Decode by workload: prose, code, and structured JSON](docs/workloads.svg)

## Quick Start

### 1. Download the checkpoint

```bash
huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --local-dir ~/models/hf/NemoChonk-Nano-95B-A7B-Preview
```

### 2. Build the container image

```bash
docker build -t tensorfold-mistral5-nano:rc8 .
```

### 3. Run a preset

```bash
# Default: 8 x 1,048,576 FP8 KV (8.39M KV tokens, --no-drafts, ~98.1 GiB VRAM, ~13 GiB free)
PRESET=8x1m ./start.sh

# Balanced + Fast (recommended): 8 x 409,600 FP8 KV + batched MTP + opt-in 8192-row prefill (~77.1 GiB VRAM, ~33 GiB free)
PRESET=8x400k TF_NEMOCHONK_LARGE_PREFILL=1 ./start.sh

# Single-stream max speed + 1M context:
PRESET=1x1m-mtp TF_NEMOCHONK_LARGE_PREFILL=1 ./start.sh

# Stop cleanly:
./stop.sh
```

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

## Detailed Benchmarks & Quality Verification

### Decode by Workload (`scripts/bench_workloads.py`, `rc8`, `PRESET=8x400k`)

| Workload | `C=1` No-Think | `C=1` Low-Think | `C=8` No-Think (decode / wall) | `C=8` Low-Think (decode / wall) |
| --- | ---: | ---: | ---: | ---: |
| **Prose** (continuous technical essay) | 39.1 | 37.8 | 131.4 / 130.1 | 140.3 / 127.0 |
| **Code** (TypeScript LRU cache) | 49.6 | 40.5 | **175.4** / 163.9 | 155.6 / 141.5 |
| **Structured JSON** (12 service configs) | **58.7** | **55.4** | **178.9** / 171.6 | **170.9** / 149.6 |

### Long-Context BF16 vs. FP8 KV Gate (`pingdotgg/t3code` corpus)

| Context | KV Mode | Latency / Recall | Padded 6-Task Agentic Suite |
| --- | --- | --- | --- |
| Unpadded | BF16 / FP8 | `6/6` vs `6/6` | PASS |
| `100K` | BF16 / FP8 | `45.4s` vs `45.7s` (`34.1s` w/ `LARGE_PREFILL=1`), `8/8` multi-needle + 2-hop | `6/6` vs `6/6` |
| `200K` | BF16 / FP8 | `175.7s` vs `94.6s`, `8/8` multi-needle + 2-hop | `6/6` vs `6/6` |
| `105K` 4-turn | BF16 / FP8 | Turn 4 `2.6s`, memory integrity PASS | PASS |
| `512K` (`434K` tok) | FP8 + `003` | `263.0s`, `8/8` multi-needle + 2-hop | PASS |
| `900K` (`752K` tok) | FP8 + `003` | `540.8s`, `8/8` multi-needle + 2-hop | PASS |
| Execution-graded PR `#7538` | FP8 + `LARGE_PREFILL=1` | `121.6s`, `23/23` upstream tests PASS | PASS |

> **Note:** Vision is currently unsupported by `nemochonk/cuda` (text-only).
