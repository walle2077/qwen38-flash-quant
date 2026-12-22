# Single NVIDIA A100 80GB PCIe Benchmark Records (`vLLM v0.35.0`)

All measurements below were collected on a single **NVIDIA A100 80GB PCIe** with **vLLM `v0.35.0`** (`PyTorch 2.14.0+cu132`, `FlashInfer 0.7.6.post1`), `Engram use_thp=true`, `128 GiB` native host CPU KV offloading (`--kv-offloading-backend native --kv-offloading-size 128`), **0 GiB expert offloading** (except the BF16 MTP-3 row where `5 GiB` UVA offload was the minimum required to boot), and `--language-model-only`.

## 1. MTP-3 Speculative Acceptance Rate & Task Decode Throughput

Measured on 3 fixed prompts (Python thread-safe LRU cache with TTL and `pytest`, PostgreSQL analytical window-function schema and query, async Python dataclass refactor with retry and semaphore) under default thinking mode with greedy decoding (`max_tokens=600`, `temperature=0.0`):

| MTP Variant | `model_extra_tensors` | Expert Offload | Context | MTP-3 Accept Rate | Mean Tok / Step | Per-Position (`p0 / p1 / p2`) | Python Coding Decode | SQL + Reasoning Decode | Code Refactor Decode |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| No MTP (text-only baseline) | — | 0 GiB | 128K | — | 1.00 | — | 79.6 tok/s | — | — |
| BF16 MTP-3 (`Intel` upstream) | 4.86 GiB | 5 GiB UVA* | 128K | 53.7% | 2.61 | `71.4% / 51.6% / 38.2%` | 76.6 tok/s (e2e) | — | — |
| Unclipped RTN INT4 MTP-3 (`absmax / 7.0`) | 1.39 GiB | 0 GiB | 64K | 47.2% | 2.41 | — | 131.2 tok/s | 121.6 tok/s | 147.1 tok/s |
| **25-Point `[-8, +7]` MSE INT4 MTP-3 (this checkpoint)** | **1.39 GiB** | **0 GiB** | **64K** | **54.0%** | **2.62** | **`72.0% / 51.5% / 38.6%`** | **140.4 tok/s** (TTFT 109.5ms) | **133.7 tok/s** (TTFT 76.9ms) | **160.5 tok/s** (TTFT 77.4ms) |

*\*On an 80 GB A100, the `4.86 GiB` BF16 MTP checkpoint cannot boot at 0 GiB offload even at 32K context (`77.50–79.25 GiB` cold footprint before KV cache). Enabling minimum `5 GiB` UVA offload allows booting, while PCIe expert transfers reduce multi-concurrency throughput by `63.1%` on `len8k` `c=8`.*

## 2. Standard Concurrency Benchmarks (`vllm bench serve`)

`len1k_c1` (`1,024` input / `1,024` output, concurrency `1`) and `len8k_c8` (`8,192` input, concurrency `8`) use `vllm bench serve` synthetic random-token prompts; `sharegpt_c1` and `sharegpt_c16` use natural `ShareGPT` prompts at concurrency `1` and `16` under default server generation settings:

| Configuration | `len1k_c1` out tok/s (`TPOT p50`) | `len8k_c8` out tok/s (`TPOT p50`) | `sharegpt_c1` out tok/s (`TPOT p50`) | `sharegpt_c16` out tok/s (`TPOT p50`) | GPU KV Capacity | Peak VRAM Used / Total |
|---|---:|---:|---:|---:|---:|---:|
| No MTP (`v0.35.0`, multimodal 128K) | 75.4 (12.6ms) | 150.8 (47.3ms) | — | 201.7 (52.1ms) | 144,869 tok | 80,616 / 81,920 MiB |
| No MTP (`v0.35.0`, text-only 128K) | 75.0 (12.6ms) | 151.4 (46.6ms) | 75.6 (12.2ms) | 190.6 (54.4ms) | 177,981 tok | 80,664 / 81,920 MiB |
| BF16 MTP-3 (5 GiB UVA offload) | — | 55.7 | — | 116.7 | — | — |
| Unclipped RTN INT4 MTP-3 (0 GiB offload, 64K) | 106.0 (8.9ms) | 108.3 (14.4ms) | 115.9 (8.1ms) | 234.7 (11.6ms) | 68,514 tok | 79,901 / 81,920 MiB |
| **25-Point MSE INT4 MTP-3 (0 GiB offload, 64K)** | **99.2 (9.6ms)** | **101.3 (15.0ms)** | **116.1 (8.1ms)** | **230.0 (10.9ms)** | **68,514 tok** | **79,901 / 81,920 MiB** |

*On synthetic random-token prompts (`len1k_c1` / `len8k_c8`), uniform token entropy minimizes draft-target agreement by construction; natural-language and coding prompts (`sharegpt` and Section 1) reflect `2.62 tok/step` MTP-3 acceptance.*

## 3. Interleaved 2×56K Host CPU KV Eviction & Recall Verification (64K Context, Greedy `temperature=0.0`)

Two independent 56K-token documents (exceeding single-session GPU KV capacity when held simultaneously) were queried sequentially to force eviction of Document A to the `128 GiB` host CPU KV pool and subsequent recall:

| Step | Prompt Tokens | Cached Tokens (Hit Rate) | TTFT | Decode Speed | Needle Exact Match |
|---|---:|---:|---:|---:|---|
| Document A (cold) | 56,238 | 0 (0.0%) | 7.81 s | 164.4 tok/s | Pass |
| Document B (cold, evicts A to CPU RAM) | 56,240 | 0 (0.0%) | 7.84 s | 176.2 tok/s | Pass |
| Document A (recalled from CPU KV) | 56,233 | 56,000 (**99.6%**) | **0.38 s** | **175.0 tok/s** | Pass |

## 4. Runtime Kernel Verification

`vLLM v0.35.0` startup backend log confirms all 48 main layers and MTP layer 0 execute natively on `MarlinExperts [w=int4, a=none]`:

```text
Backends selected for Qwen4ExpMTP:
  attention |     1 | QWEN4_EXP_QSA_TRITON           | model.layers.[0].self_attn
  attention |     2 | QWEN4_EXP_QSA_INDEXER          | model.layers.[0].self_attn.indexer.{raw_key_cache,compressed_key_cache}
  linear    |    16 | unquantized [w=bfloat16]       | model.{fc_embedding,fc_hidden,embed_tokens}, ...
  moe       |     1 | MarlinExperts [w=int4, a=none] | model.layers.[0].mlp.experts.routed_experts
```
