# Dory 2.0 benchmark

The test ran on this Surface Laptop Ultra with an NVIDIA RTX Spark N1X, driver 616.30, and 64 GiB of unified memory. The Rust engine and llama.cpp were native Windows ARM64 builds.

## Warm adaptive K switches

These tests run dory-rs with cuBLAS and CUDA Graph decode. Each request starts cold at K=1 and switches to K=4, with thinking off and a 64-token reply. The warm runs seed a matching K=4 state outside the timed request. The cold runs disable cache reads and writes. Each case uses three paired samples after warm-up. Switch time measures the target state lookup, restore, and any missing-token replay. The full request also includes the initial K=1 pass and output generation.

| Switch case | K=4 tokens reused | Warm tokens replayed | Cold / warm switch (ms) | Cold / warm full request (s) |
| --- | ---: | ---: | ---: | ---: |
| First token, 42-token prompt | 42 | 0 | 161 / <0.01 | 4.417 / 4.272 |
| First token, 2,127-token prompt | 2,127 | 0 | 2,383 / <0.01 | 7.896 / 5.507 |
| After two output tokens, prompt cached | 42 | 2 | 150 / 223 | 4.383 / 4.387 |
| After two output tokens, exact history cached | 44 | 0 | 162 / <0.01 | 4.433 / 4.221 |
| First token, long follow-up with prior turn cached | 2,087 | 40 | 2,818 / 164 | 8.355 / 5.606 |

Cold switches replay every token in the history at K=4. Every measured warm and cold pair returned the same token count and reply text. The short case with a two-token suffix used less replay work and had essentially the same full request latency. [Warm-switch measurements](benchmarks/n1x-warm-k-switch.csv)

## 256-token generation at K=2 and K=4

This sweep uses the same 42- and 2,127-token inputs as the 32-output-token test below. The near-limit prompt has 3,812 input tokens to leave room for 256 output tokens. Each configuration has one 32-token warm-up and three cold measured requests. Decode throughput counts the 255 steps after the first token decision.

dory-rs v0.1.2 uses cuBLAS, FP32 KV, and CUDA Graph replay with the experimental N1X GEMM disabled. The Dory-compatible llama.cpp build uses CUDA with all 53 layers offloaded, FlashAttention, and FP16 KV. Both use NVIDIA's 4B BF16 weights with thinking off. Timings exclude model loading and llama.cpp's separate tokenization request.

Each cell reports the dory-rs median followed by the llama.cpp median.

| K | Input tokens | Prefill (s) | Decode (tokens/s) | Full reply (s) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 42 | 0.102 / 0.221 | 23.62 / 23.72 | 10.924 / 10.974 |
| 2 | 2,127 | 1.301 / 1.597 | 22.82 / 23.42 | 12.515 / 12.513 |
| 2 | 3,812 | 2.726 / 2.396 | 21.36 / 23.30 | 15.040 / 13.351 |
| 4 | 42 | 0.150 / 0.394 | 15.98 / 14.96 | 16.147 / 17.411 |
| 4 | 2,127 | 2.016 / 2.280 | 15.22 / 14.91 | 18.839 / 19.394 |
| 4 | 3,812 | 4.236 / 3.768 | 14.52 / 14.82 | 21.869 / 20.989 |

All 36 timed requests returned the same 256-token reply with no prefix reuse. Full-reply latency was close at K=2 for the two shorter inputs. At K=4, dory-rs finished those requests 1.26 s and 0.56 s sooner, respectively. llama.cpp had lower full-reply latency for the 3,812-token input at both loop counts. [Medians and sample ranges](benchmarks/n1x-bf16-256.csv)

Set `DORY_CUBLAS_DLL` to the absolute path of your native CUDA 13 cuBLAS DLL and run [bench-prefix.ps1](scripts/bench-prefix.ps1) with `-CompareContexts -OutputTokens 256` and `-Loops 2` or `-Loops 4`.

## Short and long context at K=2 and K=4

The short prompt has 42 input tokens. The long-chat prompt has 2,127 tokens, and the longer version extends it to 4,036 tokens within the server's 4,096-token limit. Each cold request generates 32 tokens with no prefix reuse. The script checks prompt counts and exact reply text across the servers, rotates the prompt lengths each round, and measures three requests per configuration after one warm-up request per prompt size.

The Rust build uses cuBLAS, CUDA Graph decode, and FP32 KV. The llama.cpp build uses CUDA with all 53 layers offloaded, FlashAttention, and FP16 KV. Both use greedy decoding with thinking off. Prefill ends at the first token decision, and decode throughput counts the subsequent 31 steps. Full request times exclude model loading and llama.cpp's separate tokenization request.

Each cell reports the dory-rs median followed by the llama.cpp median.

| K | Input tokens | Prefill (s) | Decode (tokens/s) | Full reply (s) |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 42 | 0.103 / 0.201 | 23.57 / 21.27 | 1.441 / 1.660 |
| 2 | 2,127 | 1.273 / 1.337 | 22.73 / 20.75 | 2.667 / 2.791 |
| 2 | 4,036 | 2.648 / 2.556 | 21.57 / 21.43 | 4.131 / 4.046 |
| 4 | 42 | 0.154 / 0.383 | 15.06 / 13.97 | 2.243 / 2.605 |
| 4 | 2,127 | 2.101 / 2.580 | 14.41 / 13.93 | 4.306 / 4.815 |
| 4 | 4,036 | 4.420 / 4.325 | 13.67 / 13.75 | 6.753 / 6.575 |

dory-rs cut median reply latency by 13–14% on the short prompt and 4–11% on the 2,127-token prompt. llama.cpp had the lower median near the context limit at both loop counts, with overlapping reply-time ranges across the three samples.

Set `DORY_CUBLAS_DLL` to the native CUDA 13 cuBLAS DLL, leave `DORY_N1X_GEMM` unset, and run the [benchmark script](scripts/bench-prefix.ps1) with `-CompareContexts -Loops 2` or `-CompareContexts -Loops 4` and the llama.cpp binary and BF16 model paths.

## N1X BF16 tensor-core GEMM

The new MLP up-projection kernel uses double-buffered asynchronous copies, swizzled shared-memory tiles, and BF16 `mma.sync` with separate FP32 accumulators for the activation high and residual terms. It schedules nearby token tiles while the same weight panel is resident in L2. The fused server kernel sums the products, applies squared ReLU, and writes the two BF16 input planes for the down projection.

The isolated test used the actual BF16 MLP weights, generated FP32 activations, and rotated measurements over 19 CUDA-event trials of two launches each. The selected raw custom kernels matched the cuBLAS FP32 output bit for bit on both up-projection shapes. The cuBLAS numbers include its merge kernel so both paths write one FP32 output plane.

| Projection | Tokens | Bundled WMMA | Best exact custom | cuBLAS + merge |
| --- | ---: | ---: | ---: | ---: |
| 12,288 × 3,072 up | 544 | 3.722 ms | 1.211 ms | 1.327 ms |
| 12,288 × 3,072 up | 495, padded to 496 | 3.440 ms | 1.066 ms | 1.263 ms |
| 3,072 × 12,288 down | 544 | 2.277 ms | 1.661 ms | 1.115 ms |

The 128-output × 64-token tile with the fused epilogue took 1.092 ms at 544 tokens and 1.229 ms at 495 tokens. cuBLAS plus the same epilogue took 1.201 ms and 1.296 ms, respectively. These native CUDA-event medians used 17 paired trials on the checkpoint weights. Both BF16 output planes matched bit for bit, including the zero padding.

Loading the server's embedded PTX through the CUDA driver gave 1.161 ms versus 1.211 ms at 544 tokens and 1.021 ms versus 1.178 ms at 495 tokens. Both comparisons used the same paired test and passed the identical-output and padding checks.

The tested hybrid uses the 128 × 64 fused up-projection tile for long batches on the N1X and cuBLAS for the down projection. Set `DORY_N1X_GEMM=1` along with `DORY_CUBLAS_DLL` to enable the hybrid. [NVIDIA PTX matrix instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

| Recurrent loops | cuBLAS control | N1X hybrid | llama.cpp CUDA |
| ---: | ---: | ---: | ---: |
| 2 | 1.300 s | 1.324 s | 1.356 s |
| 4 | 2.081 s | 2.148 s | 2.595 s |

These are cold prefill medians over three requests after a warm-up pair. All runs used the same 2,127-token BF16 prompt and returned the same 32-token reply. The full prompt was faster with the cuBLAS control at both loop counts, so the custom route is opt-in.

## Custom CUDA prefill kernels

CUDA events on the earlier cuBLAS build at four loops measured 1.064 s in BF16 GEMM, 591 ms in gated delta updates, 414 ms in attention, 241 ms in product merging, and 199 ms in activation packing. Those were cumulative intervals over the four chunks of the 2,127-token prompt. The instrumented chunks took 2.837 s. Use the uninstrumented runs for request latency.

- The MLP up projection now merges its two FP32 outputs, applies squared ReLU, and writes the high and residual BF16 planes for the down projection in one kernel. A CUDA test compares the packed output bit for bit with the original three launches, including padding. [CUDA BF16 conversions](https://docs.nvidia.com/cuda/pdf/CUDA_Math_API.pdf#page=177)
- Batched gated delta computes decay and beta once per head and token. Four blocks per head then process independent value channels with the original four-lane reduction order. The isolated benchmark matched the original outputs and final FP32 state bit for bit.
- Batched attention shares 16-token FP32 KV tiles across eight query warps. In isolation it ran 2.00–2.21× as fast as the earlier split kernel across the four prompt chunks. Setting masked future values to NaN left the earlier outputs unchanged. Single-token decode still uses CUDA Graph replay.
- A custom tiled GEMM handles the 3,072 × 256 adapter expansion in large batches. Six experimental asynchronous tensor-core kernels were also timed. On a 544-token, 12,288 × 3,072 projection, the fastest experiment took 3.29 ms. cuBLAS plus the output merge took 1.18 ms, so the large projections still use cuBLAS in this configuration.

The CUDA servers ran the same BF16 long-chat workload with the same 32-token reply. Each result is the median of three requests after a warm-up pair. The dory-rs build used the optional cuBLAS path for large projections.

| Loops | CUDA server | Cold prefill | Cold HTTP request | Cached prefill | Cached decode | Cached HTTP request |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | dory-rs | 1.306 s | 2.643 s | 0.095 s | 23.87 tokens/s | 1.413 s |
| 2 | llama.cpp | 1.371 s | 2.726 s | 0.203 s | 22.99 tokens/s | 1.559 s |
| 4 | dory-rs | 2.134 s | 4.252 s | 0.155 s | 15.14 tokens/s | 2.218 s |
| 4 | llama.cpp | 2.727 s | 4.850 s | 0.322 s | 14.02 tokens/s | 2.509 s |

Four-loop dory-rs cold prefill fell 29.5% from the earlier 3.028 s median. All three four-loop samples fell between 2.130 s and 2.148 s.

## Cold prefill tuning

On the original two-loop prefill path, CUDA events on six sampled 64-token chunks measured **218.0 ms in BF16 GEMM out of 257.8 ms per chunk** on average. Attention took 8.8 ms and gated delta updates took 7.0 ms. The largest cumulative GEMM shapes were 12,288 × 3,072 and 9,216 × 3,072. Event markers add overhead, so these intervals rank the kernels and the clean HTTP runs measure latency.

The bundled CUDA path shares weight panels across 64 tokens in each GEMM tile. The optional cuBLAS path packs both BF16 activation terms into one GEMM and sums its two FP32 output planes in one kernel. It uses batches of up to 544 tokens. Both paths split long attention histories across warps, use subgroups for batched gated delta updates, and size a fresh session's KV allocation for the incoming prompt. They keep the BF16 weights and FP32 state.

To reproduce these runs, set `DORY_CUBLAS_DLL` to the absolute path of the native CUDA 13 cuBLAS DLL and use the [long-chat benchmark script](scripts/bench-prefix.ps1) with `-Loops 2` or `-Loops 4`. Warm-up prepares immutable model parameters and conditioning vectors for the chosen loop count. Cold requests start with empty KV and recurrent state. The bundled path also passes the CUDA parity tests with the variable unset. [cuBLAS compute types](https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t)

Each result is a median of three requests after one warm-up pair. Both CUDA servers used the same 2,127-token BF16 long chat. Warm requests reused 2,087 tokens. Both engines returned the same 32-token reply across both loop counts. Prefill ends at the first token decision. HTTP request time includes the whole reply.

| Loops | CUDA server | Cold prefill | Cold HTTP request | Cached prefill | Cached decode | Cached HTTP request |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | dory-rs with cuBLAS | 1.819 s | 3.162 s | 0.100 s | 23.84 tokens/s | 1.422 s |
| 2 | llama.cpp | 1.398 s | 2.741 s | 0.221 s | 22.19 tokens/s | 1.625 s |
| 4 | dory-rs with cuBLAS | 3.028 s | 5.129 s | 0.158 s | 15.08 tokens/s | 2.231 s |
| 4 | llama.cpp | 2.745 s | 4.889 s | 0.308 s | 13.76 tokens/s | 2.571 s |

Two-loop dory-rs cold prefill fell from 7.285 s to 1.819 s, reducing the gap with llama.cpp from 5.754 s to 0.421 s. Four-loop cold prefill fell from 11.611 s to 3.028 s. The three four-loop samples ranged from 3.017 s to 3.077 s.

## BF16 decode kernel tuning

CUDA events on the original two-loop graph measured median per-token intervals of **60.160 ms for BF16 matvec**, **14.478 ms for attention**, and **0.177 ms for KV append** across 31 decode steps. The instrumented graph took 81.043 ms per step. Event nodes add overhead, especially across the many small projections, so use these samples to find hotspots and the uninstrumented runs to compare throughput. [CUDA event recording](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html)

Matvec accounted for the largest cumulative interval. Testing six replacements put the best matvec-only variant at 16.65 tokens/s versus 16.00 for the original in the tuning harness. Attention gave the larger speedup after optimization. Splitting the history into eight strips took cached decode from **16.54 to 23.32 tokens/s** in a separate tuning run. Adding the 256-thread matvec took it to **24.19 tokens/s**. These are medians of three runs after warm-up in the uninstrumented tuning harness, using the same long-chat cache and output limit. Both changes preserved the greedy token sequence.

The selected matvec streams BF16 weights through L2 and reduces each output row across eight warps with FP32 accumulation. For single-token attention, eight warps score disjoint history strips and merge their FP32 softmax states. The original single-warp calculation remains for histories shorter than 128 tokens. [CUDA kernels](src/dory_kernels.cu)

The uninstrumented Windows ARM64 release build reran the same BF16 prompt at two loops. Each row is the median of three requests after a warm-up pair. Both servers reused 2,087 of 2,127 prompt tokens on cached requests and produced the same 32-token reply.

| CUDA server | Cold prefill | Cached prefill | Cached decode | Cached HTTP request |
| --- | ---: | ---: | ---: | ---: |
| dory-rs, tuned kernels and graph replay | 7.285 s | 0.181 s | **24.05 tokens/s** | **1.483 s** |
| llama.cpp CUDA | 1.531 s | 0.189 s | 22.73 tokens/s | 1.584 s |

The optimized Rust server decoded at 24.02–24.10 tokens/s across the cached samples. Its median was 5.8% above llama.cpp on this workload. llama.cpp still processed the cold prompt faster.

## CUDA Graph decode replay

This reran the 2,127-token BF16 follow-up at two loops. Both servers reused 2,087 tokens on the cached requests and produced the same 32-token reply. Each result is a median of three requests after a warm-up pair. The graph-on decode measurement includes capture and instantiation. The eager run uses the same dory-rs binary with `DORY_CUDA_GRAPHS=0`.

| CUDA server | Cold prefill | Cached prefill | Cached decode | Cached HTTP request |
| --- | ---: | ---: | ---: | ---: |
| dory-rs, eager decode | 7.075 s | 0.179 s | 14.98 tokens/s | 2.265 s |
| dory-rs, graph replay | 7.303 s | 0.174 s | 17.60 tokens/s | 1.952 s |
| llama.cpp CUDA | 1.478 s | 0.228 s | 22.42 tokens/s | 1.620 s |

Graph replay increased cached decode throughput by 17.5% and cut the full cached request by 13.8%. The table uses the llama.cpp measurements from the graph-on run. A repeat during the eager comparison reached 23.04 tokens/s and 1.556 s for the cached request.

## Long chat follow-up

Both CUDA servers used NVIDIA's 4B BF16 weights, two recurrent loops, and per-loop state. The follow-up had 2,127 input tokens and produced the same 32-token reply on both engines. Each warm run sent the first user turn, received `OK`, then sent the full history plus the follow-up. Each cold run sent that same follow-up with `cache_prompt: false`. Servers ran sequentially with one request at a time. Results are medians of three pairs after one warm-up pair.

| CUDA server | Prefix cache | Skipped prompt tokens | Prefill | Decode | HTTP request |
| --- | --- | ---: | ---: | ---: | ---: |
| dory-rs | Cold | 0 | 7.229 s | 14.9 tokens/s | 9.235 s |
| dory-rs | Warm | 2,087 | 0.176 s | 16.0 tokens/s | 2.133 s |
| llama.cpp | Cold | 0 | 1.507 s | 21.0 tokens/s | 2.988 s |
| llama.cpp | Warm | 2,087 | 0.203 s | 20.9 tokens/s | 1.692 s |

Prefix reuse skipped 98.1% of the input and cut Rust prefill by 41×. llama.cpp completed the warm request about 0.44 s sooner because it decoded faster. Server-reported prefill includes the first token decision. Decode throughput counts the subsequent 31 token steps. HTTP times cover the full follow-up request and exclude model loading, the seed turn, and external tokenization for llama.cpp.

Rust uses BF16 safetensors and FP32 attention caches. The baseline uses NVIDIA's [BF16 GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), FP16 attention caches, and FlashAttention. Build `llama-server` with `GGML_CUDA=ON` from the [Dory-compatible llama.cpp revision](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521). Then run the benchmark from the repo root.

```powershell
./scripts/bench-prefix.ps1 -LlamaServer './llama.cpp/build/bin/llama-server.exe' -LlamaModel './weights/Dory2-BF16.gguf'
```

The script starts each server on loopback and writes JSON samples to stdout. Its server logs go to `benchmark-local/` by default. The llama.cpp side receives the rendered Dory chat template as token IDs through `/completion`.

## One through four recurrent loops

A separate sweep used dory-rs v0.1.1 and the same llama.cpp CUDA build, prompt, and timing method. Each row is the median of three cold and three cached requests after a warm-up pair. Across the sweep, each follow-up had 2,127 input tokens and generated 32 tokens. Both engines reused 2,087 tokens in every cached run.

| Loops | CUDA server | Cold prefill | Cached prefill | Cached decode | Cached HTTP request |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | dory-rs | 4.958 s | 0.122 s | 21.0 tokens/s | 1.620 s |
| 1 | llama.cpp | 1.041 s | 0.138 s | 31.7 tokens/s | 1.124 s |
| 2 | dory-rs | 7.374 s | 0.186 s | 14.4 tokens/s | 2.349 s |
| 2 | llama.cpp | 1.557 s | 0.190 s | 21.9 tokens/s | 1.608 s |
| 3 | dory-rs | 9.685 s | 0.244 s | 11.0 tokens/s | 3.060 s |
| 3 | llama.cpp | 1.708 s | 0.212 s | 18.1 tokens/s | 1.941 s |
| 4 | dory-rs | 11.611 s | 0.292 s | 9.2 tokens/s | 3.695 s |
| 4 | llama.cpp | 2.634 s | 0.277 s | 14.3 tokens/s | 2.445 s |

Pass `-Loops 1`, `-Loops 2`, `-Loops 3`, or `-Loops 4` to the [benchmark script](scripts/bench-prefix.ps1) to select the recurrent depth on both servers. These runs measure latency and throughput on a fixed prompt.

### Initial optimization experiments

At two loops, the v0.1.1 release needed roughly 22 decode tokens/s to match the 1.61 s cached request on this workload. The code and llama.cpp logs pointed to three candidates for profiling.

- **Prefill projections.** The release batched 64 tokens and ran two BF16 WMMA products per tile to approximate FP32 inputs. See the cold prefill tuning results above. [CUDA kernels](src/dory_kernels.cu)
- **Decode dispatch.** The two-loop eager path launched 961 kernels per token from the host, excluding memory copies. See the replay benchmark above. [Device execution](src/model/device.rs)
- **Long-context attention.** The release scanned past tokens serially with one warp per query head. See the decode kernel tuning results above. [Attention kernel](src/dory_kernels.cu)

Doubling the prefill chunk size from 64 to 128 with the original kernels increased median cold prefill from **7.379 s to 7.930 s**. Each build ran the same 2,127-token BF16 prompt at two loops with caching disabled and a one-token output limit. Each median used three samples after warm-up. Both builds returned the same first token.

## Short chat

The workload was one request at a time with two loops, greedy decoding, a 4,096-token context limit, and a fresh per-loop cache on every request. The prompt asked for the integers from 1 to 100 as a comma-separated list. After applying Dory’s chat format, all engines received the same 42 prompt tokens and generated 32 tokens. The timings exclude model loading and one warm-up request. Prefill duration includes the first token decision. Decode throughput counts the 31 subsequent token steps.

| Engine | Prefill | Decode |
| --- | ---: | ---: |
| dory-rs CPU | 5.78 s | 7.24 tokens/s |
| dory-rs CUDA, previous projection-only backend | 4.42 s | 9.12 tokens/s |
| dory-rs CUDA, batched prefill and device caches | 0.154 s | 22.22 tokens/s |
| llama.cpp CPU | 13.27 s | 2.55 tokens/s |
| llama.cpp CUDA | 0.11 s | 22.45 tokens/s |

Each row is the median of three measured requests. The new CUDA run produced the same completion text and token count as the earlier runs. It cut prefill by about 29× and increased decode throughput by 2.44× relative to the previous Rust CUDA backend. The new CUDA runs used the existing HTTP server on the same PC.

Rust used NVIDIA’s BF16 safetensors, FP32 attention caches, and 20 Rayon worker threads. The new CUDA backend batches projections in chunks of up to 64 prompt tokens and keeps attention KV, convolution history, and Gated DeltaProduct state on-device. The CPU and previous projection-only CUDA results used token-by-token prefill. Both llama.cpp builds used NVIDIA’s BF16 GGUF, FP16 attention caches, batched prefill, and a persistent eight-thread pool. The CPU build targeted ARMv8.6-A with dot-product and BF16 enabled. Its separate warmed 20-thread sample reached 1.69 tokens/s. The native Windows ARM64 CUDA build used CUDA 13.4.92 targeting SM121a, with FlashAttention and CUDA graphs enabled. Its runtime log confirmed the RTX Spark N1X, two loops, and 53/53 layers offloaded. [NVIDIA’s pinned Dory 2 llama.cpp revision](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521)

## Published two-loop results on other devices

| Device | Engine and weights | Reported generation |
| --- | --- | ---: |
| NVIDIA L40S | vLLM, BF16 | 58.9 tokens/s [GetFlops](https://www.getflops.ai/benchmarks#what-does-each-extra-loop-cost-on-nvidia-dory20-4b) |
| Apple M5 Max | MLX, BF16 | 46 tokens/s [NetProjects](https://huggingface.co/netprojects/Nemotron-Labs-Dory2.0-4B-MLX-bf16) |
| NVIDIA DGX Spark | llama.cpp, Q8_0 | 35 tokens/s [GGUF author](https://huggingface.co/roman220220/Dory2.0-4B-GGUF-jang-imatrix#measured) |
| Apple M5 Pro | llama.cpp, DMix Q4_K_M | 55 tokens/s [GGUF author](https://huggingface.co/Me-Daniel/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF#which-machines) |

These are single-request reports with different prompts, timing methods, runtimes, and weight formats. The L40S test used roughly 400-word prompts and 256 output tokens. The M5 Max test generated 128 tokens. The local test used 42 prompt tokens and 32 output tokens.
