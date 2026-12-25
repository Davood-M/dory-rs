# Dory 2.0 benchmark

The test ran on this Surface Laptop Ultra with an NVIDIA RTX Spark N1X, driver 616.30, and 64 GiB of unified memory. The Rust engine and llama.cpp were native Windows ARM64 builds.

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
