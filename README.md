# dory-rs

A small Rust inference engine and local chat server for NVIDIA Nemotron Labs Dory 2.0 4B. It loads NVIDIA's BF16 safetensors and tokenizer directly, supports 1 to 4 recurrent loops, and reuses conversation prefixes across requests. It runs on CPU and supports CUDA on Windows and Linux.

## Install on RTX Spark

Download the Windows ARM64 ZIP from [GitHub Releases](https://github.com/Davood-M/dory-rs/releases/latest). Extract the ZIP and double-click **Install Dory.cmd**. Setup installs under `%LOCALAPPDATA%\dory-rs`, downloads the 8.25 GB BF16 checkpoint directly from NVIDIA's Hugging Face repository, and starts the server at `http://127.0.0.1:8080/v1`. The package was tested on an RTX Spark N1X laptop with 64 GiB of unified memory and NVIDIA driver 616.30.

The server runs in the console. Press Ctrl+C to stop it. Run **Start Dory.cmd** in the installation folder to reopen it. The installer uses CUDA and two recurrent loops by default. To install with weights you already have, open PowerShell in the extracted folder.

```powershell
& '.\Install Dory.cmd' -CheckpointDirectory 'C:\path\to\weights'
```

Setup also accepts `-InstallOnly`, `-InstallDirectory`, `-Backend cpu`, and `-Port`. Install the NVIDIA display driver before running the CUDA build. The server executable includes the CUDA kernels and the installer uses the Windows PowerShell and curl already on the system.

## Build from source

Build with stable Rust and the linker for your target. Download the [NVIDIA BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/tree/d6a003a) with the Hugging Face CLI. The weights total about 8.24 GB.

```sh
cargo build --release --locked
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --revision d6a003a --local-dir weights --include config.json tokenizer.json model.safetensors.index.json "model-*.safetensors"
cargo run --release --locked -- weights "What is the capital of France? Answer in one word." 2 8 cpu
```

The arguments after the prompt set the loop count, output limit, and backend. They default to `1 32 cpu`. Pass `cuda` on Windows or Linux with a supported NVIDIA driver. The command-line prompt uses greedy decoding with thinking disabled.

The CUDA backend loads the NVIDIA driver from System32 on Windows or from `libcuda.so.1` on Linux and JIT-compiles the embedded PTX. Prefill uses shared-memory BF16 tensor-core tiles with FP32 accumulation. Single-token decode uses a BF16 matrix-vector kernel with one block per output row. Long histories use eight warps per attention head. Activations and recurrent caches stay on the GPU. Decode replays a CUDA Graph on drivers that support capture. A session captures its graph on the first decode step and again if its attention buffers grow. Set `DORY_CUDA_GRAPHS=0` to use individual kernel launches. If the driver cannot load the device-resident kernels, CUDA still accelerates large projections while the CPU handles the remaining operations. See the [local benchmark](BENCHMARK.md) for timings.

For faster prefill, set `DORY_CUBLAS_DLL` to the absolute path to an installed native `cublas64_13.dll` on Windows or set `DORY_CUBLAS_LIB` to an installed `libcublas.so.13` on Linux. Keep NVIDIA's companion DLLs in the same directory on Windows. On the RTX Spark N1X, also set `DORY_N1X_GEMM=1` to try the custom MLP up-projection kernel on long batches. It applies squared ReLU and packs the BF16 inputs for the down projection. The embedded kernels are the default and require only the NVIDIA driver.

## Linux ARM64 with CUDA

Build on DGX Spark or GB300 with stable Rust and the system C++ toolchain. The binary embeds CUDA 13.0 PTX and does not need `nvcc` at build or run time.

```sh
cargo build --locked --release
./target/release/dory-rs serve weights cuda 18080 2
```

If other models occupy VRAM on a Linux GPU, set `DORY_CUDA_WEIGHT_VRAM_MIB` to budget device memory for the BF16 matrices. Matrices beyond that budget use CUDA-mapped pinned host memory. A budget of `0` puts all BF16 matrices in host memory and needs about 8 GiB of host RAM. CUDA still uses VRAM for the working buffers and session state. Host-backed weights can reduce throughput.

For a persistent loopback server, install the binary and weights where [`packaging/linux/dory-rs.service`](packaging/linux/dory-rs.service) expects them, copy the unit into `~/.config/systemd/user/`, and run `systemctl --user enable --now dory-rs.service`. With systemd lingering enabled, the user service stays running after logout and starts at boot. The example uses host-backed weights and sets `DORY_CACHE_PROMPT=0` to disable cross-request prefix reuse for a shared gateway. The default server outside this unit leaves prefix caching enabled.

## Local server

```powershell
cargo run --release --locked -- serve weights cuda 8080 2
```

In a second PowerShell window:

```powershell
$url = 'http://127.0.0.1:8080/v1/chat/completions'
$messages = @(@{ role = 'user'; content = 'Name the first five prime numbers.' })
$body = @{ model = 'dory2'; messages = $messages; loops = 2; max_tokens = 32; enable_thinking = $false }
$first = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 5)

$body.messages += @{ role = 'assistant'; content = $first.choices[0].message.content }
$body.messages += @{ role = 'user'; content = 'What is the next one?' }
$next = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 5)
$next.choices[0].message.content
$next.usage.prompt_tokens_details.cached_tokens
```

The server binds to loopback and processes one request at a time. It serves `GET /health`, `GET /v1/models`, and non-streaming `POST /v1/chat/completions`. Include an optional system message followed by alternating user and assistant turns, ending with a user turn. The model ID is `dory2`. The server accepts up to 4,096 combined prompt and output tokens, including up to 512 output tokens. Use `max_completion_tokens` or `max_tokens` to set the output limit. The server uses greedy decoding (`temperature: 0`) and reports token counts and timing.

With the OpenAI Python SDK installed, set the base URL to the local server and use `local` as the SDK's API-key placeholder.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
reply = client.chat.completions.create(
    model="dory2",
    messages=[{"role": "user", "content": "Name the first five prime numbers."}],
    max_completion_tokens=256,
)
print(reply.choices[0].message.reasoning_content or "")
print(reply.choices[0].message.content)
```

### Adaptive loop depth

Set `loops` to the starting K for a request. To let the server increase K during that reply, send an `adaptive_loops` object.

```powershell
@'
{
  "model": "dory2",
  "messages": [{"role": "user", "content": "Write the integers from 1 to 100, separated by commas. Give only the list, with no explanation."}],
  "loops": 1,
  "adaptive_loops": {"max_loops": 4, "min_logit_margin": 2.0},
  "enable_thinking": false,
  "max_completion_tokens": 256
}
'@ | curl.exe -sS -H 'Content-Type: application/json' --data-binary '@-' 'http://127.0.0.1:8080/v1/chat/completions'
```

Choose `max_loops` between the starting K and 4, and use a nonnegative `min_logit_margin`. The server compares the two highest logits before emitting each token. If the difference is below the margin, it switches to `max_loops` once and keeps that depth for the rest of the reply. Dory conditions its recurrent blocks on total K. At a switch, the server can resume matching state cached at the target K, then process only the prompt or accepted tokens missing from that state.

To warm a later switch, send a fixed-depth request for the same prompt at the target K with `max_completion_tokens: 1`. `timings.adaptive_loops` reports the start and final K, how many tokens were emitted before the switch, the target-depth `reused_tokens` and `replayed_tokens`, and the replay cost. `usage.prompt_tokens_details.cached_tokens` reports reuse at the starting K. A switch before the first token is counted in prefill time. A later switch is counted in decode time.

### Thinking output

The chat server enables thinking by default at both fixed and adaptive loop depths. Send `"enable_thinking": false` for a direct answer. With the OpenAI Python SDK, pass that option through `extra_body={"enable_thinking": False}`. When you omit the completion limit, the server budgets 256 tokens with thinking enabled and 32 for a direct answer.

The trace appears in `choices[0].message.reasoning_content` and the final answer in `choices[0].message.content`. Both count toward the same completion token limit. If Dory runs out of tokens during the trace, the response returns the partial trace and empty `content` with `finish_reason: "length"`. Send the final answer as the assistant's `content` on follow-ups. Dory's default template omits earlier traces from the prompt. [NVIDIA Dory chat template](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/chat_template.jinja)

## Caching

Full-attention layers append FP32 keys and values. Gated DeltaProduct layers keep a fixed-size recurrent matrix per value head and a short convolution history. Each pass through the recurrent block has its own state. CUDA keeps it on the GPU.

Send the full message history on each follow-up. The server keeps one in-memory session per K and matches token IDs against the cached session at the requested depth. It can resume at the end of the cached history or restore a matching earlier checkpoint if the suffix diverges. Adaptive requests can save state at both depths. Set `"cache_prompt": false` to bypass cache reads and writes for a request.

## Development

```sh
cargo test --locked
cargo test --release --locked -- --include-ignored --test-threads=1
```

The ignored CUDA tests use the NVIDIA driver and the BF16 weights in `weights/`. The Windows ARM64 benchmark build used the `aarch64-pc-windows-gnullvm` toolchain and llvm-mingw. The Rust build embeds the PTX. After editing `src/dory_kernels.cu`, regenerate its PTX with CUDA 13.0.

```powershell
nvcc --use-local-env --std=c++17 --ptx -arch=compute_80 -O3 --fmad=false -o src/dory_kernels.ptx src/dory_kernels.cu
```

Run `./scripts/package-windows.ps1 -Binary ./target/aarch64-pc-windows-gnullvm/release/dory-rs.exe` after an ARM64 release build to create the installer ZIP and SHA-256 file in `dist/`. For a native MSVC build, pass `-Target aarch64-pc-windows-msvc` and the corresponding executable path.

See [BENCHMARK.md](BENCHMARK.md#256-token-generation-at-k2-and-k4) for the N1X comparison at K=2 and K=4 with 256 generated tokens. The Dory implementation follows the [NVIDIA NeMo AutoModel reference](https://github.com/NVIDIA-NeMo/Automodel/tree/main/nemo_automodel/components/models/dory2).

## License

Starting with v0.1.1, the engine is licensed under [MITNC 1.0](LICENSE). NVIDIA distributes the separately downloaded checkpoint under its [OpenMDW license](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16#license).
