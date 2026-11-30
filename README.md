# InkDNA2

An independent C23 inference engine for Inkling 2 Mini on the AMD Radeon RX 6750 XT. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. [DASLab GSQ-RCO IQ3_S model](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

**Performance status.** The default rocBLAS `serve` configuration processed two 65,408-token prompts from empty context and returned 128 greedy tokens per request on the RX 6750 XT with DASLab IQ3_S. With batch 2,048, global Q8_0 and sliding FP32 KV, mean prefill was 386.88–387.35 tokens/s and mean decode was 25.13–25.18 tokens/s. The slowest windows measured 307.98 and 25.02 tokens/s respectively. End-to-end time was 175–176 s versus 224 s on the former 1,024-token default with fixed KV placement. The 500 prompt tokens/s target remains open. [64K API benchmark and commands](docs/benchmarks.md#full-64k-api-requests) · [Session handoff](HANDOFF.md) · [OpenCode comparison](#opencode): an installed llama.cpp server is currently faster on matched runs and needs investigation.

## Run

Install CMake 3.21 or newer, Ninja, pkg-config, a C23 compiler with `#embed` and the C23 standard headers, the HIP compiler and AMD runtime, and development headers for PCRE2, libcurl 7.85 or newer, OpenSSL, wide-character ncurses, libsoup 3.2 or newer, and json-c. The tested host compiler is GCC 15.3. On Ubuntu the API development packages are `libsoup-3.0-dev` and `libjson-c-dev`.

```sh
./build.sh
./build/inkdna serve
```

`build.sh` configures and builds with CMake and Ninja. You can also invoke them directly:

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

The build detects rocBLAS development files automatically. Use `INK_ROCBLAS=1 ./build.sh` to require rocBLAS or `INK_ROCBLAS=0 ./build.sh` for a native-only build. CMake accepts `-DINK_ROCBLAS=AUTO`, `ON` or `OFF`. Install the rocBLAS library data for gfx1030 to use rocBLAS on the target Radeon. `INK_KERNELS` can select a separate code object for experiments.

| Launch or preset | Total context | Maximum prefill microbatch | Global KV |
| --- | ---: | ---: | --- |
| `serve` with rocBLAS | 65,536 | 2,048 | Q8_0 with adaptive placement for decode |
| `serve` in a native-only build | 65,536 | 1,024 | Q8_0 |
| `64k` (`prompt` default) | 65,536 | 1,024 | FP32 |
| `64k-low-scratch` | 65,536 | 128 | FP32 |
| `64k-long` | 65,536 | 1,024 | FP32 with adaptive placement for decode |
| `64k-fast` | 65,536 | 4,096 | FP32 with adaptive placement and rocBLAS prefill |

InkDNA looks for `~/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` and downloads the 10.64 GiB DASLab model from Hugging Face if the file is missing. It reports progress, verifies the byte count and SHA-256, and installs the verified file atomically. An interrupted transfer starts over on the next attempt. Use `--model PATH` or `INK_MODEL` to select a local file directly. [Pinned DASLab model revision](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/tree/fd4373458329aca8f2e34bf05249c010fc5ccd19)

## Use the API

`inkdna` and `inkdna serve` start the same server on port **3987**.
With no explicit preset, the server uses packed-half prefill for global
attention, tiled Q8_0 decode with 384-key splits, and FP32 sliding KV. Builds
with rocBLAS use it for eligible prefill work when the batch capacity is at
least 512. The server places global KV in VRAM as space permits and maps any
remaining rows in system RAM. With rocBLAS, it moves the global cache to VRAM
before decoding a request that would use mapped host rows. After migration,
the server reloads the engine at the start of the next request. Use `--gpu-kv`
to place the full cache in VRAM at startup, or `serve 64k` for FP32 global KV.
[Placement and timings](docs/benchmarks.md#full-64k-api-requests)

In a terminal the ncurses dashboard shows server status, active, queued, and
completed request counts, and a listener summary by interface and port, such as
`Listening on loopback, port 3987`. The inference panel shows prefill or decode
progress, the current KV position, the configured prefill batch limit, and the
precision and placement of the global and sliding caches. Color terminals use
red panel borders, cyan host and prefill charts, and red GPU and decode charts.
Warnings appear in yellow and errors in red. Enlarge a small terminal to see
more panels and interfaces. Press Ctrl+C to stop the server.

The hardware and throughput charts sample about twice per second, with the
newest sample on the right. Hardware charts use a 0–100% scale, with RAM
and VRAM charts showing the fraction used. Throughput charts scale to
each phase's visible peak. A dot marks zero and a gap marks an unavailable
sample. Current readings show `n/a` when unavailable.

**Recent** shows the inference rate for the latest sampling interval.
**Req avg** uses elapsed time for each phase of the current or most recent
request, including event-loop and streaming waits between inference calls.
It counts sampled output tokens for decode. **Infer avg** times prompt
submissions and single-token decode steps, including sampling for those steps.
The first output token comes from prompt logits. The inference decode rate
starts after the first single-token submission. KV migration before decode
has its own status and falls outside the rates.

The diagnostics panel prioritizes server warnings and errors. Listener
warnings identify the interface, port, and IP family. When stderr points at a
terminal the panel also shows recent engine and runtime messages. Fatal errors
print after terminal restoration. With redirected input or output the server
runs headless and logs listener URLs and diagnostics to stderr.

The server listens on IPv4 and IPv6 loopback. At startup it also listens
on the Tailscale IPv4 and IPv6 addresses assigned to `tailscale0`.
Use `--localhost-only` to restrict the server to loopback. Set
`INK_API_KEY` to require `Authorization: Bearer …` or `x-api-key`.
With an unset key, clients that can reach the listener can use the API.

| Client | Base URL | Model |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:3987/v1` | `inkling-2-mini` |
| Anthropic | `http://127.0.0.1:3987` | `inkling-2-mini` |

OpenAI clients can use `POST /v1/chat/completions` or
`POST /v1/responses`. Anthropic clients can use `POST /v1/messages` and
`POST /v1/messages/count_tokens`. `GET /v1/models` and
`GET /v1/models/inkling-2-mini` return Anthropic model metadata when
`anthropic-version` is present. `GET /health` reports readiness.
Use the matching Tailscale address as the host when connecting remotely.
[OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) · [Anthropic Messages streaming](https://platform.claude.com/docs/en/build-with-claude/streaming)

```sh
curl http://127.0.0.1:3987/v1/models
curl -N http://127.0.0.1:3987/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain DNS caching."}],"stream":true}'
curl -N http://127.0.0.1:3987/v1/messages \
  -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"inkling-2-mini","max_tokens":256,"messages":[{"role":"user","content":"Explain DNS caching."}],"stream":true}'
```

Each request supplies its full text and tool history. For Responses, send
`store: false` and replay prior output items in `input`. All three generation
endpoints return JSON by default and use server-sent events with
`stream: true`. Clients execute their function tools and send back the
results. The API supports automatic function selection and `tool_choice: none`.
It serves text and client-side functions. Hosted tools, multimodal inputs,
response storage, and schema-constrained decoding are outside its current
scope. Chat Completions includes Inkling's thinking in `reasoning_content`.
Messages and Responses return visible text and tool calls.

The engine runs one inference request at a time and queues up to eight
more. Each request starts with fresh context. Run the HTTP smoke test
against a running server with `python3 tests/test-api.py`.

### OpenCode

Copy [opencode.json.example](opencode.json.example) to `opencode.json` in your
workspace or merge it into your existing OpenCode 2 configuration. Set
`INK_API_KEY` in OpenCode's environment if the server requires it.

New sessions default to `inkling-quick`. It asks Inkling to group related
reads, run one focused verification pass, and finish when the task is done.
Inkling defaults to `minimal` reasoning. OpenCode allows up to 64 model steps
per user turn with this agent and reserves the final step for a summary, and
responses can use up to 32,768 output tokens. Tighter limits cut tool calls
short in earlier sessions. Choose `inkling-quick` explicitly in an existing
session. For work that needs deeper reasoning, choose `build` and the `high`
variant:

```sh
opencode run --agent build --model 'inkdna/inkling-2-mini#high' 'Your task'
```

**Current comparison.** On matched OpenCode workloads the installed ROCm
`llama.cpp` server below is faster than this engine and should be
investigated. It uses the same GGUF, model alias and endpoint as this
example. Check its actual prompt reuse in the server logs before attributing
the gap:

```sh
llama serve -m "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --host 127.0.0.1 --port 3987 --alias inkling-2-mini \
  -c 65536 -np 1 -b 2048 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek --reasoning-effort minimal --cache-prompt
```

[OpenCode agents and step limits](https://opencode.ai/docs/agents/#steps) ·
[Model settings and variants](https://opencode.ai/docs/models/#variants) ·
[llama.cpp comparison](HANDOFF.md#llamacpp-comparison) ·
[Website session timings](docs/benchmarks.md#opencode-website-sessions)

## Test a local prompt

Use `inkdna prompt` for plain output on stdout and `--file -` to read
from stdin. Use `--raw` for base completion and `--temperature 0` for
greedy generation. Run `./build/inkdna --help` for all options.

```sh
./build/inkdna prompt 64k -p 'Write a minimal HTML page with the title Hello.'
./build/inkdna prompt 64k-low-scratch --file prompt.txt -n 128
```

The context size counts both prompt and generated tokens. Generation stops at the context limit. With the default `prompt` settings, the weights stay on the GPU and excess FP32 full-attention cache rows are mapped from RAM. Use `--adaptive-kv` to move the full KV cache to VRAM before a generation that would use mapped cache rows. `--gpu-kv` places the entire cache in VRAM from startup. Placement changes retain the original packed weights and the selected KV precision.

## Q8_0 global KV

`serve` enables Q8_0 by default. With other presets, pass `--q8-kv` to store global attention keys and values in 32-element
Q8_0 blocks. Sliding-window KV remains FP32. At 65,536 positions
the eight global visits use 1.0625 GiB of packed KV, compared to
4 GiB in FP32. The option works with the default placement,
`--adaptive-kv`, and `--gpu-kv`. With optional rocBLAS prefill,
global attention expands bounded groups of KV heads into shared
workspace for the score and value GEMMs.

Set `INK_Q8_EXPAND_ONCE=1` to reuse each expanded global head group
across the query slices in a prefill batch. Set `INK_Q8_DECODE_TILE=1`
to use the four-key wave32 global decode kernel with fused relative
scores. Both options require `--q8-kv`. With tiled decode,
`INK_Q8_DECODE_SPAN` accepts multiples of four from 128 through 512.

For global prefill experiments, `INK_Q8_ATTN_F16=1` enables
half-input rocBLAS attention and `INK_Q8_FLASH_F16=1` selects
native packed-half flash attention. Both retain FP32 accumulation
and require `--q8-kv`. The rocBLAS option also requires
`--blas-prefill`.
[Timing and parity results](docs/benchmarks.md#packed-half-global-prefill-experiments)

## Optional FP32 BLAS prefill

With rocBLAS development files and the applicable RDNA2 kernel library installed:

```sh
INK_ROCBLAS=1 ./build.sh
./build/inkdna prompt 64k-fast --file large-prompt.txt -n 128
```

This uses FP32 BLAS for large dense and expert projections and qualifying full and sliding-window attention slices. The custom kernels handle smaller workloads and generation.

For rocBLAS expert prefill, set `INK_EXPERT_TRANSPOSE=1` to unpack weights directly into the layout used by GEMM and `INK_EXPERT_COMPACT=1` to reduce padding by grouping experts with similar routed token counts. Both options apply to eligible batches of at least 512 tokens and use FP32. Set `INK_PROFILE_EXPERTS=1` in a separate profiling run to measure unpack, gather, GEMM and scatter time. [Expert tuning and verification](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups)

## Verify and benchmark

```sh
./build/inkdna test inference
./build/inkdna test quant
./build/inkdna bench --prompt-tokens 2048 --batch 1024 -n 128
./build/inkdna bench --file LICENSE \
  --prompt-tokens 65408 --batch 1024 -n 128 --report-every 1024 --decode-report-every 32
```

Both checks default to DASLab IQ3_S. The inference check uses fixed tokenizer and greedy completion fixtures from original InkDNA. The quantization check loads the original InkDNA checkout's GGML reference library. Set `INK_REF` to its built engine directory and `INK_MODEL` if your GGUF is stored elsewhere. [Reference fixture and commands](docs/benchmarks.md#daslab-inference-regression)

For fixed token workloads, pass `--prompt-ids PATH` and `--decode-ids PATH`
to `bench`. Both accept comma-separated or whitespace-separated token IDs.
See the [RedStrata replay recipe](docs/redstrata-attention.md#replay-the-published-token-ids)
for published workload hashes and commands.

See [engine internals](docs/architecture.md) for model execution, memory placement, and source attribution.

## License

InkDNA2 is licensed under [GNU GPL version 3 only](LICENSE). The ggml codebook constants retain their [MIT notice](LICENSE.ggml).
