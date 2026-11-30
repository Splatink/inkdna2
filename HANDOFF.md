# InkDNA2 handoff

Inkling 2 Mini is the target on the Radeon RX 6750 XT (12 GiB, Navi 22,
gfx1030 build target). Start with DASLab IQ3_S at
`~/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`. Keep the independent C23
engine and wave32 HIP kernels. The performance targets are at least
65,536 tokens of context, with 500 prompt tokens/s and 25 generated
tokens/s sustained as the context fills.

The top priority is [cross-request prompt prefix reuse](#top-priority-cross-request-prompt-prefix-reuse)
for OpenCode and other tool-using clients. Resume [sustained 64K prefill
throughput](#next-milestone-performance-experiments) after that, followed by
the [128K engine profile and launch menu](#following-milestone-128k-profile-and-launch-menu).
Use the current serving build and the tuned 64K results in the
[session checkpoint](#session-checkpoint) as controls. Follow the serving
promotion rule in [AGENTS.md](AGENTS.md). The recorded
[llama.cpp comparison](#llamacpp-comparison) is currently faster than this
engine on matched OpenCode workloads; investigate that gap alongside reuse.

```sh
./build.sh
./build/inkdna serve
./build/inkdna test inference
./build/inkdna test quant
```

The quant verifier requires a built original InkDNA reference checkout
(configurable with `INK_REF`). See [README.md](README.md) for presets.

## Current API serving baseline

First-run model setup is implemented in `inkdna`. It reuses the default
GGUF, fetches the pinned DASLab file when missing, and verifies its
size and SHA-256 before publication. Local overrides take precedence.
Run `inkdna` or `inkdna serve` for OpenAI and Anthropic clients on port
3987. The dashboard reports listeners, inference status and hardware
telemetry. The server binds loopback and any Tailscale IPv4 and IPv6
addresses present on `tailscale0` at startup. The binary embeds the HIP
kernels and also provides `prompt`, `bench`, `tokenize` and `test`.

Default `serve` with rocBLAS uses a 2,048-token batch, global Q8_0 and
sliding FP32 KV, packed-half global prefill and 384-key tiled decode. It
stages mapped host KV when the tail fits the staging buffer and moves
the global cache to VRAM before a decode that would use mapped host rows.
The next request reloads the engine after a migration. Native-only builds
use batch 1,024 and fixed KV placement by default. rocBLAS uses the
transposed, compact expert path for eligible batches and sorts the routed
rows before GEMM. The loop FFN sets the activation scratch bound at
50,816 FP32 values per batch token.
The recorded 64K CLI benchmark used a batch of 1,984 and moved global KV
to VRAM before decode.

OpenAI Chat Completions and Responses, and Anthropic Messages, support
streamed replies and client-side function tools. The
[OpenCode example](opencode.json.example) uses Chat Completions at
`http://127.0.0.1:3987/v1` with model ID `inkling-2-mini`. The API smoke
test covers stream framing, tool round trips, and fresh context between
requests. A live OpenCode run verified streamed reasoning and text.
[API configuration and smoke tests](README.md#use-the-api)

## Top priority: cross-request prompt prefix reuse

`job_start` in `src/server.c` calls `engine_reset` for every request, so
each OpenCode tool result triggers prefill of the full supplied conversation.
Keep the existing API. Match the new request's rendered token IDs against
the retained sequence and prefill only the suffix after a reusable boundary.
Start with one retained sequence in the existing single-request server.

1. Track tokens actually submitted to the engine, including decode tokens.
   A sampled tool or stop token can appear at the end of a reply without
   being submitted. Treat a prefix as reusable only when global KV,
   sliding-window KV, convolution history and the position for every visit
   match that boundary. For an exact repeat, preserve the matching logits or
   replay enough of the suffix to compute them. Fall back to fresh prefill
   when a valid boundary is unavailable.
2. Measure reuse through real tool histories, including how the chat
   template reserializes assistant tool calls and thinking. Cover appended
   history, exact repeats, edits, shortening, interleaved clients, canceled
   requests and adaptive KV migration. Preserve the reusable state across
   decode-to-prefill transitions where it fits. Track reload and restore
   separately if migration still requires rebuilding the engine.
3. Compare warm and fresh greedy logits, token IDs and tool round trips.
   Run `python3 tests/test-api.py` and matched multi-turn sequences at
   2K, 16K and near 64K. Record total prompt, prefix reused, suffix actually
   evaluated, prior context, batch, output length, cache precision, VRAM and
   host placement, phase windows, and end-to-end latency. Use server timings
   for prefill and first sampled token. OpenCode can record first output only
   after a complete tool call arrives. Promote the verified winner and keep
   the commands and results in [benchmarks.md](docs/benchmarks.md).

### llama.cpp comparison

**Current finding.** On matched OpenCode workloads the installed ROCm
`llama.cpp` server started with the command below is faster than InkDNA2 and
should be investigated. Do not assume a single cause. Check actual prompt
reuse in the llama.cpp logs, then compare its Q8_0 K and V on sliding
attention, flash attention, and the 512-token physical microbatch behind
`-b 2048` on matched runs. Record commands, timings and cache hits in
[benchmarks.md](docs/benchmarks.md) before drawing engine-level conclusions.

With port 3987 free, run the installed ROCm `llama` with the same GGUF and
OpenCode endpoint. The example configuration uses the alias below as its API
model ID.

```sh
llama serve -m "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --host 127.0.0.1 --port 3987 --alias inkling-2-mini \
  -c 65536 -np 1 -b 2048 -fa on -ctk q8_0 -ctv q8_0 \
  --jinja --reasoning-format deepseek --reasoning-effort minimal --cache-prompt
```

The installed build defaults to automatic GPU fitting and a 512-token
physical microbatch. llama.cpp applies its Q8_0 settings to both K and V,
including sliding attention. InkDNA2 uses FP32 for sliding attention.
Use the same OpenCode agent, model variant and task on both servers, and
check the actual prompt reuse in the llama.cpp logs.
[llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Next milestone: performance experiments

Sustain 500 prompt tokens/s as the default server fills its 64K context
while maintaining at least 25 decode tokens/s. The last prefill window
of 1,920 tokens took about 6.23 s at 308 tokens/s. The target budget is
3.84 s. Profile that window and reduce the cost of global attention and
expert GEMMs.

The [serving benchmark record](docs/benchmarks.md#serving-batch-and-kv-placement)
covers batches 1,024, 1,536, 1,984 and 2,048 at 2K and 16K. The 2,048-token
batch gave the lowest request times in that screen and needed migration
to sustain 25 decode tokens/s at 16K. The tighter arena preserved KV
staging after migration and reload in the two adaptive 16K trials.
The packed-half key-span and compact expert tile screens retained the
1,024-key span and the four-expert, 1,024-row rocBLAS tile.

At 64K, the current rocBLAS default returned identical 128-token streams
on two 65,408-token prompts from empty context. With global
Q8_0 and sliding FP32, the slowest prefill and decode windows were
307.98 and 25.02 t/s. End-to-end time was 175–176 s versus 224 s for
the former fixed-placement default. Reload raised the next 20-token
request's time to first token from 0.57 s to 1.74 s.
[Full serving comparison](docs/benchmarks.md#full-64k-api-requests)

Use the [64K CLI recipe](docs/benchmarks.md#coalesced-value-tiles-and-tuned-register-allocation)
and matched controls for each kernel change.

1. Profile the tuned late-context window with
   `INK_PROFILE_ATTENTION=1 INK_PROFILE_EXPERTS=1`. The earlier control
   spent 2.695 s in packed-half global attention, 86 ms in KV staging,
   49 ms in partial merging, and 2.473 s in expert work at positions
   63,488–65,408.
   The pitched-cache sweep found no late-context gain from alternate key
   spans. Test changes to the read kernel at the current 1,024-key prefill
   span and keep the 384-key decode split fixed. Compare merged FP32 outputs
   in the probe and live replay, and check logits and greedy IDs for changes
   to the reduction order.
   [Stage profile and replay recipe](docs/benchmarks.md#live-late-context-attention-replay-and-profiling)
2. Profile expert unpack and GEMM work in the late window with the tighter
   arena. The eight-expert tile consumed the staging buffer, and the
   1,536-row trial gained 0.4% on a short run while reducing staging
   capacity. Keep the transposed unpack and FP32 math when testing changes
   to expert buffer reuse. Record unpack and GEMM time, padded rows,
   and placement.
Run separate profiled and unprofiled trials. Screen with 2K and 16K prompts
and confirm with repeated 65,408-token prompts and 128 decode steps from
empty context. Keep fixed-ID and greedy runs separate. Record cache
precision, batch size, residency, phase averages and window rates, plus
the commands and revisions in [benchmarks.md](docs/benchmarks.md).
Verify inference against the same-file reference and run
`python3 tests/test-api.py` against the actual serving candidate. Make the
verified winner the default and remove older paths and options it
supersedes. Review the legacy `serve 64k` FP32 preset in that cleanup.

## Following milestone: 128K profile and launch menu

Add an engine profile with 131,072 tokens of total context, including
prompt and generated tokens. Verify full context coverage, inference
correctness, and KV and weight placement on the RX 6750 XT with the
DASLab IQ3_S GGUF. Record throughput as the context fills.

Let users select a profile with a command-line argument and launch it
directly. When `inkdna` runs with no arguments, show a simple profile
selection menu before launching the engine. Include the 64K and 128K
profiles in the menu and document both ways to select a profile.

## ncurses dashboard verification

On the RX 6750 XT with the default DASLab model, a PTY run exercised the
idle, prefill, and decode views. It shrank the terminal to 40×10, expanded
it again, and stopped the server with Ctrl+C. The active request started
with empty context and used 2,786 prompt tokens and 64 generated tokens,
with a 1,024-token prefill batch limit, global Q8_0 KV and sliding FP32 KV.
The displayed global placement was 25,195 VRAM tokens and 40,341 mapped
host tokens per visit for that run.

Build and run `./build/inkdna serve --localhost-only` in a terminal.
From another terminal run `python3 tests/test-api.py`. The smoke suite
passed with the dashboard active, including streaming and tool round trips
across all three API endpoints. To reproduce the warning during the smoke
test, start this in a separate terminal before launching the server:

```sh
python3 -c 'import socket; s = socket.socket(socket.AF_INET6); s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1); s.bind(("::1", 3987)); s.listen(); input("Press Enter to release IPv6 loopback")'
```

The test used IPv4 while the IPv6 warning stayed in the diagnostics panel.
The overview groups listeners by interface and port, and panel warnings
identify the affected IP family. Running with stdin redirected from
`/dev/null` logs the bind warning and its address to stderr. With both
loopback binds occupied, both errors were readable after terminal
restoration and in headless stderr. A missing GGUF and a HIP device
failure also printed their fatal messages after terminal restoration.

## Recorded baselines

| Engine | Prompt / decode tokens | Prefill batch | KV | Mean prefill | Decode |
| --- | ---: | ---: | --- | ---: | ---: |
| InkDNA2, FP32 sliding attention and expert BLAS | 65,408 / 128 | 4,096 | FP32 | 291.73 t/s | 16.92 t/s |
| Original InkDNA | 65,408 / 128 | 2,048 | Q8_0 | 290.81 t/s | 24.93 t/s |
| RedStrata, Tideglass Unbound v3 | 65,536 / 128 forced | 2,048 deployed setting | Q8_0 | 856.6 t/s | 36.48 t/s |

The two local records use matched prompt IDs and start from empty
context with the legacy Unsloth GGUF. The InkDNA2 run's first prefill
window reached 526.19 t/s and the final window reached 202.26 t/s.
It placed 8,469 MiB of weights in VRAM, with only 8,155 full-attention
KV positions per visit on device and 57,381 mapped to host memory.
The commands and revisions needed to replay these runs are in the
[historical benchmark record](docs/benchmarks.md#matched-original-engine-benchmark).
[InkDNA2 run log](docs/results/rdna2-64k-sliding-blas.txt)

The checker fails when any measured window misses its target, even
with full context coverage. The RX 6750 XT has 40 CUs and 432 GB/s
nominal memory bandwidth. This host's measured slot is PCIe 3.0 x16.
Use device versus mapped-host KV placement in interpreting timings.

RedStrata published the above 64K result on an RX 6700 XT (12 GiB),
Ryzen 7 5700X and 32 GiB RAM. It starts with fresh KV and a frozen
model-specific expert profile. Its 14.48 GiB mixed-quant weights use
mostly Q4 expert matrices and Q8 attention projections. The 64K result
has one observation per model and reports a whole-prompt mean. The
different weight files, token IDs, KV precision, CPU, GPU and decode
method leave the engine-only speedup unmeasured.
[RedStrata benchmark and protocol](https://github.com/0FL01/RedStrata/blob/main/docs/goals/2026-11-27-tideglass-unbound-v3.md)

## RedStrata reference work

Use DASLab IQ3_S to evaluate independent implementations of the
techniques behind RedStrata's throughput.

1. Use the pinned source trace of the Tideglass Unbound v3 single-token
   HIP path as the reference for dense Q8_0 global KV, exact compact
   sliding-window KV, and fused relative attention.
   [RedStrata attention trace](docs/redstrata-attention.md)
   [RedStrata KV deployment notes](https://github.com/0FL01/RedStrata/blob/main/docs/goals/2026-11-25-adaptive-global-kv/production.md)
2. Trace expert projections, routing, staging and admission, and CPU/GPU
   overlap. Inspect the documented speed options and isolate their
   effects with controlled runs where possible. Record VRAM residency,
   expert hit rates, host transfers, kernel timings, and launches.
   Tideglass v3 on RedStrata can reproduce the published benchmark and
   help attribute the gains. Pin the GGUF hash, HIP version, build
   flags, runtime arguments, and expert-profile provenance for those runs.
   [RedStrata build and settings](https://github.com/0FL01/RedStrata#run-inkling-2-mini)
3. Implement the measured improvements in InkDNA2 in C23 and wave32 HIP.
   Preserve expert selections, convolution history, relative attention,
   and loop messages. Check logits and greedy tokens against original
   InkDNA on fixed inputs and verify cache-precision changes explicitly.
   Use separate profiled runs for attribution and commit each verified
   milestone.

The first DASLab global Q8_0 run with staged host prefill and adaptive
decode migration reached all 65,536 positions. The 65,408-token prompt
averaged 239.01 t/s and 128 decode steps averaged 21.56 t/s.
Global attention accounted for 8.887 s in
the penultimate prefill window and 10.181 ms per decode step. The
opt-in `INK_Q8_EXPAND_ONCE=1` reuses expanded KV head groups across
query slices. `INK_Q8_DECODE_TILE=1` increased 16K decode from
25.38 to 26.63 t/s with the four-key wave32 kernel. At 64K, both
options together measured 240.77 t/s prefill and 24.97 t/s decode,
with the slowest decode window at 24.89 t/s. A subsequent
`INK_Q8_DECODE_SPAN=384` run measured 240.68 t/s prefill and
26.28 t/s decode. Its slowest decode window was 26.26 t/s, so
the sustained decode gate passed in that run. The prefill gate
remains open.
[Q8_0 benchmark record](docs/benchmarks.md#daslab-iq3_s-with-global-q8_0-kv)

## DASLab IQ3_S qualification

The 3.50 bpw GGUF is installed at the default path
`~/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11,425,259,648 bytes).
The engine stages BF16 embedding rows from the host-mapped GGUF and
supports all 15 tensor formats in the file, including IQ4_XS projections
and IQ4_NL and IQ3_S expert weights. Both verification scripts use
DASLab. The inference verifier matches original InkDNA's tokenizer
IDs, first greedy ID, and eight-token completion with the same GGUF
and FP32 KV.
[Reference fixture and verification](docs/benchmarks.md#daslab-inference-regression)

On the target GPU, verify the DASLab tensors and compare logits and
greedy tokens against a compatible reference loading the exact same file.

```sh
INK_ROCBLAS=1 ./build.sh
./build/inkdna test quant
./build/inkdna test inference
./build/inkdna prompt -p 'Explain DNS caching.' -n 1
```

[DASLab model card](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

For RedStrata comparisons, use fresh KV, the same prompt IDs and forced
continuation where available, a matched batch size and KV precision,
and aligned timing boundaries. Run repeated unprofiled trials at 2K,
16K and 64K. At 64K, aim to reach or exceed RedStrata's
published **856.6 t/s mean prefill and 36.48 t/s decode** with ordinary
autoregressive execution. Also enforce the project targets of 500 t/s
prefill and 25 t/s decode in the measured windows as context fills.
Report the benchmark as an absolute throughput comparison across
different GGUFs. An engine-only comparison requires a shared file.

If IQ3_S falls short, profile the slow windows, identify the largest
remaining bottleneck, implement and verify the next improvement, and
repeat the IQ3_S benchmark. Record commands, prompt length, prior
context, batch size, generation length, cache precision, VRAM and host
placement, and mean and window rates in the benchmark docs. Leave
other GPU workloads running.

## Session checkpoint

The recorded tuned DASLab IQ3_S CLI configuration used
`INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1`, the sixteen-query
packed-half kernel, and 384-key decode splits. The 64K recipe
starts from empty context with 65,408 prompt tokens, batch 1,984,
128 decode steps, global Q8_0 and sliding FP32 KV.
The tuned run reached 65,536 positions with fixed IDs at 382.01 t/s
mean prefill and 25.35 t/s mean decode. With greedy decode,
the means were 382.09 and 25.23 t/s. The slowest greedy prefill
and decode windows were 308.14 and 25.12 t/s. Both tuned runs
met the sustained decode target. The prefill target remains open.
[Current 64K recipe](docs/benchmarks.md#coalesced-value-tiles-and-tuned-register-allocation)

The live replay at positions 64,512–64,640 matched all 393,216
merged FP32 values between the tuned kernel and the eight-query
kernel at `bd2d8b7`. A pitched-cache synthetic probe against the
previous sixteen-query build measured a median of 19.612 ms versus
23.042 ms at 65,408 prior positions and 128 queries.

### Earlier measured configurations

The packed-half global prefill path now uses 16 query positions per
workgroup and linear Q8_0 cache addressing. Before the expert changes,
the DASLab `LICENSE` run started from empty context with batch 1,984,
65,408 prompt IDs, 128 forced decode IDs, global Q8_0 and sliding FP32 KV.
It reached 65,536 positions. Mean prefill and its slowest window were 321.35
and 259.18 tokens/s. Mean forced decode and its slowest window were
25.23 and 25.16 tokens/s. The 500-token/s prefill gate remains open.
[Matched runs and verification](docs/benchmarks.md#wider-packed-half-query-tiles-and-linear-cache-reads)

The DASLab 64K configuration that passed the decode gate uses
`INK_Q8_EXPAND_ONCE=1`, `INK_Q8_DECODE_TILE=1`, and `INK_Q8_DECODE_SPAN=384` with
`--q8-kv --adaptive-kv --blas-prefill`. It reached 65,536 positions,
averaged 240.68 prompt and 26.28 decode tokens/s, and passed the
25-token/s decode window gate. The minimum prefill window was
147.74 tokens/s. [Full run](docs/results/rdna2-daslab-q8-span384-64k.txt)

The shared-tile packed-half prefill path uses `INK_Q8_FLASH_F16=1`
in place of `INK_Q8_EXPAND_ONCE=1`. With empty initial context,
65,408 prompt tokens, batch 2,048, 128 greedy decode steps, global
Q8_0 KV and FP32 sliding KV, it averaged 312.32 prompt and 24.30
decode tokens/s. The slowest windows were 243.42 and 22.96 tokens/s.
The prefill improvement over the prior native kernel was 9.8% on
one full run per build. Both sustained targets remain open on
this path. A 1,200-token DASLab parity check matched prompt logits
bit for bit and matched the text from eight greedy tokens.
[64K command and benchmark record](docs/benchmarks.md#native-packed-half-flash-at-64k)

The shared-tile profile at `bd2d8b7` measured 3.452 s of global
attention and 3.296 s of expert work at positions 61,440–63,488.
The first window spent 0.081 s in global attention and 3.260 s in
experts. Both categories need further work to reach 500 prompt
tokens/s throughout 64K.
[Shared-tile profile](docs/benchmarks.md#profile-of-the-shared-tile-kernel)

The 64K half-input rocBLAS trial has a
[partial log](docs/results/rdna2-daslab-q8-f16-attention-64k-partial.txt)
of completed prefill windows.

The `experiment/packed-half-experts` branch saves the tighter loop
scratch bound and opt-in `INK_EXPERT_PACKED_HALF=1` expert tile.
A local port of `1b7e5ff` onto `76f9aff` fit on the target GPU
with the same weight residency and KV staging as the FP32 controls.
It averaged 365.74 t/s on 3,968 DASLab `LICENSE` tokens from empty
context, batch 1,984, global Q8_0 and sliding FP32 KV, and no decode.
The original FP32 expert controls averaged 408.24–409.20 t/s on
that workload. This prototype is a lower priority for further testing.
[Packed-half expert trial](docs/results/rdna2-daslab-packed-half-expert-prototype-3968.txt)
