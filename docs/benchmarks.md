# Benchmarks

Hardware is an AMD Radeon RX 6750 XT with 12 GiB of VRAM and an Intel Core i7-10700. The GPU uses a wave32 `gfx1030` HIP code object. The historical runs in the first table used the Inkling-2-Mini-UD-Q2_K_XL GGUF. The current regression model is DASLab IQ3_S.

## Serving batch and KV placement

Run the headless server and the streamed Chat Completions benchmark from
separate shells. Start a fresh server for each configuration. The client
repeats `LICENSE` with a summary instruction and verifies the exact prompt
length against API usage. Requests run serially from empty context with
greedy sampling. The second trial reuses the serving process.

```sh
INK_ROCBLAS=1 ./build.sh
INK_BENCH_SERVE=1 ./build/inkdna serve --localhost-only </dev/null > serve-default.log 2>&1
```

```sh
python3 tests/bench-serve.py --prompt-tokens 2048 16384 --generate 128 --repeat 2
python3 tests/test-api.py
```

Set `--batch` on the server to compare batch sizes. For late-context runs
use `--prompt-tokens 65408` on the client. The rocBLAS default uses batch
2,048 and adaptive placement. Use the recorded revisions and commands to
replay fixed-placement results. The default serving cache uses global Q8_0
and sliding FP32 KV at 65,536 capacity.

The server records whether KV migration took place and the global device and
mapped-host positions per visit before prefill and after decode. Prefill
windows cover individual submissions. Decode windows cover up to 32
successive submissions and their samples. The first sampled token comes from
the final prefill logits, so 128 generated tokens require 127 decode steps.
Server time to first token includes any migration and engine reload. Client
time to first content also includes HTTP overhead and waits for a text or
reasoning delta. Client total time includes the complete event stream.

### Serving batch screen

Revision `ae43872` ran on the RX 6750 XT with HIP 7.15, rocBLAS and the
default DASLab IQ3_S GGUF. Each configuration served two 2,048-token
requests followed by two 16,384-token requests. All started at position
zero and emitted 128 greedy tokens. The first 2,048-token request had a
freshly loaded engine. The rest reused that engine. Every server placed
10,001 MiB of weights in VRAM and kept its startup KV placement throughout.

| Batch | Global KV device / host positions per visit | Prefill KV staging | Prompt tokens | Mean prefill range (t/s) | Slowest prefill window (t/s) | Mean decode range (t/s) | Slowest decode window (t/s) | First content range (s) | Total range (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 25,195 / 40,341 | 83 MiB | 2,048 | 379.38–401.24 | 365.46 | 26.92–27.03 | 26.77 | 5.18–5.48 | 9.81–10.12 |
| 1,536 | 12,666 / 52,870 | 109 MiB | 2,048 | 382.00–404.38 | 277.35 | 27.02–27.06 | 26.94 | 5.14–5.44 | 9.76–10.07 |
| 1,984 | 1,652 / 63,884 | 132 MiB | 2,048 | 408.03–434.23 | 70.52 | 26.83–26.86 | 26.72 | 4.79–5.10 | 9.45–9.76 |
| 2,048 | 275 / 65,261 | 135 MiB | 2,048 | 488.69–526.20 | 488.69 | 25.72–25.80 | 25.65 | 3.97–4.27 | 8.82–9.13 |
| 1,024 | 25,195 / 40,341 | 83 MiB | 16,384 | 369.60–371.45 | 344.45 | 26.54–26.68 | 26.33 | 44.19–44.42 | 48.88–49.13 |
| 1,536 | 12,666 / 52,870 | 109 MiB | 16,384 | 429.72–429.84 | 344.52 | 23.62–23.65 | 23.55 | 38.21–38.22 | 43.50–43.51 |
| 1,984 | 1,652 / 63,884 | 132 MiB | 16,384 | 458.97–459.04 | 245.67 | 14.62–14.65 | 14.57 | 35.83–35.85 | 44.37–44.39 |
| 2,048 | 275 / 65,261 | 135 MiB | 16,384 | 478.51–478.70 | 443.36 | 13.99–14.01 | 13.96 | 34.38–34.39 | 43.31–43.32 |

The 1,984-token batch left a 64-token final submission at 2K, below the
512-token minimum for rocBLAS experts. Batch 2,048 completed each request
fastest in this screen. At 16K all three larger batches read mapped host KV
during decode and missed the 25 t/s window target. Every setting missed the
500 t/s prefill target in at least one measured window. Repeated greedy
requests returned different stream-content hashes at both prompt lengths,
including on the default. The short API smoke suite passed on the default.
[Client results and server windows](results/rdna2-daslab-serve-screen.txt)

### Repeated greedy inference

The batch screen exposed an inference reproducibility issue on `ae43872`.
A direct engine probe ran the 2,048-token Chat Completions fixture above
three times with batch 1,024, resetting context between runs. It submitted
the first trial's decode IDs on subsequent trials. Final prompt logits
changed on both repeats, and the first changed greedy ID was at index 82
of 128. Both results reproduced with `INK_GRAPH=0`. Disabling packed-half
prefill still changed prompt logits. Disabling rocBLAS or sorting the
expert row lists on the host restored bit-for-bit repeated prompt logits.

The rocBLAS path now sorts each expert's list by token index and routing
rank before gathering the inputs to GEMM. The sort preserves the router
selections and gives each routed token the same rocBLAS column on
repeated requests. The inference verifier checks all final prompt logits
and eight greedy IDs across three tuned 2,048-token runs at batch 1,024,
global Q8_0 and sliding FP32. The new check failed with the unsorted
engine from `ae43872` and passed with the GPU sort. Two default 2K API
requests matched all streamed content with 128 generated tokens, and
`tests/test-api.py` passed. Two adaptive 16K requests at batch 2,048
also matched across the engine reload.
[Verification and API windows](results/rdna2-daslab-serve-repeat.txt)

```sh
INK_ROCBLAS=1 ./build.sh
./build/inkdna test inference
```

### Scratch capacity and adaptive KV reloads

The loop FFN bounds the activation workspace at 50,816 FP32 values per
batch token, which saves 103 MiB at batch 2,048. The optional half-input
rocBLAS attention path retains the larger workspace for its probabilities.
The matched API trials below used the row sort in `d73d199`, the default
DASLab IQ3_S GGUF, 16,384 prompt tokens from position zero, 128 greedy
tokens, batch 2,048, global Q8_0 and sliding FP32. All four requests kept
10,001 MiB of weights in VRAM and migrated to 65,536 device positions per
global visit before decode. Each pair used one serving process.

| Temporary FP32 values per token | Trial | Device / host positions before prefill | Staging | Mean prefill / slowest window (t/s) | Mean decode / slowest window (t/s) | Reload / migration (s) | Client first content (s) | Client total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64,000 | 1 | 275 / 65,261 | 135 MiB | 473.68 / 443.22 | 26.66 / 26.58 | 0 / 1.04 | 35.72 | 40.41 |
| 64,000 | 2 | 6,264 / 59,272 | <1 MiB | 363.37 / 233.06 | 26.69 / 26.57 | 1.13 / 1.03 | 47.34 | 52.02 |
| 50,816 | 1 | 7,297 / 58,239 | 120 MiB | 474.98 / 444.18 | 26.68 / 26.58 | 0 / 1.02 | 35.61 | 40.29 |
| 50,816 | 2 | 4,818 / 60,718 | 126 MiB | 478.67 / 443.91 | 26.64 / 26.56 | 1.14 / 1.04 | 36.50 | 41.19 |

The tighter arena kept enough staging for the entire active host tail
after reloading. The repeated request spent 10.83 s less end to end,
and the streamed output hash matched across all four trials.
[64,000-value control](results/rdna2-daslab-serve-repeat.txt),
[50,816-value run](results/rdna2-daslab-serve-tight-scratch-16k.txt)

```sh
INK_ROCBLAS=1 ./build.sh
INK_BENCH_SERVE=1 ./build/inkdna serve --localhost-only --batch 2048 --adaptive-kv </dev/null
```

```sh
python3 tests/bench-serve.py --prompt-tokens 16384 --generate 128 --repeat 2
```

### Full 64K API requests

On `f0c3c3c`, the former default and the 2,048-token adaptive candidate
each served 65,408 prompt tokens from position zero and returned 128
greedy tokens, using the full 65,536-token context capacity. Both used
global Q8_0 and sliding FP32 KV, and kept 10,001 MiB of packed weights
in VRAM. Only the adaptive candidate moved the global KV tail to VRAM.
The client times include migration and any reload in that request.

| Batch and placement | Trial | Global KV device / host before prefill | Staging | Mean prefill / slowest window (t/s) | Mean decode / slowest window (t/s) | Reload / migration (s) | Client first content (s) | Client total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 fixed | 1 | 28,637 / 36,899 | 76 MiB | 312.93 / 248.88 | 8.60 / 8.59 | 0 / 0 | 209.28 | 223.81 |
| 2,048 adaptive | 1 | 6,195 / 59,341 | 123 MiB | 386.88 / 308.06 | 25.13 / 25.02 | 0 / 1.09 | 170.26 | 175.24 |
| 2,048 adaptive | 2 | 4,818 / 60,718 | 126 MiB | 387.35 / 307.98 | 25.18 / 25.07 | 1.15 / 1.10 | 171.21 | 176.18 |

After migration, both adaptive requests used 65,536 device positions
and zero mapped host positions per global visit. They matched streamed
content and sustained the 25 t/s decode target in every window. The
slowest prefill window was about 308 t/s, below the 500 t/s target.
The control and adaptive settings produced different greedy streams.
Both server configurations passed the API smoke suite immediately after
the long requests. In its identical first 20-token smoke request, the
adaptive server spent 1.74 s to first token, including a 1.14 s reload.
The control took 0.57 s. The 2,048-token adaptive configuration is now
the rocBLAS serving default.
[Full client and server logs](results/rdna2-daslab-serve-64k-adaptive.txt)

```sh
# Build the historical control in a separate directory.
work=$(mktemp -d)
git archive f0c3c3c | tar -x -C "$work"
INK_ROCBLAS=1 "$work/build.sh"

# Control server and client in separate shells.
INK_BENCH_SERVE=1 "$work/build/inkdna" serve --localhost-only </dev/null
python3 tests/bench-serve.py --prompt-tokens 65408 --generate 128 --repeat 1
python3 tests/test-api.py

# Restart with the original adaptive candidate, then run its client in the other shell.
INK_BENCH_SERVE=1 "$work/build/inkdna" serve --localhost-only --batch 2048 --adaptive-kv </dev/null
python3 tests/bench-serve.py --prompt-tokens 65408 --generate 128 --repeat 2
python3 tests/test-api.py
```

Use `./build/inkdna serve --localhost-only` on the current rocBLAS build
to select the promoted configuration. The API smoke suite passed on that
command. A second check capped the starting device cache with
`INK_KV_DEVICE_TOKENS=16` and used the implicit server command. Two identical
Chat Completions requests verified migration to VRAM on both requests and
an engine reload before the second.

The rocBLAS and native-only builds passed on this revision. The
inference suite passed with the same DASLab GGUF. The quant suite used
the installed ggml `c74c71a6f` shared library through `INK_REF` and
reported zero error on all 15 sampled tensor formats.

### Packed-half prefill key spans

Use the tuned HIP code object on both sides to isolate the key span.
Each side gets its own split count, merge kernel, and shared memory size.
The pitched-cache case below uses 65,408 prior positions, 128 queries,
275 device-prefix positions, global Q8_0 KV and zero generated tokens.
Each value is the median of three trials, with five read and merge calls
per trial. Both sides use the sixteen-query tile.

```sh
work=$(mktemp -d)
cc -std=c23 -O2 -D__HIP_PLATFORM_AMD__ -Isrc tests/bench-q8-prefill.c \
  -lamdhip64 -lm -o "$work/bench-q8-prefill"
for span in 1024 512 768 1280 1536 2048; do
  "$work/bench-q8-prefill" build/kernels.co build/kernels.co --same-tile "$span"
done
```

| Candidate span | Matched 1,024-key control (ms) | Candidate (ms) | Maximum absolute FP32 output delta |
| ---: | ---: | ---: | ---: |
| 1,024 | 19.672 | 19.627 | 0 |
| 512 | 19.656 | 20.102 | 6.55e-6 |
| 768 | 19.753 | 19.810 | 7.20e-6 |
| 1,280 | 19.674 | 19.818 | 8.16e-6 |
| 1,536 | 19.670 | 19.790 | 7.87e-6 |
| 2,048 | 19.664 | 19.713 | 6.89e-6 |

The 1,024-key control matched every merged value bit for bit in all seven
probe cases. Every alternate span took at least as long at 64K and changed
the reduction order. The serving prefill and decode spans stay at 1,024 and
384 keys respectively. [Full split sweep](results/rdna2-q8-prefill-key-span-probe.txt)

### Compact FP32 expert tile screen

The control and four source variants ran 3,968 raw `LICENSE` tokens
from position zero in two 1,984-token windows, with zero generated
tokens and 65,536 context capacity. Global KV was Q8_0 and sliding KV
was FP32. Each variant used 10,001 MiB of VRAM for weights and placed
275 global KV positions per visit on device and 65,261 in mapped host
memory. The last four columns report the second window in a separate
profiled run. The prefill mean comes from the unprofiled run.

| Group cap | Routed rows per GEMM | Prefill KV staging | Mean prefill (t/s) | Expert unpack (ms) | Expert GEMM (ms) | Routed / padded rows | Global attention reads (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,024 | 135 MiB | 489.91 | 466.157 | 1,829.091 | 1,523,712 / 1,598,720 | 120.081 |
| 2 | 1,024 | 135 MiB | 484.99 | 464.872 | 1,876.353 | 1,523,712 / 1,584,448 | 120.080 |
| 8 | 1,024 | 3 MiB | 426.80 | 496.743 | 1,845.778 | 1,523,712 / 1,609,040 | 993.612 |
| 4 | 512 | 135 MiB | 487.76 | 464.320 | 1,850.032 | 1,523,712 / 1,606,496 | 120.084 |
| 4 | 1,536 | 119 MiB | 492.05 | 465.669 | 1,810.915 | 1,523,712 / 1,598,752 | 120.081 |

The eight-expert scratch allocation left too little staging for the
second window, where global attention read the tail directly from host
memory. The 1,536-row tile gained 0.4% on one unprofiled run and reduced
staging capacity by 16 MiB. A tail of 65,261 Q8_0 positions requires
about 135 MiB for staging. The screen retains the four-expert,
1,024-row control. [Unprofiled and profiled runs](results/rdna2-daslab-expert-tile-screen.txt)

```sh
work=$(mktemp -d)
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
for config in '4 1024' '2 1024' '8 1024' '4 512' '4 1536'; do
  read -r group tile <<< "$config"
  trial="$work/g$group-t$tile"
  mkdir "$trial"
  git archive ae43872 | tar -x -C "$trial"
  sed -i -e "s/blas_expert_group = 4/blas_expert_group = $group/" \
    -e "s/blas_expert_tile = 1024/blas_expert_tile = $tile/" "$trial/src/engine.c"
  INK_ROCBLAS=1 "$trial/build.sh"
  export INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1 INK_KV_DEVICE_TOKENS=275
  export INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384
  args=(bench --model "$model" --q8-kv --blas-prefill --file LICENSE --context 65536
        --prompt-tokens 3968 --batch 1984 --report-every 1984 -n 0)
  "$trial/build/inkdna" "${args[@]}" > "$trial/unprofiled.log" 2>&1
  INK_PROFILE_ATTENTION=1 INK_PROFILE_EXPERTS=1 \
    "$trial/build/inkdna" "${args[@]}" > "$trial/profiled.log" 2>&1
done
```

## OpenCode website sessions

Local OpenCode session records from November 29–30, 2026 show how repeated
tool calls affect elapsed time. The runs used the built-in `build` agent.
Prompt and output columns are OpenCode's session totals across requests.
InkDNA2 prefills the supplied history from empty KV on each request.

| Effort selection | Outcome | Elapsed | Tool calls | Prompt tokens | Output tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| `low` | Completed | 20.9 min | 11 | 267,073 | 16,385 |
| Server default | Failed | 423.0 min | 158 | 5,820,128 | 290,144 |
| `medium` | Interrupted | 97.8 min | 40 | 1,357,918 | 46,483 |

In the low-effort run, the 12 recorded assistant steps spent 16.6 minutes
waiting for their first output tokens. In the medium-effort run, the model
started writing the page at 15.6 minutes and later tried several browser
and screenshot commands. The prompts, workspace state, and skill selection
varied across runs, and the session records lack server batch and KV settings.
The `inkling-quick` example is intended to reduce the number and size of those
requests. Its website completion time has yet to be measured.

## Historical benchmarks

| Run | Context capacity | Prompt / decode tokens | Microbatch | Prefill tokens/s | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original InkDNA, q8_0 KV | 65,536 | Original repeated fox prompt / 64 | 2,048 | 588.9 | 30.5 |
| InkDNA2, initial batch kernels | 65,536 | 512 / 16 | 128 | 60.46 | 14.47 |
| InkDNA2, grouped octet decode, HIP events enabled | 4,096 | 256 / 8 | 128 | 100.86 | 15.63 |
| InkDNA2, grouped octet decode | 65,536 | 1,432 / 64 | 256 | 143.20 | 16.01 |
| InkDNA2, scratch reuse and graph replay | 65,536 | 1,024 / 64 | 1,024 | 183.70 | 16.57 |
| InkDNA2, scratch reuse, graph replay disabled | 65,536 | 2,048 / 16 | 1,024 | 178.00 | 16.35 |
| InkDNA2, octet GEMV | 65,536 | 2,048 / 64 | 1,024 | 182.83 | 26.04 |
| InkDNA2, device-KV placement, early spill planner | 65,536 | 2,048 / 64 | 1,024 | 24.20 | 15.36 |
| InkDNA2, staged FP32 KV across a full run | 65,536 | 65,408 / 128 | 1,024 | 108.48 | 2.92 |
| InkDNA2, fused SiTU and DPP reductions | 65,536 | 2,048 / 64 | 1,024 | 189.90 | 26.27 |
| InkDNA2, fused SiTU and DPP reductions | 65,536 | 2,048 / 64 | 2,048 | 192.43 | 26.27 |
| InkDNA2, grouped attention | 65,536 | 12,288 / 64 | 1,024 | 166.66 | 25.43 |
| InkDNA2, adaptive placement with forced spill at 8,192 | 65,536 | 12,288 / 64 | 1,024 | 176.57 | 24.88 |
| InkDNA2, head-major KV and adaptive placement | 65,536 | 65,408 / 128 | 1,024 | 133.21 | 19.79 |
| InkDNA2, optional FP32 rocBLAS dense prefill | 65,536 | 2,048 / 64 | 1,024 | 220.92 | 26.21 |
| InkDNA2, optional dense and full-attention rocBLAS prefill | 16,384 | 9,280 / 0 | 1,024 | 207.61 | — |
| InkDNA2, adaptive KV with FP32 rocBLAS dense prefill | 65,536 | 65,408 / 128 | 1,024 | 150.26 | 18.14 |
| InkDNA2, FP32 BLAS prefill with grouped experts | 65,536 | 2,048 / 64 | 1,024 | 303.10 | 27.59 |
| InkDNA2, FP32 BLAS prefill with grouped experts | 65,536 | 2,048 / 64 | 2,048 | 388.86 | 27.67 |
| InkDNA2, FP32 BLAS and bounded sliding ring | 65,536 | 4,096 / 64 | 4,096 | 446.19 | 27.50 |
| InkDNA2, FP32 BLAS and adaptive KV across a full run | 65,536 | 65,408 / 128 | 4,096 | 274.24 | 20.65 |
| InkDNA2, FP32 BLAS with 128-query slices | 65,536 | 65,408 / 128 | 4,096 | 286.24 | 21.22 |

The original engine's result comes from its chat CLI using its q8_0 KV profile and is a point of reference. InkDNA2 uses FP32 KV. The raw prompt, sample policy, and timing windows also differ. InkDNA2 cleared 25 tokens/s for both 32-token decode windows after 2,048 tokens. The sustained 64K targets are still open.

## Matched original engine benchmark

Both engines used the same 65,408 raw token IDs followed by a reported count of 128 generated tokens or decode steps. The original used its launcher’s Q8_0 cache and 2,048-token microbatch. InkDNA2 used FP32 KV and a 4,096-token microbatch. The original server ran with context shifting disabled and marked its capacity stop as `truncated` after reporting all requested tokens. It counts emitted tokens, while InkDNA2 counts submitted decode steps.

| Engine | Average prefill tokens/s | Decode tokens/s near 64K |
| --- | ---: | ---: |
| Original InkDNA | 290.81 | 24.93 |
| InkDNA2, wide FP32 attention | 286.24 | 21.22 |
| InkDNA2, sliding-window FP32 BLAS and larger expert tiles | 291.73 | 16.92 |

Use InkDNA2 revision `81ff44e` and the legacy UD-Q2_K_XL file to replay
these historical runs. The tracked `LICENSE` is byte-identical to the
GPLv3 input used in the logs.

```sh
INK_ROCBLAS=1 ./build.sh
./tests/bench-original.py --file LICENSE --server-log /tmp/inkdna-original.log
./run.sh bench --model "$HOME/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf" \
  --adaptive-kv --blas-prefill --file LICENSE \
  --prompt-tokens 65408 --batch 4096 --report-every 4096 \
  --decode-report-every 32 -n 128 > /tmp/inkdna2-64k.log 2>&1
./tests/check-bench.py /tmp/inkdna2-64k.log
```

[Original server timings](results/rdna2-64k-original.txt) · [InkDNA2 timings](results/rdna2-64k-sliding-blas.txt)

## FP8 cache experiment

Software E4M3 with per-vector scales cut the eight full-attention caches from 4 GiB to 1.0625 GiB. Sliding KV stayed FP32. At 12,288 prompt tokens and a 2,048-token microbatch, the same experimental binary measured 355.92 prefill and 26.23 decode tokens/s with FP32, versus 354.41 and 25.34 with FP8. After a 65,408-token prompt, FP8 measured 259.93 average prefill and 18.99 decode tokens/s. The full FP8 run used a 2,048-token microbatch. The full FP32 run used 4,096.

At six matched prefix checkpoints from 2,048 to 12,288, FP8 agreed with FP32 on the greedy token. Logit RMSE ranged from 0.307 to 0.483, and the top ten shared nine or ten tokens. The launch presets still use FP32 KV. The source and reproduction steps are on the local `experiment/fp8-kv` branch. [FP8 benchmark log](results/rdna2-64k-fp8-experiment.txt)

## Full context

The staged run filled all 65,536 positions with 65,408 prompt tokens and 128 decode steps. Prefill went from 190.80 tokens/s in the first 1,024-token window to 75.83 tokens/s in the final 896-token window. Each final 32-token decode window measured 2.92 tokens/s. The four full-cache decode windows repeatedly read roughly 2.45 GiB of mapped KV over PCIe per step. The full run and window data are in [rdna2-64k-staged.txt](results/rdna2-64k-staged.txt).

Staging the active layer's host KV in VRAM once per prefill microbatch raised the 33,792–34,816 window from 64.62 to 106.66 tokens/s against the preceding direct-mapped run of the same prompt and batch. The direct-mapped run was stopped after measuring the spill-related drop.

The adaptive run used the same text and step counts. Prefill windows went from 194.30 to 101.38 tokens/s. Rebalancing the cache and experts took 2.266 seconds after prefill. The four decode windows ranged from 19.74 to 19.84 tokens/s. See [rdna2-64k-adaptive.txt](results/rdna2-64k-adaptive.txt).

The dense rocBLAS run on the same full input measured 221.04 tokens/s in its first window and 111.21 in its last. Decode placement took 2.413 seconds. Decode windows ranged from 17.17 to 19.77 tokens/s. See [rdna2-64k-dense-blas.txt](results/rdna2-64k-dense-blas.txt).

The 4,096-token-batch run with FP32 BLAS for dense projections, experts, and full attention used the same full input. Its first prefill window reached 447.50 tokens/s, and its last reached 196.08 tokens/s. Decode setup took 2.347 seconds. Its 32-token decode windows ranged from 19.39 to 21.16 tokens/s. See [rdna2-64k-fast.txt](results/rdna2-64k-fast.txt).

With 128-query slices, the same full prompt reached 452.07 tokens/s in the first window and 209.24 in the last. The decode windows ranged from 21.19 to 21.24 tokens/s, with 2.380 seconds of setup before generation. See [rdna2-64k-wide.txt](results/rdna2-64k-wide.txt).

An isolated full-attention probe using synthetic FP32 inputs measured 1.414 ms per layer for one query at 65,536 positions with grouped decode and 1.441 ms with separate query heads. With 32 queries, the prefill tile took 16.964 ms per layer against 23.709 ms for separate query heads. An independent FP32 BLAS probe took 12.314 ms against 16.913 ms for the native tile at the same dimensions, with maximum absolute output difference 1.26e-8. A follow-up probe kept the score workspace fixed by splitting the KV heads into groups. With 32, 64, and 128 queries, it measured 12.311, 22.587, and 44.560 ms per layer respectively. The production path in the recorded full run used 32 queries per slice.

## Sliding-window FP32 prefill

The rocBLAS path batches up to 128 queries for sliding attention, handles both spans at a KV ring wrap, and applies the sliding and causal masks before normalizing. The expert projections use larger tiles to reduce the number of small GEMMs. All attention and projection calculations stay in FP32.

The following profiled runs used the same first 4,096 tokens at 65,536 context capacity and a 4,096-token microbatch.

| Build | Prefill tokens/s | Attention scores ms | Expert projections and activation ms |
| --- | ---: | ---: | ---: |
| Previous FP32 path | 447.78 | 2,086.182 | 5,005.071 |
| Sliding and short full-attention BLAS | 500.30 | 1,102.380 | 5,006.971 |
| With the larger expert tile | 523.87 | 1,099.511 | 4,637.907 |

All three selected token 13. Over 200,058 final logits, the larger-tile build had RMSE `6.92e-5` and a maximum absolute difference of `1.99e-4` from the previous FP32 path.

In the unprofiled 65,408-token prompt and 128-step decode run, the first two windows reached 526.19 and 505.44 prompt tokens/s. The final prompt window fell to 202.26 tokens/s, and mean prefill was 291.73 tokens/s. The four decode windows ranged from 13.56 to 21.23 tokens/s, with a mean of 16.92. This run filled all 65,536 positions. Both sustained throughput targets remain open. [Full benchmark log](results/rdna2-64k-sliding-blas.txt)

~~~sh
INK_PROFILE=1 ./build/inkdna bench --adaptive-kv --blas-prefill --file /usr/share/common-licenses/GPL-3 \
  --prompt-tokens 4096 --batch 4096 --report-every 4096 -n 0 --dump-logits /tmp/inkdna2-4k.logits
~~~

## Measurement method

Bench mode repeats or truncates an input token stream to the requested prompt length. It times prompt processing from the first submitted batch through the last prompt logits when generation is requested. Decode counts completed model steps, including logits transfer and sampling overhead. Bench mode continues through end-of-generation tokens to measure the requested number of steps. Model load and tokenizer startup are outside both intervals. `--report-every` sets prefill windows, and `--decode-report-every` sets decode windows.

The `serve` dashboard's **Request** rates measure phase elapsed time,
including streaming waits between inference calls. Its **Inference** rates
sum time spent in model submissions and decode sampling. These are request
averages. To compare them with CLI means, match prompt IDs, prior context,
batch, decode length, KV precision and placement, and sampling settings.
API requests rebuild their prompt from the supplied conversation and tools
on each turn. The tuned 64K CLI runs below use a separate launch configuration.

```sh
./build/inkdna bench --prompt-tokens 1024 --batch 1024 -n 64
./build/inkdna bench --adaptive-kv --blas-prefill --file /usr/share/common-licenses/GPL-3 \
  --prompt-tokens 65408 --batch 4096 -n 128 --report-every 4096 --decode-report-every 32
```

Save one run per log and use `./tests/check-bench.py PATH` to check window coverage and minimum rates. Use a clean GPU when measuring. `INK_PROFILE=1` adds GPU timing events and disables replay for attribution. Use ordinary bench mode for throughput numbers. `INK_GRAPH=0` disables replay for an A/B comparison.

The original InkDNA benchmark helper defaults to the DASLab GGUF,
the tracked `LICENSE`, and a 512-token microbatch at 65,536 context
capacity. The 512-token setting passed a startup and inference check
with 128 prompt tokens and eight generated tokens on the 12 GiB card.
The 1,024- and 2,048-token settings ran out of VRAM while allocating
the original engine's compute workspace. The original launcher uses
Q8_0 for both global and sliding KV.

```sh
./tests/bench-original.py --server-log /tmp/inkdna-original-daslab.log
```

## Historical UD-Q2_K_XL quality checks

A 23-token raw prompt containing Greek, Japanese, and emoji matched the original tokenizer's token IDs. Before the grouped decode optimizations, final logits from single-token and batched submissions had maximum difference `2.62e-5` across 200,058 tokens. On that same prompt, GPU reference logits had correlation 0.99835 with the standalone engine and agreed on the greedy token and membership of the top ten. The standalone engine and the reference perform floating-point projections with different kernel paths, and the logits differ. The two standalone KV placement modes returned bitwise-identical logits on the sampled prompt.

All 15 on-disk tensor formats produced zero absolute error against the original GGML decoder on sampled real weight rows. The two standalone paths for a forced host KV spill, staging and direct mapping, returned bitwise-identical final logits on a 1,250-token prompt. An adaptive migration test preserved generated tokens and recorded all eight selected experts at each of the 48 visits. Applying an external expert residency profile produced bitwise-identical logits on the multilingual prompt. On a 2,048-token test, the optional FP32 rocBLAS path retained the same greedy token as native prefill, with final-logit RMSE 0.00048 and maximum difference 0.00258. At 9,280 tokens, the optional dense and attention path matched the greedy token with correlation 0.99985 and logit RMSE 0.0678. This run included a forced KV spill at 8,192 positions. A 1,568-token prompt crossing the sliding-window wrap produced bitwise-identical logits with 128-token and 1,568-token microbatches.

## DASLab IQ3_S on the FP32 path

The initial DASLab runs used the Radeon RX 6750 XT and HIP 7.15, with
`INK_ROCBLAS=1`. The GGUF SHA-256 was
`8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`.
The prompt used raw token IDs from the tracked `LICENSE`. Starting
context was empty, capacity was 65,536, and decode used ordinary
greedy sampling. RedStrata's published workload uses different IDs,
different weights, and Q8_0 KV.

| Prompt / decode | Batch | KV | Mean prefill | Mean decode | 32-step decode windows |
| --- | ---: | --- | ---: | ---: | ---: |
| 2,048 / 128 | 2,048 | FP32 | 397.34 t/s | 27.32 t/s | 26.94–27.48 t/s |
| 16,384 / 128 | 2,048 | FP32 | 137.78 t/s | 22.44 t/s | 21.69–23.36 t/s |

The full-attention cache reserved 2,240 device and 63,296 mapped-host
positions per visit. The 2K prompt and its continuation stayed inside
the device portion. All 10,001 MiB of uploaded weights fit on device.
The 16K run started with the same placement. Its 2,048-token prefill
windows fell from 412.94 to 77.81 t/s as the host-mapped portion filled.
Before decode it moved the full KV allocation to the GPU in 2.709 s
and repacked weights to 7,114 MiB device and 2,886 MiB mapped host.
The decode mean excludes that setup. Each length has one trial.
[2K log](results/rdna2-daslab-fp32-2k.txt) · [16K log](results/rdna2-daslab-fp32-16k.txt)

```sh
INK_ROCBLAS=1 ./build.sh
./build/inkdna bench --model "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --adaptive-kv --blas-prefill --file LICENSE --context 65536 \
  --prompt-tokens 2048 --batch 2048 --report-every 2048 --decode-report-every 32 -n 128
```

Use `--prompt-tokens 16384` for the 16K replay.

Both installed models passed GPU quant checks against original
InkDNA's ggml, with zero sampled scalar or octet decoding error.
For the 23-token multilingual prompt from `src/verify.c`,
DASLab batch 1 and batch 32 logits agreed to a maximum absolute error
of 0.0000213. With the same GGUF and prompt IDs, original InkDNA
(`9bd161a2a0dc7318613f258b376cd02adced8359`, full GPU offload,
FP32 KV, 4,096 capacity, batch 32) and InkDNA2 agreed on eight
greedy IDs and shared nine of the first ten logit ranks. Across
200,058 first-step logits the RMSE was 0.2804 and the maximum
absolute difference was 0.8629.

### DASLab inference regression

`./build/inkdna test inference` uses the DASLab GGUF with an empty
4,096-token context, 23 raw prompt tokens, and batches of 1 and 32
for the FP32 logit check. The maximum difference across 200,058
logits was 0.0000212193. Batch-one graph replay matched the
non-graph path bit for bit. At batch 32, the eight-token greedy
completion matched original InkDNA. FP32 adaptive KV also matched
the completion and recorded all 48 visits with eight expert selections
per processed token. With Q8_0 global and FP32 sliding KV, staged
and device-only placement produced identical first-step logits and
generated text. `./build/inkdna test quant` found zero absolute error
for sampled scalar and octet decoding across all 15 DASLab tensor
formats against original InkDNA's ggml.

To regenerate the fixture, start the server from original InkDNA
revision `9bd161a2a0dc7318613f258b376cd02adced8359` with the same
GGUF, FP32 K and V, and full GPU offload.

```sh
"$HOME/Projects/inkdna/engine/build/bin/llama-server" \
  -m "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --host 127.0.0.1 --port 8080 -ngl 99 -fa on -ctk f32 -ctv f32 \
  -c 4096 -b 32 -ub 32 -np 1 --no-warmup --no-context-shift
```

After the server is ready, obtain the raw prompt IDs and request
eight greedy tokens from those IDs.

```sh
curl -fsS http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
  -d '{"content":"The quick brown fox jumps over the lazy dog. Καλημέρα — café 日本語 🚀","add_special":false,"parse_special":false}'
curl -fsS http://127.0.0.1:8080/completion -H 'Content-Type: application/json' \
  -d '{"prompt":[371,157021,161319,220,32329,160581,82,150053,149876,161703,153350,13,163631,71848,70700,69246,150220,162389,220,90626,22912,220,108185],"n_predict":8,"temperature":0,"cache_prompt":false,"return_tokens":true}'
```

The returned greedy IDs were `68014 371 157021 161319 220 32329
160581 82`, yielding two leading newlines followed by
`The quick brown fox jumps`.

## DASLab IQ3_S with global Q8_0 KV

The optional `--q8-kv` path stores the eight global visits in Q8_0
and keeps sliding-window attention in FP32. The same DASLab model,
Radeon RX 6750 XT, HIP build, and raw `LICENSE` workload were used.
The cache started empty and decode used ordinary greedy sampling.
Prefill kept all 10,001 MiB of uploaded weights in VRAM. Global KV
had 275 device and 65,261 mapped-host positions per visit, with a
135 MiB staging buffer shared across visits. Decode migration made
the entire global KV allocation resident and kept all weights in
VRAM.

| Prompt / decode | Batch | Mean prefill | Prefill windows, first / last | Mean decode | Decode windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 / 128 | 2,048 | 389.22 t/s | 410.72 / 363.76 t/s | 25.55 t/s | 25.45–25.58 t/s |
| 65,408 / 128 | 2,048 | 239.01 t/s | 410.19 / 146.01 t/s | 21.56 t/s | 21.50–21.60 t/s |

The 16K placement migration took 1.069 s outside the decode timing.
The 64K migration took 1.141 s, and the benchmark reached all 65,536
positions. Its minimum prefill and decode windows were 146.01 and
21.50 t/s, respectively. Both sustained targets remain open. Each
length has one unprofiled observation.
[16K Q8_0 log](results/rdna2-daslab-q8-16k.txt) · [64K Q8_0 log](results/rdna2-daslab-q8-64k.txt)

```sh
INK_ROCBLAS=1 ./build.sh
./build/inkdna bench --model "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --q8-kv --adaptive-kv --blas-prefill --file LICENSE --context 65536 \
  --prompt-tokens 16384 --batch 2048 --report-every 2048 --decode-report-every 32 -n 128
```

For a 128-token `LICENSE` prefix, FP32 native, Q8_0 native, Q8_0
batch-one, Q8_0 rocBLAS, and Q8_0 with all global rows mapped on the
host selected the same first greedy ID (151119). Relative to Q8_0
native batch 128, the final-logit RMSE was 0.4062 for FP32, 0.2308
for Q8_0 batch one, and 0.4405 for Q8_0 rocBLAS. The two Q8_0
native placements had bit-identical prompt logits. These checks
cover fixed inputs and placements.

For the 23-token multilingual prompt on the same DASLab GGUF, Q8_0
global KV shared nine top-ten IDs with InkDNA2 FP32. The first-logit
RMSE was 0.0887 and the maximum absolute delta was 0.3656. Original
InkDNA at revision `9bd161a2a0dc7318613f258b376cd02adced8359` used
Q8_0 for both global and sliding KV, with flash attention enabled and
batch 32. It matched eight greedy IDs, shared nine top-ten IDs, and
differed by 0.1916 RMSE and 1.0496 maximum absolute delta on the first
logit vector. Both engines used 4,096 cache capacity and the same
23 prompt IDs. The [DASLab inference regression](#daslab-inference-regression)
also checks bitwise logit equality and generated text between
staged/adaptive and device placement.

## Published RedStrata token workloads

Both DASLab trials at each length replayed the exact published prompt
and forced continuation IDs. Prefill started from empty 65,536-token
capacity with batch 2,048. They used the same global Q8_0 and sliding
FP32 configuration and adaptive placement as the preceding `LICENSE`
runs. Each trial staged 135 MiB of packed KV with all weights on
device and made the full global cache resident before decode.
[Input preparation and replay command](redstrata-attention.md#replay-the-published-token-ids)

| GGUF and engine | Prompt / continuation | Mean prefill, trials (t/s) | Mean decode, trials (t/s) |
| --- | ---: | ---: | ---: |
| DASLab, InkDNA2 | 2,048 / 256 | 410.34, 409.77 | 26.48, 26.44 |
| Tideglass v3, RedStrata | 2,048 / 256 | 781.6, 946.5 | 45.37, 46.24 |
| DASLab, InkDNA2 | 16,384 / 128 | 392.65, 392.95 | 25.64, 25.65 |
| Tideglass v3, RedStrata | 16,384 / 128 | 1,028.4, 1,060.4 | 43.91, 44.27 |

InkDNA2's slowest prefill/decode windows across both runs were
409.77 / 26.31 t/s at 2K and 369.26 / 25.54 t/s at 16K. The
absolute rates use different GGUFs, sliding KV precision, GPUs and
decode timing boundaries. The original 64K prompt ID archive was
unavailable locally.
[RedStrata measurements](https://github.com/0FL01/RedStrata/blob/80bac602b2fa0c8c9927dbce78d7f2ddf97631b5/bench/results/2026-11-27-tideglass-unbound-v3/measurements.json)

[2K trial 1](results/rdna2-daslab-tideglass-2048-1.txt) ·
[2K trial 2](results/rdna2-daslab-tideglass-2048-2.txt) ·
[16K trial 1](results/rdna2-daslab-tideglass-16384-1.txt) ·
[16K trial 2](results/rdna2-daslab-tideglass-16384-2.txt)

## DASLab 64K profile by window

A separate `INK_PROFILE=1` run used the same Q8_0 global cache,
FP32 sliding cache, empty initial context, `LICENSE` input,
2,048-token batches and 65,408 / 128 prompt / decode counts.
The same 10,001 MiB of weights stayed on device. Replay was disabled
for profiling. The GPU event totals below are per window.

| Prefill positions | Global attention | Sliding attention | Expert projections and activation |
| --- | ---: | ---: | ---: |
| 0–2,048 | 0.098 s | 0.407 s | 3.257 s |
| 18,432–20,480 | 1.164 s | 0.434 s | 3.297 s |
| 61,440–63,488 | 8.887 s | 0.452 s | 3.251 s |
| 63,488–65,408 | 8.639 s | 0.415 s | 3.153 s |

Across 128 decode steps, global attention averaged 10.181 ms per
step, sliding attention 4.472 ms, and experts 7.846 ms. Global
attention is the largest identified category in the late prefill
windows and grows with the prompt. Experts dominate the early
prefill windows. These categories include work between stream events
and can include host submission gaps.
[64K GPU event log](results/rdna2-daslab-q8-64k-profile.txt)

Reproduce with the 16K Q8_0 command above, change `--prompt-tokens`
to `65408`, and set `INK_PROFILE=1`.

### Four-key wave32 decode

With `INK_Q8_DECODE_TILE=1`, global Q8_0 decode reads four keys
per wave and computes the relative score in the same kernel.
The global cache format and sliding path are unchanged.
On the 16K `LICENSE` workload above, 128 greedy decode steps
averaged 26.63 t/s, versus 25.38 t/s in a separate baseline trial
with the same settings. Tiled decode windows were 26.53–26.69 t/s.
Prefill results were 390.36 and 389.94 t/s, respectively.
The two paths produced identical generated text for eight greedy
tokens on the 23-token multilingual prompt with batch one.
For that prompt the maximum absolute logit delta was 0.00152,
and the RMSE was 0.00025.
[16K tiled decode log](results/rdna2-daslab-q8-tiled-decode-16k.txt)

### Reuse expanded Q8_0 heads in prefill

`INK_Q8_EXPAND_ONCE=1` expands a group of global KV heads into the
existing weight-unpack buffer and processes all query slices before
reusing that buffer. The direct allocation of an extra 512 MiB
expansion buffer failed on this workload, so the grouped version
shares the existing workspace. Cache placement and cache precision
stay the same as in the 16K `LICENSE` command above.

One grouped run averaged 392.24 t/s at 16,384 prompt tokens, with a
367.41 t/s final window. Two sliced runs averaged 389.94 and
389.88 t/s, with final windows of 364.46 and 364.69 t/s. The first
greedy ID was 155226 in all three runs. Across 200,058 prompt
logits, the grouped run differed from the first sliced run by
0.696 RMSE. Two sliced runs differed by 2.119 RMSE on the
same input. These observations give a repeatability baseline for
the long-context numerical comparison.
[16K grouped prefill log](results/rdna2-daslab-q8-grouped-prefill-16k.txt)

### Combined global attention changes at 64K

A second unprofiled 64K run used the same DASLab GGUF, fresh
context, global Q8_0 and sliding FP32 cache, 2,048-token batches,
and adaptive placement. It enabled both `INK_Q8_EXPAND_ONCE=1`
and `INK_Q8_DECODE_TILE=1` on the 65,408 / 128-token `LICENSE`
workload. The run filled all 65,536 positions.

| Configuration | Mean prefill | Slowest prefill window | Mean decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| Sliced expansion and previous decode | 239.01 t/s | 146.01 t/s | 21.56 t/s | 21.50 t/s |
| Shared expansion and four-key decode | 240.77 t/s | 147.76 t/s | 24.97 t/s | 24.89 t/s |

Both runs kept 10,001 MiB of weights in VRAM, staged 135 MiB
of global KV during prefill, and migrated the global cache to
VRAM before the first decode window. The combined run's migration
took 1.132 s outside the decode timing. The benchmark checker
reported failure for both sustained targets.
[Combined 64K log](results/rdna2-daslab-q8-grouped-tiled-64k.txt)

### FP16 expert GEMM experiment

One paired 4,096 / 64-token `LICENSE` trial used fresh 65,536-token
capacity, batch 2,048, the DASLab IQ3_S GGUF, global Q8_0 KV, sliding
FP32 KV, and both global attention options. The candidate converted
routed expert weights and activations to FP16 in the existing unpack
and gather launches, then used rocBLAS FP32 accumulation and output.
Gate/up activation, down output, and selection code retained their
usual arithmetic apart from the GEMM inputs.

| Expert GEMM inputs | Mean prefill | Prefill windows | Mean decode |
| --- | ---: | ---: | ---: |
| FP32 | 414.76 t/s | 411.48–418.10 t/s | 26.96 t/s |
| FP16 | 367.17 t/s | 365.02–369.35 t/s | 26.97 t/s |

Both kept 10,001 MiB of weights in VRAM. The FP32 run's prompt fit
inside the device-resident global region. The FP16 run staged its
packed global cache and migrated it in 1.057 s before decode.
Both selected greedy ID 11. Their prompt logit RMSE was 0.2820
and their largest absolute difference was 1.0903. Against original
InkDNA on the same prompt IDs and GGUF with Q8_0 KV, 8,192 context
and microbatch 256, the FP32 and FP16 paths each shared nine top-ten
IDs and the same greedy ID. Their respective logit RMSE values
against original InkDNA were 0.3791 and 0.3903. The candidate was
removed after the throughput regression.

### Decode split size

The four-key decode kernel can use `INK_Q8_DECODE_SPAN=384` with
`INK_Q8_DECODE_TILE=1`. The default span is 128. On a synthetic
65,536-position resident Q8_0 cache, three trials of the read and
merge kernels took 0.458–0.480 ms per visit at span 128 and
0.434–0.451 ms at span 384. A separate two-key wave variant took
about 0.476 ms for its read kernel versus 0.437–0.438 ms for the
warm four-key read kernel, and was removed.

On an actual 1,150-token DASLab `LICENSE` prefix, span 128, span
384, and span 384 with graph replay disabled produced the same
eight greedy IDs across the 1,152-position split boundary. The
FP32 and Q8_0 inference regression suite passed.

With span 384 and both global attention options, a fresh unprofiled
DASLab `LICENSE` run used 65,408 prompt tokens, 128 decode steps and
batch 2,048. Both caches used the same global Q8_0 / sliding FP32
precision and placement as the span 128 trial.

| Decode split span | Mean prefill | Slowest prefill window | Mean decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| 128 | 240.77 t/s | 147.76 t/s | 24.97 t/s | 24.89 t/s |
| 384 | 240.68 t/s | 147.74 t/s | 26.28 t/s | 26.26 t/s |

The run covered all 65,536 positions. All four decode windows met
the 25 t/s requirement, while prefill stayed below 500 t/s.
[Span 384 run log](results/rdna2-daslab-q8-span384-64k.txt)

Reproduce the isolated read and merge comparison with the ROCm
headers and runtime installed. The probe generates a synthetic
resident Q8_0 cache and compares merged output with span 128.

```sh
cc -std=c23 -O2 -D__HIP_PLATFORM_AMD__ -Isrc tests/bench-q8-decode.c \
  -lamdhip64 -lm -o /tmp/bench-q8-decode
/tmp/bench-q8-decode build/kernels.co
```

### Packed-half global prefill experiments

The global attention paths below share the DASLab file, fresh 65,536
capacity, batch 2,048, `LICENSE` token IDs and Q8_0 global / FP32
sliding KV. All ran 128 ordinary decode steps with the four-key
kernel and split span 384. Prefill staged 135 MiB of packed KV and
kept 10,001 MiB of weights on the GPU in all three trials.

| Global attention | Mean prefill | Final prefill window | Mean decode |
| --- | ---: | ---: | ---: |
| FP32 rocBLAS, shared KV expansion | 392.33 t/s | 367.57 t/s | 26.45 t/s |
| FP16 rocBLAS inputs, FP32 accumulation | 396.12 t/s | 371.13 t/s | 26.53 t/s |
| Native packed-half flash | 382.37 t/s | 348.79 t/s | 26.46 t/s |

The native path uses packed half-dot instructions in the score and
value products. It computes relative bias inside each query tile
and writes online softmax partials per 1,024-key split. The rocBLAS
FP16 option expands KV once per head group and uses existing
scratch for half probabilities. Both paths keep FP32 scores,
normalizers and GEMM accumulators.

All three paths selected greedy ID 155226 after the 16K prompt.
The FP16 rocBLAS and native paths had logit RMSE 1.3824 and 1.4270
against the FP32 rocBLAS run. At 4,096 prompt IDs, comparison with
original InkDNA on the same DASLab file gave RMSE 0.3791 for FP32
rocBLAS, 0.4071 for FP16 rocBLAS and 0.4116 for native half flash.
All shared nine top-ten IDs with the reference and chose greedy ID
11. The reference used Q8_0 KV throughout, 8,192 context and batch
256. These are fixed-prompt checks.

Use the 16K Q8_0 benchmark command with `INK_Q8_DECODE_TILE=1` and
`INK_Q8_DECODE_SPAN=384`. Set `INK_Q8_EXPAND_ONCE=1` for the
FP32 trial, `INK_Q8_ATTN_F16=1` for half-input BLAS, or
`INK_Q8_FLASH_F16=1` for native flash.
[FP32 log](results/rdna2-daslab-q8-fp32-attention-16k.txt) ·
[FP16 BLAS log](results/rdna2-daslab-q8-f16-attention-16k.txt) ·
[Native flash log](results/rdna2-daslab-q8-native-half-flash-16k.txt)

### Native packed-half flash at 64K

The updated wave32 kernel loads the K and V tiles together and
shares each fragment across the three queries handled by a wave.
Each key pair's softmax probabilities are packed once for the value
product. The benchmark keeps global Q8_0 KV, FP32 sliding KV, and
FP32 accumulators. It starts from empty context and uses 65,408
`LICENSE` prompt tokens, batch 2,048, and 128 ordinary greedy decode
steps. The previous native kernel is available at `e2fa0e3`.

| Configuration | Mean prefill | Slowest prefill window | Mean decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| Prior native kernel | 284.42 t/s | 212.80 t/s | 24.90 t/s | 24.79 t/s |
| Shared K and V tiles | 312.32 t/s | 243.42 t/s | 24.30 t/s | 22.96 t/s |

Each configuration ran once and reached 65,536 positions. Both
kept 10,001 MiB of weights in VRAM. During prefill, each global
visit had 275 device positions and 65,261 mapped host positions,
with a shared 135 MiB staging allocation. The global cache moved
to VRAM before decode. The updated kernel raised mean prefill by
9.8% and the slowest window by 14.4%. Both runs fell short of the
sustained throughput targets. The kernel runs only during
prefill. The shared-expansion FP32 rocBLAS run above still provides
the measured configuration that passes the sustained decode target.
[Prior native run](results/rdna2-daslab-q8-native-half-flash-64k.txt) ·
[Shared-tiles run](results/rdna2-daslab-q8-shared-tiles-64k.txt)

The two builds produced bit-identical prompt logits and matching
text for eight greedy tokens on DASLab. The raw prompt was 50
newline-terminated copies of the multilingual prompt in
`src/verify.c` (1,200 tokens). The run used empty
initial context, 4,096 capacity, batch 512, global Q8_0 and sliding
FP32 KV, the same three environment settings as below, and native
projections. A separate synthetic check matched attention output
bit for bit at up to 65,408 prior positions and 128 queries.

```sh
INK_ROCBLAS=1 ./build.sh
INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384 \
  ./build/inkdna bench --model "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" \
  --q8-kv --adaptive-kv --blas-prefill --file LICENSE --context 65536 \
  --prompt-tokens 65408 --batch 2048 --report-every 2048 \
  --decode-report-every 32 -n 128 > /tmp/inkdna2-flash-64k.log 2>&1
./tests/check-bench.py /tmp/inkdna2-flash-64k.log
```

### Profile of the shared-tile kernel

A separate `INK_PROFILE=1` run at `bd2d8b7` used the preceding 64K
command with 65,408 prompt tokens, empty initial context, 2,048-token
batches, 128 greedy decode steps, global Q8_0 and sliding FP32 KV.
It kept 10,001 MiB of weights in VRAM and staged the 65,261 mapped
positions per visit in a shared 135 MiB device buffer. GPU event
totals include any host submission gaps between recorded events.

| Prefill positions | Global attention | Sliding attention | Expert projections and activation |
| --- | ---: | ---: | ---: |
| 0–2,048 | 0.081 s | 0.414 s | 3.260 s |
| 18,432–20,480 | 1.077 s | 0.435 s | 3.305 s |
| 61,440–63,488 | 3.452 s | 0.454 s | 3.296 s |
| 63,488–65,408 | 3.329 s | 0.417 s | 3.199 s |

Global attention exceeds expert time in the final three windows.
At 61,440–63,488 positions it took 3.452 s versus 8.887 s in the
earlier FP32 rocBLAS global-attention profile with the same Q8_0 cache.
The two categories together account for 6.749 s out of 8.201 s in
that window.
[Shared-tile GPU event log](results/rdna2-daslab-q8-shared-tiles-64k-profile.txt)

### Wider packed-half query tiles and linear cache reads

The packed-half kernel now shares each K/V tile across 16 prompt
positions and all three query heads per KV head. It computes the
device-prefix and tail base addresses per workgroup and indexes
global rows directly. Each K pair uses one FP16 scale and a single
two-byte load for its Q8_0 codes. The kernel still expands KV to
FP16 and uses FP32 accumulators for both dot products.

For the end-to-end comparison, both builds start from empty context
and use the same 65,408 prompt IDs and 128 forced continuation IDs.
The continuation extends the repeated raw `LICENSE` token stream.
Batch and prefill reporting windows are 1,984 tokens. Global KV is
Q8_0, sliding KV is FP32, and decode uses four keys per wave with
384-key splits. The batch leaves enough VRAM to stage the full
mapped tail. All three runs kept 10,001 MiB of weights on the GPU,
with 275 device positions and 65,261 mapped positions per global
visit during prefill. The shared staging buffer was 135 MiB.
Each run moved all global KV to VRAM before timing decode.

| Kernel | Mean prefill | Slowest prefill window | Mean forced decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| Eight query positions, `bd2d8b7` | 308.55 t/s | 243.37 t/s | 25.21 t/s | 25.12 t/s |
| Eight query positions, repeat | 308.40 t/s | 243.27 t/s | 25.21 t/s | 25.10 t/s |
| Sixteen query positions and linear KV reads | 321.35 t/s | 259.18 t/s | 25.23 t/s | 25.16 t/s |

Compared with the first baseline, the updated run raised mean
prefill by 4.1% and the slowest window by 6.5%. It covered all
65,536 positions and passed the sustained decode threshold on the
forced IDs. The 500 t/s prefill threshold remains open.
[Eight-position run](results/rdna2-daslab-q8-eight-query-64k.txt) ·
[Eight-position repeat](results/rdna2-daslab-q8-eight-query-64k-repeat.txt) ·
[Sixteen-position run](results/rdna2-daslab-q8-sixteen-query-64k.txt)

The isolated read and merge probe produced bitwise-identical
attention output across all six cases, including a split cache
with a separate prefix allocation and a pitched tail. With 65,408
prior positions and 128 queries, the split-cache medians were
27.215 ms and 23.091 ms across three timed trials per kernel. Each
trial averaged five read and merge calls.
[Attention probe](results/rdna2-q8-prefill-query-tile-probe.txt)

The Unsloth UD-Q2_K_XL regression used 50 newline-terminated copies
of the multilingual prompt in `src/verify.c` (1,200
tokens), followed by eight greedy outputs. It started with empty
context at capacity 4,096 with batch 512, global Q8_0 and sliding
FP32 KV, native projections, `INK_KV_DEVICE_TOKENS=0`, and the
three attention settings below. A separate DASLab run used the same
setup with `INK_KV_DEVICE_TOKENS=8` to stage the mapped tail. Both
checks produced bitwise-identical prompt logits, matching aggregate
expert counts and identical generated text between builds. The
standard inference suite and both GGUF quant checks passed.

At 65,408 DASLab prompt tokens, all three runs selected greedy ID
155452 from the prompt logits before replaying the forced IDs. The
updated run had logit RMSE 0.5172 and nine shared top-ten IDs against
the first baseline. The baseline repeat had RMSE 0.1231 and shared
all ten IDs against the first baseline. Normalized L1 distances
between aggregate expert counts over all visits were 0.269% for
the updated run and 0.315% for the baseline repeat. The distances
use twice the total number of selections as the denominator.
These measurements leave exact long-context model parity open.

```sh
work=$(mktemp -d)
mkdir "$work/baseline"
git archive bd2d8b7 | tar -x -C "$work/baseline"
INK_ROCBLAS=1 "$work/baseline/build.sh"
INK_ROCBLAS=1 ./build.sh
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
./build/inkdna tokenize --model "$model" --raw --file LICENSE |
  python3 -c 'import sys; ids = sys.stdin.read().split(); print(*(ids[i % len(ids)] for i in range(65408, 65536)))' \
  > "$work/decode.ids"
for name in baseline updated repeat; do
  tree="$work/baseline"
  launcher="$tree/run.sh"
  if [ "$name" = updated ]; then launcher=./build/inkdna; fi
  INK_KV_DEVICE_TOKENS=275 INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384 \
    "$launcher" bench --model "$model" --q8-kv --adaptive-kv --blas-prefill \
    --file LICENSE --context 65536 --prompt-tokens 65408 --batch 1984 --report-every 1984 \
    --decode-report-every 32 --decode-ids "$work/decode.ids" \
    --dump-logits "$work/$name.logits" --record-experts "$work/$name.experts" \
    > "$work/$name.log" 2>&1
done
cc -std=c23 -O2 -D__HIP_PLATFORM_AMD__ -Isrc tests/bench-q8-prefill.c \
  -lamdhip64 -lm -o "$work/bench-q8-prefill"
"$work/bench-q8-prefill" "$work/baseline/build/kernels.co" build/kernels.co
```

### rocBLAS expert stages at 64K

`INK_PROFILE_EXPERTS=1` adds stream timing around each rocBLAS
expert weight unpack, input gather, GEMM, and output scatter.
Use the 1,984-token batch and fixed-ID command above with the
sixteen-query kernel and this environment setting. The profiler
also counts valid routed rows and rows submitted to GEMM across
both projections. Profiled timings include host submission gaps
between events. Use runs without profiling for throughput comparisons.

The DASLab run started from empty context with 65,408 prompt
tokens, 128 forced decode steps, global Q8_0 and sliding FP32 KV.
It kept 10,001 MiB of weights in VRAM. Each global visit started
with 275 device positions and 65,261 mapped positions, backed by a
shared 135 MiB staging buffer.

| Prompt positions | Unpack | Gather | GEMM | Scatter | All expert work | Valid / submitted rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1,984 | 0.733 s | 0.083 s | 2.317 s | 0.079 s | 3.242 s | 1,523,712 / 1,820,160 |
| 19,840–21,824 | 0.759 s | 0.084 s | 2.327 s | 0.079 s | 3.277 s | 1,523,712 / 1,789,648 |
| 61,504–63,488 | 0.766 s | 0.084 s | 2.327 s | 0.079 s | 3.284 s | 1,523,712 / 1,774,784 |
| 63,488–65,408 | 0.765 s | 0.081 s | 2.287 s | 0.077 s | 3.238 s | 1,474,560 / 1,714,176 |

GEMM accounts for about 71% of expert time and unpacking for
another 23%. Padding accounts for about 14–16% of submitted rows
in these windows. The total includes expert reduction and
convolution outside the four individually timed stages.
[Full expert-stage profile](results/rdna2-daslab-q8-expert-stages-64k.txt)

### Transposed expert weights and compact GEMM groups

`INK_EXPERT_TRANSPOSE=1` makes the expert unpack kernel write
column-major FP32 tiles so rocBLAS can use a non-transposed weight
operand. `INK_EXPERT_COMPACT=1` partitions the sorted routed experts
into groups of up to four. The partition balances padded rows against
the cost of additional launches. Both options use the existing FP32
workspace with rocBLAS and apply to eligible batches of at least 512
tokens. The same router supplies the expert IDs and their weights.

The short DASLab trials used the first 3,968 raw `LICENSE` IDs, empty
initial context, batch 1,984, 65,536 capacity, global Q8_0 and sliding
FP32 KV, and no decode. All kept 10,001 MiB of weights in VRAM and
started with 275 device positions, 65,261 mapped positions and a
shared 135 MiB staging buffer.

| Expert path | Mean prefill, trials | Prefill windows |
| --- | ---: | ---: |
| Original rocBLAS layout and grouping | 409.20, 408.24 t/s | 405.21–412.30 t/s |
| Transposed layout and compact groups | 487.57, 488.09 t/s | 483.42–492.81 t/s |

The two combined runs averaged 19.4% higher throughput than the two
controls. A separate profile of the first window showed that expert
unpack fell from 0.733 to 0.462 s and GEMM from 2.317 to 1.797 s.
Expert rows submitted fell from 1,820,160 to 1,598,688 for the same
1,523,712 valid rows. Total expert time fell from 3.242 to 2.449 s.
[Control 1](results/rdna2-daslab-expert-control1-3968.txt) ·
[Control 2](results/rdna2-daslab-expert-control2-3968.txt) ·
[Combined 1](results/rdna2-daslab-expert-candidate1-3968.txt) ·
[Combined 2](results/rdna2-daslab-expert-candidate2-3968.txt) ·
[Combined profile](results/rdna2-daslab-expert-detailed-3968.txt)

All four unprofiled short trials chose greedy ID 220. The other
three shared nine top-ten IDs with the first control. The combined
trials had prompt-logit RMSE 0.2361 and 0.1841 against that control.
The second control had RMSE 0.2718 against the first.

Original InkDNA at `9bd161a2a0dc7318613f258b376cd02adced8359`
used the same prompt IDs and GGUFs, full GPU offload, 8,192
capacity, batch 256, flash attention and Q8_0 for both caches.
For the 3,968-token DASLab prompt, it selected greedy ID 220 and
shared nine top-ten IDs with each combined trial. The first control
and the two combined trials had RMSE 0.3138, 0.2998 and 0.2445
against original InkDNA respectively.

The Unsloth UD-Q2_K_XL check used the 1,200-token multilingual
prompt above. InkDNA2 used 4,096 capacity, batch 512, global Q8_0
and sliding FP32 KV with an eight-position device prefix. The
control and combined path matched the text of eight greedy outputs
from original InkDNA. The prompt-logit RMSE against original
InkDNA was 0.2401 for the control and 0.2444 for the combined
path. The two InkDNA2 paths had prompt-logit RMSE 0.1065 and
aggregate expert count distance 1.066% against each other. The
standard inference suite and both GGUF quantization checks passed.

Reproduce the early windows with both experiment flags unset for
the controls and set for the combined path.

```sh
INK_ROCBLAS=1 ./build.sh
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
for name in control1 combined1 control2 combined2; do
  unset INK_EXPERT_TRANSPOSE INK_EXPERT_COMPACT
  case "$name" in
    combined*) export INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1 ;;
  esac
  INK_KV_DEVICE_TOKENS=275 INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384 \
    ./build/inkdna bench --model "$model" --q8-kv --adaptive-kv --blas-prefill \
    --file LICENSE --context 65536 --prompt-tokens 3968 --batch 1984 \
    --report-every 1984 -n 0 --dump-logits "/tmp/inkdna2-experts-$name.logits" \
    --record-experts "/tmp/inkdna2-experts-$name.experts" \
    > "/tmp/inkdna2-experts-$name.log" 2>&1
done
unset INK_EXPERT_TRANSPOSE INK_EXPERT_COMPACT
```

The combined 64K trial starts from empty context with the same
65,408 prompt IDs and 128 forced decode IDs as the sixteen-query
run. Both use batch 1,984, global Q8_0 and sliding FP32 KV.
The expected prefill placement is 10,001 MiB of weights in VRAM,
275 device positions and 65,261 mapped positions per global visit,
and a 135 MiB shared staging buffer.

```sh
INK_ROCBLAS=1 ./build.sh
work=$(mktemp -d)
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
./build/inkdna tokenize --model "$model" --raw --file LICENSE |
  python3 -c 'import sys; ids = sys.stdin.read().split(); print(*(ids[i % len(ids)] for i in range(65408, 65536)))' \
  > "$work/decode.ids"
INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1 INK_KV_DEVICE_TOKENS=275 \
  INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384 \
  ./build/inkdna bench --model "$model" --q8-kv --adaptive-kv --blas-prefill \
  --file LICENSE --context 65536 --prompt-tokens 65408 --batch 1984 \
  --report-every 1984 --decode-report-every 32 --decode-ids "$work/decode.ids" \
  > "$work/combined-64k.log" 2>&1
./tests/check-bench.py "$work/combined-64k.log"
```

For a separate greedy decode run, replace `--decode-ids "$work/decode.ids"`
with `--temperature 0 -n 128` and use a separate log.

| Expert path | Mean prefill | Slowest prefill window | Mean forced decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| Original layout and grouping | 321.35 t/s | 259.18 t/s | 25.23 t/s | 25.16 t/s |
| Transposed layout and compact groups | 367.32 t/s | 289.29 t/s | 25.31 t/s | 25.22 t/s |

Mean prefill rose 14.3% and the slowest window rose 11.6%. The
combined trial reached 65,536 positions and passed the sustained
decode target on the forced IDs. Prefill still fell below 500 t/s.
Both builds selected greedy ID 155452 before forced decode. Across
the prompt logits, RMSE was 0.4934 and nine top-ten IDs matched.
The normalized aggregate expert count distance was 0.258%.
[Combined 64K run](results/rdna2-daslab-expert-transpose-compact-64k.txt)

### Live late-context attention replay and profiling

The replay runs the eight-query kernel from `bd2d8b7` on the first
global attention visit that reaches the selected prefill slice.
Both reads use the same live queries, packed Q8_0 cache, relative
queries and weights, sink scores and positions. They use the same
merge kernel and compare each merged FP32 value before the attention
gate. The check fails on a bitwise difference, a nonfinite value,
or a slice start the run never reaches.

The eight- and sixteen-query kernels matched bit for bit at visit
5, positions 64,512–64,640, in the 1,920-token final batch. The
128-query slice used 64 splits, a 74,800-byte device-prefix pitch
and a 17,750,992-byte staged-tail pitch. All 393,216 values were
finite. [Live replay record](results/rdna2-daslab-q8-live-replay-64k.txt)

The stage profile uses HIP events for the host-to-device KV copy,
the packed-half attention kernel, and the partial merge.
The global-attention total also includes KV writes and gaps between
events. Capture the replay, profile, and throughput in separate runs.

The instrumented DASLab runs used the RX 6750 XT and HIP 7.15,
starting from empty context with 65,408 raw `LICENSE` tokens, batch
1,984, 65,536 capacity, global Q8_0 and sliding FP32 KV, and no
decode. Prefill kept 10,001 MiB of weights in VRAM, with 275 device
KV positions and 65,261 mapped host positions per global visit.
The shared KV staging buffer was 135 MiB.

| Prompt positions | KV staging | Packed-half attention | Partial merge | All global attention | All expert work |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–1,984 | 2.330 ms | 53.665 ms | 2.040 ms | 71.023 ms | 2,445.292 ms |
| 61,504–63,488 | 83.532 ms | 2,706.093 ms | 64.021 ms | 2,868.633 ms | 2,517.797 ms |
| 63,488–65,408 | 86.019 ms | 2,694.632 ms | 49.235 ms | 2,844.382 ms | 2,472.757 ms |

The packed-half kernel accounts for 94.7% of global attention time
in the final window. Expert GEMM alone accounts for 1.805 s in
that window. The target budget for the 1,920 tokens is 3.840 s.
[Stage profile](results/rdna2-daslab-late-attention-profile-64k.txt)

```sh
work=$(mktemp -d)
mkdir "$work/baseline"
git archive bd2d8b7 | tar -x -C "$work/baseline"
INK_ROCBLAS=1 "$work/baseline/build.sh"
INK_ROCBLAS=1 ./build.sh
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
export INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1 INK_KV_DEVICE_TOKENS=275
export INK_Q8_FLASH_F16=1 INK_Q8_DECODE_TILE=1 INK_Q8_DECODE_SPAN=384
args=(bench --model "$model" --q8-kv --adaptive-kv --blas-prefill
      --file LICENSE --context 65536 --prompt-tokens 65408 --batch 1984
      --report-every 1984 --decode-report-every 32)
INK_Q8_PREFILL_REPLAY="$work/baseline/build/kernels.co" INK_Q8_PREFILL_REPLAY_AT=64512 \
  ./build/inkdna "${args[@]}" -n 0 > "$work/replay.log" 2>&1
INK_PROFILE_ATTENTION=1 INK_PROFILE_EXPERTS=1 \
  ./build/inkdna "${args[@]}" -n 0 > "$work/profile.log" 2>&1
```

### Coalesced value tiles and tuned register allocation

Each lane now loads its four value features for a key pair together
and stores them in a shared-memory vector. The value dot reads the
same vector per lane. Its FP16 packing, FP32 accumulation, and
partial merge use the existing arithmetic order. The 512-thread tile
uses a HIP launch bound tuned on the RX 6750 XT. With HIP 7.15,
the reported VGPR count fell from 101 to 64. The tuned kernel
reports six VGPR spills.

The isolated probe compared the two sixteen-query kernels with the
same synthetic Q8_0 cache, inputs, split span, and merge. At 65,408
prior positions and 128 queries on the pitched split cache, median
read and merge time over three trials dropped from 23.042 to
19.612 ms (14.9%). Each trial averaged five calls and generated
zero tokens. Every merged value matched bit for bit across all
six probe cases.
[Sixteen-query comparison](results/rdna2-q8-prefill-value-tile-probe.txt)

The tuned kernel also matched all 393,216 merged FP32 values from
`bd2d8b7` at the live DASLab slice beginning at 64,512. The replay
used a 128-query slice with the same staged-tail pitch and 64 splits
as the earlier check.
[Tuned live replay](results/rdna2-daslab-q8-value-tile-replay-64k.txt)

```sh
mkdir "$work/sixteen"
git archive e8e7a1e | tar -x -C "$work/sixteen"
INK_ROCBLAS=1 "$work/sixteen/build.sh"
cc -std=c23 -O2 -D__HIP_PLATFORM_AMD__ -Isrc tests/bench-q8-prefill.c \
  -lamdhip64 -lm -o "$work/bench-q8-prefill"
"$work/bench-q8-prefill" "$work/sixteen/build/kernels.co" build/kernels.co --same-tile
```

Use the model, environment, and `args` from the live replay recipe
for the end-to-end benchmarks. The fixed IDs continue the repeated
raw `LICENSE` stream. The greedy run selects each next token from
the current logits. The CLI now keeps the peak logit in a scalar
during the vocabulary scan. It preserves the first index on ties.

```sh
./build/inkdna tokenize --model "$model" --raw --file LICENSE |
  python3 -c 'import sys; ids = sys.stdin.read().split(); print(*(ids[i % len(ids)] for i in range(65408, 65536)))' \
  > "$work/decode.ids"
"$work/sixteen/run.sh" "${args[@]}" --temperature 0 -n 128 > "$work/greedy-control.log" 2>&1
./build/inkdna "${args[@]}" --decode-ids "$work/decode.ids" > "$work/forced.log" 2>&1
./build/inkdna "${args[@]}" --temperature 0 -n 128 > "$work/greedy.log" 2>&1
./tests/check-bench.py "$work/forced.log"
./tests/check-bench.py "$work/greedy.log"
```

The runs started from empty context with 65,408 prompt tokens,
batch 1,984, and 128 decode steps. They used global Q8_0 and
sliding FP32 KV. Prefill kept 10,001 MiB of weights in VRAM
and staged the mapped KV tail through a shared 135 MiB buffer.
Each global visit started with 275 device positions and 65,261
mapped positions. All global KV moved to VRAM before decode timing.

| Kernel and decode mode | Mean prefill | Slowest prefill window | Mean decode | Slowest decode window |
| --- | ---: | ---: | ---: | ---: |
| Previous kernel, fixed IDs | 367.32 t/s | 289.29 t/s | 25.31 t/s | 25.22 t/s |
| Tuned kernel, fixed IDs | 382.01 t/s | 308.23 t/s | 25.35 t/s | 25.28 t/s |
| Previous kernel and sampler, greedy | 366.84 t/s | 289.40 t/s | 25.02 t/s | 24.94 t/s |
| Tuned kernel and sampler, greedy | 382.09 t/s | 308.14 t/s | 25.23 t/s | 25.12 t/s |

Both tuned runs covered all 65,536 positions. With fixed IDs,
mean prefill rose 4.0% and the slowest window improved 6.5%.
Every tuned decode window met 25 t/s in both runs. Prefill remains
below the 500 t/s target.
[Fixed-ID run](results/rdna2-daslab-q8-value-tile-forced-64k.txt) ·
[Greedy control](results/rdna2-daslab-q8-greedy-control-64k.txt) ·
[Tuned greedy run](results/rdna2-daslab-q8-value-tile-greedy-64k.txt)

The inference suite passed with packed-half attention enabled.
Both model quantization checks returned zero maximum absolute
error against the original decoders. The updated sampler produced
the same Unsloth text for eight-token greedy and seeded
temperature-0.7 checks against the previous sampler.
