# InkDNA2 handoff

Inkling 2 Mini is the target on the Radeon RX 6750 XT (12 GiB, Navi 22,
gfx1030 build target). Start with the installed
`~/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf`. Keep the independent C23
engine and wave32 HIP kernels. The target is at least 65,536 tokens of
context, with 500 prompt tokens/s and 25 generated tokens/s sustained
as the context fills.

Start with the [session checkpoint](#session-checkpoint) for the
latest benchmark and the late-context attention experiment.

```sh
./build.sh
./run.sh 64k -p 'Explain how DNS caching works.'
./tests/verify-inference.sh
./tests/verify-quant.sh
```

The quant verifier requires a built original InkDNA reference checkout
(configurable with `INK_REF`). See [README.md](README.md) for presets.

## Recorded baselines

| Engine | Prompt / decode tokens | Prefill batch | KV | Mean prefill | Decode |
| --- | ---: | ---: | --- | ---: | ---: |
| InkDNA2, FP32 sliding attention and expert BLAS | 65,408 / 128 | 4,096 | FP32 | 291.73 t/s | 16.92 t/s |
| Original InkDNA | 65,408 / 128 | 2,048 | Q8_0 | 290.81 t/s | 24.93 t/s |
| RedStrata, Tideglass Unbound v3 | 65,536 / 128 forced | 2,048 deployed setting | Q8_0 | 856.6 t/s | 36.48 t/s |

The two local records use matched prompt IDs and start from empty
context. The InkDNA2 run's first prefill window reached 526.19 t/s and
the final window reached 202.26 t/s. It placed 8,469 MiB of weights in
VRAM, with only 8,155 full-attention KV positions per visit on device
and 57,381 mapped to host memory. Reproduce the run with the tracked
`LICENSE`, which matches the recorded GPLv3 input byte for byte.
[Local benchmark methodology](docs/benchmarks.md) ·
[InkDNA2 run log](docs/results/rdna2-64k-sliding-blas.txt)

```sh
INK_ROCBLAS=1 ./build.sh
./run.sh bench --adaptive-kv --blas-prefill --file LICENSE \
  --prompt-tokens 65408 --batch 4096 --report-every 4096 \
  --decode-report-every 32 -n 128 > /tmp/inkdna2-64k.log 2>&1
./tests/check-bench.py /tmp/inkdna2-64k.log
```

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

## Implement the RedStrata performance techniques first

The priority is to identify and independently implement the techniques
behind RedStrata's throughput. The target workload for the resulting
InkDNA2 implementation is **DASLab IQ3_S**. Use the installed Unsloth
UD-Q2_K_XL as the regression baseline while developing the fast path.

1. Pin RedStrata's revision and trace the ordinary single-token HIP path
   used in its published Tideglass Unbound v3 runs. Start with dense Q8_0
   global KV, exact compact sliding-window KV, and fused relative
   attention. Follow cache writes and reads, tile reuse, and workspace
   allocations. Contrast these with InkDNA2's split FP32 BLAS path and
   original InkDNA's Q8_0 baseline.
   The pinned source trace is in [RedStrata attention](docs/redstrata-attention.md).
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

InkDNA2 now has opt-in global Q8_0 KV with staged host prefill and
adaptive decode migration. DASLab reaches all 65,536 positions with
this cache. The 65,408-token prompt averaged 239.01 t/s and 128 decode
steps averaged 21.56 t/s. Global attention accounted for 8.887 s in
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

## Benchmark InkDNA2 on DASLab IQ3_S

The 3.50 bpw GGUF is installed at
`~/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11,425,259,648 bytes).
Select it explicitly with `--model`. The engine stages BF16 embedding
rows from the host-mapped GGUF alongside the existing IQ4_XS route.
The DASLab file also needs IQ4_NL and IQ3_S for expert weights. Both
now dispatch through decode, tiled prefill, and optional rocBLAS unpack.
The gfx1030 rocBLAS build passed, and host execution of the scalar and
octet decoders matched original InkDNA's ggml dequantizers on sampled
rows from both installed models. On DASLab the maximum absolute error
for BF16, IQ4_NL and IQ3_S was zero across 294,912, 147,456 and 294,912
values respectively. A subsequent RX 6750 XT run passed both GPU quant
checks. Original InkDNA and InkDNA2 agreed on eight greedy IDs for
the multilingual prompt with the same DASLab file and FP32 KV. The
2K and 16K DASLab baselines and first-step logit differences are in
[the benchmark record](docs/benchmarks.md#daslab-iq3_s-on-the-fp32-path).

On the target GPU, run both quant checks and then compare logits and
greedy tokens against a compatible reference loading the exact same file.

```sh
INK_ROCBLAS=1 ./build.sh
./tests/verify-quant.sh
INK_MODEL="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" ./tests/verify-quant.sh
./run.sh --model "$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" -p 'Explain DNS caching.' -n 1
```

[DASLab model card](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

Use fresh KV, the same prompt IDs and forced continuation as the
published RedStrata runs where available, a matched batch size and KV
precision, and aligned timing boundaries. Run repeated unprofiled
trials at 2K, 16K and 64K. At 64K, aim to reach or exceed RedStrata's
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

With `INK_EXPERT_TRANSPOSE=1 INK_EXPERT_COMPACT=1` and the
sixteen-query packed-half configuration below, `88a2926` reached
65,536 positions on DASLab IQ3_S from empty context with 65,408
prompt tokens, batch 1,984, 128 forced decode IDs, global Q8_0 and
sliding FP32 KV. Prefill averaged 367.32 t/s with a minimum window
of 289.29 t/s. Forced decode averaged 25.31 t/s with a minimum of
25.22 t/s. Prefill still falls short of the 500 t/s window target.
On the first 3,968 prompt tokens, two trials averaged 487.57 and
488.09 t/s. The matched control trials measured 409.20 and
408.24 t/s. Among the timed expert stages, GEMM remains the
largest, at 1.797 s in the first 1,984-token window.
[Expert prefill benchmark](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups)

### Resume late-context attention

1. Capture identical Q, packed K/V, relative queries and weights,
   sink scores, and positions from a real DASLab prefill slice
   near 64K. Preserve the device/tail pitches and cache boundary.
   Replay the slice through the eight-query kernel at `bd2d8b7`
   and the sixteen-query kernel introduced in `76f9aff`. Compare
   the merged FP32 attention output before gating and routing.
   Synthetic inputs and short prompts matched bit for bit. Full
   model logits varied between repeated 64K runs, so exact parity
   on real late-context inputs remains open.
2. On the expert-optimized configuration, time staging, attention
   and partial merging separately in the final prefill windows.
   The combined run processed the final 1,920 tokens in 6.637 s
   against a 3.840 s budget at 500 t/s. The earlier sixteen-query
   profile spent 2.845 s in global attention for that window.
   Use a separate unprofiled run to measure the selected change.
3. Repeat the fixed-ID 64K benchmark for comparability, then check
   128 ordinary greedy decode steps on the same configuration.
   The latest run passed the decode target with forced IDs.
   [Current 64K recipe](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups)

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
