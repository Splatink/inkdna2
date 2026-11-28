# InkDNA2 handoff

Inkling 2 Mini is the target on the Radeon RX 6750 XT (12 GiB, Navi 22,
gfx1030 build target). Start with the installed
`~/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf`. Keep the independent C23
engine and wave32 HIP kernels. The target is at least 65,536 tokens of
context, with 500 prompt tokens/s and 25 generated tokens/s sustained
as the context fills.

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

## Investigate RedStrata

1. Pin the RedStrata revision and reproduce its ordinary single-token
   decode mode on the local RX 6750 XT, using the local gfx1030 build
   target. Record the build flags, HIP version, GGUF hash, environment
   options, expert-profile provenance, and runtime arguments. Use
   Tideglass Unbound v3 to reproduce the published result. The installed
   UD-Q2_K_XL is the InkDNA2 regression baseline. For a same-file
   comparison, start by checking InkDNA2 support for RedStrata’s
   documented UD-IQ4_XS, including expert spill.
   [RedStrata build and settings](https://github.com/0FL01/RedStrata#run-inkling-2-mini)
2. Use identical prompt IDs from empty KV, a matched batch size,
   and an identical fixed continuation with aligned timing boundaries.
   Start at 2K and 16K and extend to near 64K. Capture repeat unprofiled
   runs, mean and final-window prefill, decode windows, VRAM, host
   placement, and expert hit rates. Report every configuration
   difference that remains, including cache precision. Use separate
   profiled runs for attribution and leave other GPU workloads running.
3. Trace dense Q8_0 global attention and exact compact sliding-window
   KV first. Find where RedStrata quantizes and reads cache rows, how
   it fuses relative attention, and where its workspace and KV
   allocations live. Measure KV traffic, device residency and kernel
   time. Compare those results against InkDNA2's split FP32 BLAS path
   and original InkDNA's Q8_0 baseline.
   [RedStrata KV deployment notes](https://github.com/0FL01/RedStrata/blob/main/docs/goals/2026-11-25-adaptive-global-kv/production.md)
4. Trace expert routing and batching next. Measure GPU/CPU overlap,
   expert placement and hit rate, host transfers, launch count, and time
   spent in quantized projections. Test documented speed options in
   controlled groups and isolate the settings that account for the
   largest changes. Use the ordinary, non-speculative path for the
   baseline.
5. Implement independently and verify each increment. Preserve expert
   selections, convolution history, relative attention, and loop
   messages. Compare logits and greedy tokens with original InkDNA on
   fixed inputs, then run full-window benchmarks. Document commands,
   prompt length, prior context, batch size, generation length, cache
   precision, and results. Commit each verified milestone.

## Evaluate DASLab IQ3_S

Start with `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (3.50 bpw), the
largest DASLab variant. It has 10.50 GB of weights excluding the
0.93 GB BF16 token embedding and the highest task average in the
publisher's evaluation. Keep the embedding table in host memory and
extend InkDNA2's row staging to accept BF16 alongside IQ4_XS. Verify the
remaining tensor types and layout, then compare logits and greedy
tokens against a compatible reference using the exact same GGUF.
[DASLab model card](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

Measure 64K KV residency, expert spill, and sustained prefill and decode
alongside task results. Keep DASLab Q2_K_XL as the lower-VRAM comparison
if IQ3_S cannot meet the throughput targets. Treat this as a quant
evaluation alongside the RedStrata investigation. An engine speed
comparison requires the exact same GGUF on both engines.
