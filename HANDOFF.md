# InkDNA2 handoff

InkDNA2 runs **Ternary Bonsai 2.5 27B** text inference on the Radeon RX
6750 XT. Keep the C23 host and independent wave32 HIP backend. The
Inkling-2-Mini-UD-Q2_K_XL engine remains the regression baseline.

```sh
./build.sh
./run.sh bonsai --q4-kv -p 'Explain how DNS caching works.'
INK_ROCBLAS=1 ./build.sh
./run.sh bonsai --blas-prefill --batch 256 --q4-kv -p 'Explain how DNS caching works.'
```

The Bonsai text path keeps its weights, KV, recurrent state, and scratch
on the GPU. It supports FP16 and Q4_0 KV, batched prefill, and plain
autoregressive decode. A batch-1 Q4_0 run allocated 262,144 positions
and verified five of them. Filled 64K and maximum-context tests, both
throughput targets, the vision path, and embedded MTP are still open.
See [Bonsai reference and benchmark results](docs/bonsai-reference.md)
for the latest measurements and comparisons.

## Bonsai target and implementation sequence

The development machine has these files under `~/.models`:

| File | Purpose | Observed size |
| --- | --- | ---: |
| `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | Dense ternary model with multi-token prediction head | 6,232,818,944 bytes |
| `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` | Matching vision encoder and projector for image inputs | 629,246,976 bytes |

The reason for the pivot is expected task quality. The working hypothesis is that Bonsai 2.5's dense Qwen-derived graph will solve the user's coding and long-context tasks better than the current 2-bit Inkling loop model. Confirm this with matched tasks and task success, since architecture and packing alone cannot establish quality. [PrismML model card](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)

1. Establish a reference with a runtime that supports the exact `PTQ1_0` file and projector. Verify text logits and greedy tokens with MTP disabled, then verify image inputs and MTP separately. Keep the reference runtime external to the custom engine.
2. Implement the Bonsai text graph, including Gated DeltaNet recurrent state, gated full attention with rotary positions, and dense feed-forward layers. Implement the GGUF's ternary decoding, per-block scales, and matching Hadamard transform on activations. Add model and projector discovery through `~/.models` with explicit overrides. Verify the projector output and visual token positions before measuring multimodal speed. [Qwen base architecture](https://huggingface.co/Qwen/Qwen3.8-27B) · [PrismML weight representation](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF#weight-representation-ternary-g128)
3. Keep weights, KV, recurrent state, and inference scratch on the GPU. Include the encoder and projector in the memory budget for vision runs. Use a higher-precision KV baseline for fidelity comparisons at a context where it fits. Benchmark **Q4_0 KV** as the requested long-context option and measure its quality impact separately from weight packing. Verify all-GPU operation at 65,536 positions, then measure the maximum practical text and vision context. The smaller model is expected to leave more room for KV, but the actual ceiling depends on the GGUF metadata, scratch, recurrent state, and available VRAM.
4. Prioritize late-context prefill and tune the packed ternary projections, recurrent layers, and attention for RDNA 2 based on profiles. The targets remain **500 prompt tokens/s and 25 generated tokens/s sustained**. Report window rates at 64K and at longer validated contexts, along with VRAM use, KV format, and MTP settings. Benchmark plain and MTP decode separately and count emitted tokens. Verify each optimization against the reference and commit each meaningful milestone.

## Current Inkling build and run

```sh
./build.sh
./run.sh 64k -p 'Explain how DNS caching works.'

# Optional FP32 rocBLAS prefill path
INK_ROCBLAS=1 ./build.sh
./run.sh 64k-fast --file prompt.txt -n 128
```

`build.sh` wraps CMake and Ninja. `run.sh` launches the existing build and discovers the model in the current user's `~/.models`. Use `--model` or `INK_MODEL` to override discovery. See [README.md](README.md) for dependencies and presets.

## Verified Inkling results

| Engine | KV precision | Prefill microbatch | Mean prefill | Mean decode near 64K |
| --- | --- | ---: | ---: | ---: |
| Original InkDNA | Q8_0 | 2,048 | 290.81 t/s | 24.93 t/s |
| InkDNA2, prior wide-attention build | FP32 | 4,096 | 286.24 t/s | 21.22 t/s |
| InkDNA2, sliding-window BLAS and larger expert tiles | FP32 | 4,096 | 291.73 t/s | 16.92 t/s |

The current build reached 526.19 and 505.44 t/s in the first two prefill windows and 202.26 t/s in the last. Decode windows ranged from 13.56 to 21.23 t/s. The comparison used matched prompt token IDs. Cache precision, microbatch size, and decode counting vary between engines. See [benchmark methodology](docs/benchmarks.md) and the [latest full-run log](docs/results/rdna2-64k-sliding-blas.txt).

Both build configurations compiled. `./tests/verify-inference.sh` passed its tokenizer, graph replay, batch consistency, and adaptive KV migration checks. `./tests/verify-quant.sh` found zero error on sampled real rows across 15 formats against the original engine's decoder. That check requires a built reference checkout, configurable with `INK_REF`. In a separate 4,096-token comparison, the latest FP32 path matched the previous greedy token and had a maximum final-logit difference of `1.99e-4`.

```sh
INK_ROCBLAS=1 ./build.sh
./run.sh bench --adaptive-kv --blas-prefill --file LICENSE \
  --prompt-tokens 65408 --batch 4096 --report-every 4096 --decode-report-every 32 \
  -n 128 > /tmp/inkdna2-64k.log 2>&1
./tests/check-bench.py /tmp/inkdna2-64k.log
```

The tracked `LICENSE` is byte-identical to the system GPLv3 file used as the recorded prompt. The checker returns a failing status when any measured window falls below its target, even when coverage is complete.

## Hardware and compatibility

- The RX 6750 XT has 40 compute units, a 13.31 TFLOP/s peak for FP32 vector arithmetic, 432 GB/s of peak GDDR6 bandwidth, and 96 MB of Infinity Cache. RDNA 2 can run matrix multiplications on vector units and has packed FP16 dot products with FP32 accumulation. AMD's wave-level matrix tile instructions (WMMA) arrived with RDNA 3. Converting FP32 operands to FP16 can round the inputs even when the accumulator stays FP32. [RX 6750 XT specifications](https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6750-xt.html) · [RDNA 2 instruction reference](https://releases.llvm.org/18.1.6/docs/AMDGPU/AMDGPUAsmGFX1030.html) · [AMD WMMA overview](https://gpuopen.com/learn/wmma_on_rdna3/)
- Near 64K, full attention and expert projections alone would require roughly 9.5 TFLOP/s at 500 t/s, about 71% of peak FP32. This is an arithmetic estimate. Staging and kernel overhead also matter. During decode, scanning the 4 GiB full-attention KV cache once per token at 25 t/s would consume about 107 GB/s before other traffic. Short-prompt NVIDIA figures illustrate the benefit of specialized matrix hardware and optimized kernels. A comparison to this project needs the same model, precision, and position in the context.
- The supplied GGUF filename is a discovery preference. The engine checks the `inkling2_loop` graph, fixed dimensions, tensor layout, and an IQ4_XS **token embedding tensor**. The supplied Q2_K_XL model uses mixed quantization. IQ4_XS on the embeddings alone says nothing about whether the rest of the file fits. See [model validation](src/engine.c) and [kernel dimensions](src/kernel_types.h).
- The 15.7 GB Inkling-2-Mini-UD-IQ4_XS variant remains untested. The standard prefill placement loads the projection weights into VRAM at startup. `--gpu-kv` can spill experts to RAM from startup if the layout fits the existing checks and placement budget. Expert matrices with spilled weights bypass the current rocBLAS prefill path. Batched staging for those experts is an unmeasured improvement candidate.

## Deferred Inkling experiments

- Start with an unprofiled 64K baseline and a separate `INK_PROFILE=1` run for attribution. Track the final prefill window as well as the overall mean. Repeat unprofiled runs to quantify the observed decode variability.
- Inspect FP32 full-attention staging and the two-span GEMMs in [src/engine.c](src/engine.c). A candidate for measurement is staging the resident prefix and mapped tail into one contiguous GPU buffer before attention. Compare the extra copy and scratch cost against the split GEMMs. The candidate has no recorded timing or correctness result.
- For a larger kernel change, try a wave32 full-attention tile that shares each KV tile across multiple query positions and the three query heads associated with each KV head. Inkling's fixed 128-element heads simplify register and shared-memory tiling. Keeping scores on-chip could reduce VRAM traffic while retaining FP32.
- The optional BLAS path also covers sliding attention and grouped experts. [src/kernels.hip](src/kernels.hip) applies the causal and sliding masks, relative bias, and attention sinks. Compare final logits and greedy tokens when changing this path, including after a sliding-ring wrap and a full-cache spill.
- FP8 KV reduced memory use but slowed the measured 64K run and changed logits. Shipped presets use FP32 KV. The experiment is on the original checkout's local `experiment/fp8-kv` branch at `4dd438a`. A fresh remote clone has the [FP8 results](docs/results/rdna2-64k-fp8-experiment.txt).

Follow [AGENTS.md](AGENTS.md) for model fidelity, benchmark reporting, and milestone commits. [docs/architecture.md](docs/architecture.md) covers execution order and memory placement.
