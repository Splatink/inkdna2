# InkDNA2

An independent C23 inference engine for Inkling-2-Mini-UD-Q2_K_XL on the AMD Radeon RX 6750 XT. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. The build links AMD's HIP runtime and PCRE2.

**Performance status.** Full 65,536-token runs measured 133.21 prompt tokens/s and 19.79 generated tokens/s with native kernels, and 150.26 prompt tokens/s and 18.14 generated tokens/s with FP32 dense prefill through rocBLAS. A 2,048-token run with optional FP32 rocBLAS averaged 388.86 prompt tokens/s and 27.67 generated tokens/s. The sustained 64K targets of 500 and 25 tokens/s remain unmet. See [benchmark results and methodology](docs/benchmarks.md).

## Run

Install a C23 compiler with the C23 standard headers, the HIP compiler and AMD runtime, and libpcre2 development headers. The tested host compiler is GCC 15.3. Build and start generation:

```sh
./build.sh
./run.sh 64k -p 'Write a minimal HTML page with the title Hello.'
./run.sh 64k-low-scratch --file prompt.txt -n 128
./run.sh 64k-long --file large-prompt.txt -n 128
```

| Preset | Total context | Maximum prefill microbatch |
| --- | ---: | ---: |
| `64k` (default) | 65,536 | 1,024 |
| `64k-low-scratch` | 65,536 | 128 |
| `64k-long` | 65,536 | 1,024 (adaptive KV for decode) |

The model defaults to `~/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf`. Use `--model PATH` or set `INK_MODEL` to change it. Run `./run.sh --help` for the full CLI. Run `./run.sh` for an interactive prompt, use `--file -` to read from stdin, or add `--raw` for base completion. Use `--temperature 0` for greedy generation.

The context size counts both prompt and generated tokens. Generation stops at the context limit. By default, the weights stay on the GPU and excess FP32 full-attention cache rows are mapped from RAM. Use `--adaptive-kv` to move the full KV cache to VRAM before a generation that would use mapped cache rows. `--gpu-kv` places the entire cache in VRAM from startup. All placements retain the original packed weights and FP32 KV values.

## Optional FP32 BLAS prefill

With rocBLAS development files and the applicable RDNA2 kernel library installed:

```sh
INK_ROCBLAS=1 ./build.sh
./run.sh 64k-long --blas-prefill --file large-prompt.txt -n 128
```

This uses FP32 BLAS for large dense and expert projections and qualifying full-attention prefill batches. The custom kernels handle sliding-window attention, smaller workloads, and generation.

## Verify and benchmark

```sh
./tests/verify-inference.sh
./tests/verify-quant.sh
./run.sh bench --prompt-tokens 2048 --batch 1024 -n 128
./run.sh bench --file /usr/share/common-licenses/GPL-3 \
  --prompt-tokens 65408 --batch 1024 -n 128 --report-every 1024 --decode-report-every 32
```

The quantization check uses the original InkDNA checkout as an optional test oracle. Set `INK_REF` to its built engine directory. The runtime has no dependency on that checkout.

See [engine internals](docs/architecture.md) for model execution, memory placement, and source attribution.
