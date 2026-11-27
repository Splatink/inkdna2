# InkDNA2

An independent C23 inference engine for Inkling-2-Mini-UD-Q2_K_XL on the AMD Radeon RX 6750 XT. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. The build links AMD's HIP runtime and PCRE2.

**Performance status.** The engine runs the model and supports a 65,536-token cache. A 2,048-token prompt run sustained 26.04 generated tokens/s over 64 steps and averaged 182.83 prompt tokens/s. The completed 65,536-token run averaged 108.48 tokens/s prefill and 2.92 tokens/s decode near the context limit. The sustained targets remain unmet. See [benchmark results and methodology](docs/benchmarks.md).

## Run

Install a C23 compiler with the C23 standard headers, the HIP compiler and AMD runtime, and libpcre2 development headers. The tested host compiler is GCC 15.3. Build and start generation:

```sh
./build.sh
./run.sh 64k -p 'Write a minimal HTML page with the title Hello.'
./run.sh 64k-low-scratch --file prompt.txt -n 128
```

| Preset | Total context | Maximum prefill microbatch |
| --- | ---: | ---: |
| `64k` (default) | 65,536 | 1,024 |
| `64k-low-scratch` | 65,536 | 128 |

The model defaults to `~/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf`. Use `--model PATH` or set `INK_MODEL` to change it. Run `./run.sh --help` for the full CLI. Run `./run.sh` for an interactive prompt, use `--file -` to read from stdin, or add `--raw` for base completion. Use `--temperature 0` for greedy generation.

The context size counts both prompt and generated tokens. Generation stops at the context limit. By default, the weights stay on the GPU and excess FP32 full-attention cache rows are mapped from RAM. Use `--adaptive-kv` to move the full KV cache to VRAM before a generation that would use mapped cache rows. `--gpu-kv` places the entire cache in VRAM from startup. All placements retain the original packed weights and FP32 KV values.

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
