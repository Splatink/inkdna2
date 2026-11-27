# InkDNA2

An independent C23 inference engine for Inkling-2-Mini-UD-Q2_K_XL on the AMD Radeon RX 6750 XT. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. The build links AMD's HIP runtime and PCRE2.

**Performance status.** The latest measured 65,536-token run averaged 291.73 prompt tokens/s and 16.92 generated tokens/s near the limit. Its first prefill window reached 526.19 tokens/s and its last reached 202.26. The sustained targets of 500 and 25 tokens/s remain unmet. See [benchmark results and methodology](docs/benchmarks.md) and the [session handoff](HANDOFF.md).

## Run

Install CMake 3.21 or newer, Ninja, a C23 compiler with the C23 standard headers, the HIP compiler and AMD runtime, and libpcre2 development headers. The tested host compiler is GCC 15.3. Build and start generation:

```sh
./build.sh
./run.sh 64k -p 'Write a minimal HTML page with the title Hello.'
./run.sh 64k-low-scratch --file prompt.txt -n 128
./run.sh 64k-long --file large-prompt.txt -n 128
```

`build.sh` configures and builds with CMake and Ninja. `run.sh` starts the existing build. You can also invoke them directly:

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

Pass `-DINK_ROCBLAS=ON` to the CMake configure command to enable the optional rocBLAS build. CMake writes `inkdna2` and `kernels.co` to the build directory.

| Preset | Total context | Maximum prefill microbatch |
| --- | ---: | ---: |
| `64k` (default) | 65,536 | 1,024 |
| `64k-low-scratch` | 65,536 | 128 |
| `64k-long` | 65,536 | 1,024 (adaptive KV for decode) |
| `64k-fast` | 65,536 | 4,096 (adaptive KV and optional rocBLAS) |

The CLI searches the current user’s `~/.models` for a GGUF. It prefers `Inkling-2-Mini-UD-Q2_K_XL.gguf`, then a single matching Inkling 2 Mini Q2_K_XL filename, then the sole GGUF in the directory. Use `--model PATH` or set `INK_MODEL` to override discovery or resolve an ambiguous match. Run `./run.sh --help` for the full CLI. Run `./run.sh` for an interactive prompt, use `--file -` to read from stdin, or add `--raw` for base completion. Use `--temperature 0` for greedy generation.

The context size counts both prompt and generated tokens. Generation stops at the context limit. By default, the weights stay on the GPU and excess FP32 full-attention cache rows are mapped from RAM. Use `--adaptive-kv` to move the full KV cache to VRAM before a generation that would use mapped cache rows. `--gpu-kv` places the entire cache in VRAM from startup. All placements retain the original packed weights and FP32 KV values.

## Optional FP32 BLAS prefill

With rocBLAS development files and the applicable RDNA2 kernel library installed:

```sh
INK_ROCBLAS=1 ./build.sh
./run.sh 64k-fast --file large-prompt.txt -n 128
```

This uses FP32 BLAS for large dense and expert projections and qualifying full and sliding-window attention slices. The custom kernels handle smaller workloads and generation.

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

## License

InkDNA2 is licensed under [GNU GPL version 3 only](LICENSE). The ggml codebook constants retain their [MIT notice](LICENSE.ggml).

## Bonsai 2.5 text

```sh
./build.sh
./run.sh bonsai -p 'Explain how DNS caching works.' -n 64
```

The `bonsai` preset selects
`~/.models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` and starts with a
4,096-token context. Use `--model` or `INK_MODEL` for an explicit path,
`--context` to change capacity, and `--effort none` to disable thinking
in the single-turn template. The preset uses a prompt batch limit of 64, FP16 KV, and plain
autoregressive decoding. Use `--batch` to change the prompt batch limit. Pass `--q4-kv` to use
GPU-resident Q4_0 keys and values. See
[reference results](docs/bonsai-reference.md) for the fidelity and
throughput measurements.

An `INK_ROCBLAS=1 ./build.sh` build also accepts `--blas-prefill`
for Bonsai. This uses FP16 projection operands with FP32 accumulation
on larger prompt batches. Its GPU scratch use and logit comparisons
are recorded in the reference results.

### Image prompts

The Bonsai CLI accepts one PNG before the text of a single-turn chat
prompt. Building the CLI requires libpng development headers.

```sh
./run.sh bonsai --image photo.png --effort none -p 'What is in the image?'
```

The matching Q8_0 projector is discovered under `~/.models`. Override
it with `--mmproj PATH` or `INK_MMPROJ`. The decoder context includes
one KV slot per merged visual patch, in addition to the text tokens.

For the embedded draft head, pass `--mtp --temperature 0` on a Bonsai
text run. Each speculative step proposes one token, verifies it with
the main model, and reports accepted drafts at the end.
