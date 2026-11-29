# InkDNA2

An independent C23 inference engine for Inkling 2 Mini on the AMD Radeon RX 6750 XT, targeting the [DASLab GSQ-RCO IQ3_S GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF). It also supports the Unsloth UD-Q2_K_XL regression model. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. The build links AMD's HIP runtime and PCRE2.

**Performance status.** With packed-half global attention and the opt-in FP32 expert changes, DASLab IQ3_S reached all 65,536 positions and averaged 367.32 prompt tokens/s. The run started from empty context and used 65,408 prompt tokens, batch 1,984, 128 forced decode steps, global Q8_0 and sliding FP32 KV. Its slowest prefill window was 289.29 tokens/s against a 500 tokens/s target. Forced decode averaged 25.31 tokens/s with a 25.22 tokens/s minimum window. A separate rocBLAS configuration measured 26.26 tokens/s in its slowest greedy decode window. [Latest benchmark and command](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups) · [Greedy decode run](docs/benchmarks.md#decode-split-size) · [Session handoff](HANDOFF.md)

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

Place `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` in `~/.models`; `run.sh` selects it by default when present. Use `--model PATH` or set `INK_MODEL` to select another file, including the Unsloth regression model. If the DASLab file is absent, the CLI searches `~/.models`, preferring `Inkling-2-Mini-UD-Q2_K_XL.gguf`, then a single matching Inkling 2 Mini Q2_K_XL filename, then the sole GGUF in the directory. Direct invocation of the binary uses that discovery order as well. Run `./run.sh --help` for the full CLI. Run `./run.sh` for an interactive prompt, use `--file -` to read from stdin, or add `--raw` for base completion. Use `--temperature 0` for greedy generation.

The context size counts both prompt and generated tokens. Generation stops at the context limit. By default, the weights stay on the GPU and excess FP32 full-attention cache rows are mapped from RAM. Use `--adaptive-kv` to move the full KV cache to VRAM before a generation that would use mapped cache rows. `--gpu-kv` places the entire cache in VRAM from startup. Placement changes retain the original packed weights and the selected KV precision.

## Q8_0 global KV

Pass `--q8-kv` to store global attention keys and values in 32-element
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
./run.sh 64k-fast --file large-prompt.txt -n 128
```

This uses FP32 BLAS for large dense and expert projections and qualifying full and sliding-window attention slices. The custom kernels handle smaller workloads and generation.

For rocBLAS expert prefill, set `INK_EXPERT_TRANSPOSE=1` to unpack weights directly into the layout used by GEMM and `INK_EXPERT_COMPACT=1` to reduce padding by grouping experts with similar routed token counts. Both options apply to eligible batches of at least 512 tokens and use FP32. Set `INK_PROFILE_EXPERTS=1` in a separate profiling run to measure unpack, gather, GEMM and scatter time. [Expert tuning and verification](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups)

## Verify and benchmark

```sh
./tests/verify-inference.sh
./tests/verify-quant.sh
INK_MODEL="$HOME/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf" ./tests/verify-quant.sh
./run.sh bench --prompt-tokens 2048 --batch 1024 -n 128
./run.sh bench --file /usr/share/common-licenses/GPL-3 \
  --prompt-tokens 65408 --batch 1024 -n 128 --report-every 1024 --decode-report-every 32
```

The inference check defaults to the Unsloth UD-Q2_K_XL regression model. The quantization check defaults to DASLab and uses the original InkDNA checkout as a test oracle. Set `INK_REF` to its built engine directory and `INK_MODEL` to test another quant. The runtime has no dependency on that checkout.

For fixed token workloads, pass `--prompt-ids PATH` and `--decode-ids PATH`
to `bench`. Both accept comma-separated or whitespace-separated token IDs.
See the [RedStrata replay recipe](docs/redstrata-attention.md#replay-the-published-token-ids)
for published workload hashes and commands.

See [engine internals](docs/architecture.md) for model execution, memory placement, and source attribution.

## License

InkDNA2 is licensed under [GNU GPL version 3 only](LICENSE). The ggml codebook constants retain their [MIT notice](LICENSE.ggml).
