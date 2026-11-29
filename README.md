# InkDNA2

An independent C23 inference engine for Inkling 2 Mini on the AMD Radeon RX 6750 XT. It uses its own GGUF reader, tokenizer, inference scheduler, and wave32 HIP kernels. [DASLab GSQ-RCO IQ3_S model](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)

**Performance status.** With packed-half global attention and the opt-in FP32 expert changes, DASLab IQ3_S reached all 65,536 positions and averaged 367.32 prompt tokens/s. The run started from empty context and used 65,408 prompt tokens, batch 1,984, 128 forced decode steps, global Q8_0 and sliding FP32 KV. Its slowest prefill window was 289.29 tokens/s against a 500 tokens/s target. Forced decode averaged 25.31 tokens/s with a 25.22 tokens/s minimum window. A separate rocBLAS configuration measured 26.26 tokens/s in its slowest greedy decode window. [Latest benchmark and command](docs/benchmarks.md#transposed-expert-weights-and-compact-gemm-groups) · [Greedy decode run](docs/benchmarks.md#decode-split-size) · [Session handoff](HANDOFF.md)

## Run

Install CMake 3.21 or newer, Ninja, a C23 compiler with `#embed` and the C23 standard headers, the HIP compiler and AMD runtime, and development headers for PCRE2, libcurl 7.85 or newer, OpenSSL, and wide-character ncurses. The tested host compiler is GCC 15.3. Build and start generation:

```sh
./build.sh
./build/inkdna serve
./build/inkdna 64k -p 'Write a minimal HTML page with the title Hello.'
./build/inkdna 64k-low-scratch --file prompt.txt -n 128
./build/inkdna 64k-long --file large-prompt.txt -n 128
```

`build.sh` configures and builds with CMake and Ninja. You can also invoke them directly:

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

Pass `-DINK_ROCBLAS=ON` to the CMake configure command to enable the optional rocBLAS build. CMake writes `inkdna` to the build directory with its HIP kernels embedded. `INK_KERNELS` can select a separate code object for experiments.

| Preset | Total context | Maximum prefill microbatch |
| --- | ---: | ---: |
| `64k` (default) | 65,536 | 1,024 |
| `64k-low-scratch` | 65,536 | 128 |
| `64k-long` | 65,536 | 1,024 (adaptive KV for decode) |
| `64k-fast` | 65,536 | 4,096 (adaptive KV and optional rocBLAS) |

InkDNA looks for `~/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` and downloads the 10.64 GiB DASLab model from Hugging Face if the file is missing. It reports progress, verifies the byte count and SHA-256, and installs the verified file atomically. An interrupted transfer starts over on the next attempt. Use `--model PATH` or `INK_MODEL` to select a local file directly. [Pinned DASLab model revision](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/tree/fd4373458329aca8f2e34bf05249c010fc5ccd19)

Run `inkdna` or `inkdna serve` in a terminal to open the TUI. It shows
model setup, prefill and generation status, separate prompt and
generation rates, and system CPU, RAM, GPU and VRAM readings. Press
Enter to submit, Page Up or Page Down to scroll through output, and
Ctrl+D at the prompt to quit. Ctrl+C cancels active work. Each prompt
starts with fresh model context.

Run `./build/inkdna --help` for the full CLI. Pass `--prompt` or
`--file` for plain output on stdout, or `--file -` to read from stdin.
Use `--raw` for base completion and `--temperature 0` for greedy generation.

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
./build/inkdna 64k-fast --file large-prompt.txt -n 128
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
