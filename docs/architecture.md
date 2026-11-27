# Engine architecture

The C23 host maps the GGUF, validates the target architecture and tensor shapes, uploads the packed weights, and sends a fixed layer schedule to HIP. The standalone code object contains wave32 GPU kernels targeting `gfx1030`. Wave reductions use row shifts for the stages within each 16-lane row. See AMD's [RDNA performance guide](https://gpuopen.com/learn/rdna-performance-guide/) and LLVM's [AMDGPU DPP operation](https://mlir.llvm.org/docs/Dialects/AMDGPU/).

Inkling 2 Mini runs six prelude layers, three passes of a twelve-layer core, and six postlude layers. All 48 visits have independent histories and attention caches. The middle pass inputs include messages formed from the preceding pass. The engine runs all eight experts selected per token by the model router, applies their stored scales and probabilities, and evaluates the original SiTU activation. Two causal convolution histories store keys and values before normalization, with two more for attention and FFN outputs.

One of every six physical layers uses full attention. The other layers use a 1,024-token sliding window. Attention uses each query's learned relative projection, distance bias, sink, and position scale. The FP32 cache stores both K and V for every applicable position. Sliding rings include space for the current microbatch so writing new entries preserves the keys needed by earlier queries in that batch.

Batched matrix projections share decoded weight octets and activations through LDS. Routed projections build expert-local input lists from the selected experts. The gate and up projections apply SiTU while writing the hidden vector. A tiled prefill attention kernel shares K and V across eight query positions and the three query heads associated with one KV head. Cache positions are contiguous within each KV head. Long attention is split over key ranges and merged by a numerically stable softmax reduction. The scheduler chunks attention queries independently of model microbatch size, so split-attention scratch does not scale with the configured prompt batch. During autoregressive generation, it replays HIP graphs while the relevant key-split count stays constant.

## VRAM

A 65,536-token FP32 full-attention cache needs 4 GiB across eight visits. The 40 sliding caches use about 320 MiB at a microbatch of one and about 640 MiB at 1,024. The packed weights occupy roughly 8.3 GiB of VRAM after retaining only selected embedding rows on the GPU. Scratch storage, the display driver, and other GPU clients use additional memory.

With weight-first placement, the engine allocates a contiguous VRAM prefix of each full-attention cache and maps the remaining rows from pinned RAM. During prefill it can transfer the current layer's mapped cache to a shared VRAM buffer for reuse across queries. With `--gpu-kv`, it allocates all K and V in VRAM and stages cold expert weights from pinned RAM. All placements preserve the model's expert selection.

`--adaptive-kv` starts with all weights on the GPU. If the requested generation would read mapped cache rows, the engine keeps the convolution history, moves the full-attention cache into VRAM, then reloads the same weights with a subset of experts in pinned host memory. The observed prefill routing counts inform which experts stay in VRAM. `--expert-profile PATH` overrides those counts with a file of `layer expert count` rows. `--record-experts PATH` writes counts from the current run in that format. The CLI reports migration time separately from throughput.

## Numerical behavior

The engine reads each original GGUF weight format and uses FP32 activations, KV cache, and accumulation. Fused operations and reordered reductions can introduce floating-point rounding differences. The test scripts check packed weight decoding against the reference and compare outputs across batching and graph paths. Cross-engine logit comparisons are recorded in [benchmarks](benchmarks.md).

The independent scheduler and GPU kernels were written for this project. The GGUF codebook constants in [codebooks.inc](../src/codebooks.inc) are from `ggml/src/ggml-common.h` via the local InkDNA reference at commit `9bd161a2a0dc7318613f258b376cd02adced8359`. The corresponding MIT license is in [LICENSE.ggml](../LICENSE.ggml). The reference implementation also informed interpretation of the GGUF layouts, Inkling loop, router, and attention.
