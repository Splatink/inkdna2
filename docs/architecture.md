# Engine architecture

The C23 host maps the GGUF, validates the target architecture and tensor shapes, uploads the packed weights, and sends a fixed layer schedule to HIP. The standalone code object contains wave32 GPU kernels targeting `gfx1030`. Wave reductions use row shifts for the stages within each 16-lane row. See AMD's [RDNA performance guide](https://gpuopen.com/learn/rdna-performance-guide/) and LLVM's [AMDGPU DPP operation](https://mlir.llvm.org/docs/Dialects/AMDGPU/).

Inkling 2 Mini runs six prelude layers, three passes of a twelve-layer core, and six postlude layers. All 48 visits have independent histories and attention caches. The middle pass inputs include messages formed from the preceding pass. The engine runs all eight experts selected per token by the model router, applies their stored scales and probabilities, and evaluates the original SiTU activation. Two causal convolution histories store keys and values before normalization, with two more for attention and FFN outputs.

One of every six physical layers uses full attention. The other layers use a 1,024-token sliding window. Attention uses each query's learned relative projection, distance bias, sink, and position scale. The FP32 cache stores both K and V for every applicable position. Sliding rings include room for one attention query slice. The engine writes each slice immediately before it is consumed, so the ring retains the history needed by its earliest query.

Batched matrix projections share decoded weight octets and activations through LDS. Routed projections build expert-local input lists from the selected experts. The gate and up projections apply SiTU while writing the hidden vector. A tiled prefill attention kernel shares K and V across eight query positions and the three query heads associated with one KV head. Cache positions are contiguous within each KV head. Long attention is split over key ranges and merged by a numerically stable softmax reduction. The scheduler chunks attention queries independently of model microbatch size, so split-attention scratch does not scale with the configured prompt batch. During autoregressive generation, it replays HIP graphs while the relevant key-split count stays constant.

The optional rocBLAS build uses FP32 GEMMs for large dense projections, grouped experts in large prefill batches, and qualifying slices of full and sliding-window attention. In the expert path, the model router supplies each actual expert and token pair. The engine unpacks the existing quantized weights for an expert group, gathers its activation rows, and scatters the results back to the selected slots. The path uses the same router weights, SiTU, and reductions across experts.

## API serving

The HTTP event loop advances inference by one prefill microbatch or one
decode token at a time. One request owns the engine at a time. For a new
sequence the engine resets its position and zeros all convolution histories.
Attention overwrites cache rows as it goes and uses only positions in the
current sequence. If adaptive KV migration has reduced the workspace to
decode size, the server reloads the prefill layout before the next request.
Server-sent events use bounded chunks and wait for each write before
advancing inference.

The API encodes conversation history using the model's GGUF chat template
format, including native tool declarations, calls and results. It decodes
the model's text, thinking and tool blocks before serializing protocol
responses. [Inkling 2 Mini tool-use format](https://huggingface.co/blog/inkling2mini)

## VRAM

A 65,536-token FP32 full-attention cache needs 4 GiB across eight visits. The 40 sliding caches use about 320 MiB for decode, about 330 MiB for native 32-query prefill slices, and about 360 MiB for 128-query rocBLAS slices. The packed weights occupy roughly 8.3 GiB of VRAM after retaining only selected embedding rows on the GPU. Scratch storage, the display driver, and other GPU clients use additional memory.

With weight-first placement, the engine allocates a contiguous VRAM prefix of each full-attention cache and maps the remaining rows from pinned RAM. During prefill it can transfer the current layer's mapped cache to a shared VRAM buffer for reuse across queries. With `--gpu-kv`, it allocates all K and V in VRAM and stages cold expert weights from pinned RAM. All placements preserve the model's expert selection.

`--adaptive-kv` starts with all weights on the GPU. If the requested generation would read mapped cache rows, the engine keeps the convolution history, moves the full-attention cache into VRAM, then reloads the same weights with a subset of experts in pinned host memory. The observed prefill routing counts inform which experts stay in VRAM. `--expert-profile PATH` overrides those counts with a file of `layer expert count` rows. `--record-experts PATH` writes counts from the current run in that format. Before migration, the engine releases the prefill-only matrix scratch and reduces the activation and attention scratch to single-token size. The CLI reports migration time separately from throughput.

## Numerical behavior

The engine reads each original GGUF weight format and uses FP32 activations, KV cache, and accumulation. Fused operations and reordered reductions can introduce floating-point rounding differences. The test scripts check packed weight decoding against the reference and compare outputs across batching and graph paths. Cross-engine logit comparisons are recorded in [benchmarks](benchmarks.md).

The independent scheduler and GPU kernels were written for this project. The GGUF codebook constants in [codebooks.inc](../src/codebooks.inc) are from `ggml/src/ggml-common.h` via the local InkDNA reference at commit `9bd161a2a0dc7318613f258b376cd02adced8359`. The corresponding MIT license is in [LICENSE.ggml](../LICENSE.ggml). The reference implementation also informed interpretation of the GGUF layouts, Inkling loop, router, and attention.
