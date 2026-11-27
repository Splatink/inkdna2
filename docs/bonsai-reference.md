# Bonsai 2.5 reference smoke tests

The external [PrismML llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp)
at build 12220, commit `41c86f7d6`, loaded the installed PTQ1_0 MTP GGUF
and Q8_0 projector. These runs used eight CPU threads and FP16 K and V.
The execution sandbox lacked ROCm device nodes.

## Plain text

The raw prompt `The capital of France is` tokenized to
`760 6511 314 9338 369` with no BOS. The greedy continuation was
` Paris.` followed by an end token. The plain completion run ignored the
embedded MTP tensors.

```bash
ref=${PRISM_LLAMA_BIN:-"$HOME/Documents/llama-prism"}
model="$HOME/.models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"
projector="$HOME/.models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"
out=$(mktemp -d)
args=(-m "$model" -ngl 0 -t 8 -ctk f16 -ctv f16)
text_args=(-c 512 -b 32 -ub 32 -p 'The capital of France is')
"$ref/llama-completion" "${args[@]}" "${text_args[@]}" \
    -no-cnv --temp 0 --seed 42 --verbose-prompt -n 8
"$ref/llama-debug" "${args[@]}" "${text_args[@]}" \
    --tensor-filter '^result_output$' --save-logits --logits-output-dir "$out" -n 1
```

The debug dump contained 248,320 FP32 logits. The highest five scores
were 16.188133 (token 11751), 12.817332 (524), 12.235723 (303),
11.814518 (1076), and 11.292599 (30).

The completion run averaged 4.94 prompt tokens/s for five tokens from
empty context and 3.77 tokens/s over two reference decode evaluations.
Batch and microbatch limits were both 32. The generation cap was eight,
and the run stopped at the first end token. These are short CPU smoke
measurements.

## Vision

```bash
python3 - "$out/red.png" <<'PY'
import struct
import sys
import zlib
from pathlib import Path

def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

header = struct.pack('>IIBBBBB', 224, 224, 8, 2, 0, 0, 0)
pixels = (b'\x00' + b'\xff\x00\x00' * 224) * 224
Path(sys.argv[1]).write_bytes(
    b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) +
    chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
)
PY
"$ref/llama-mtmd-cli" "${args[@]}" --mmproj "$projector" --no-mmproj-offload \
    -c 1024 -b 128 -ub 128 --temp 0 --image "$out/red.png" \
    -p 'What color is the image? Answer with just the color.' -n 8
```

The reference encoded 49 image tokens and answered `Red` after an empty
thinking block. It logged warnings about non-consecutive positions at the
image and following text boundaries. Projector outputs and visual
positions still need exact comparisons. The CPU server check below
verifies the external runtime’s embedded MTP path.

## Packed weight decoding on RDNA 2

The wave32 HIP probe compared scalar and eight-value decoding against
PrismML build 12220 using the installed GGUFs. It sampled up to 128
evenly spaced rows of the first eligible tensor of each type.

| File | Format | Values | Maximum absolute error |
| --- | --- | ---: | ---: |
| Text | PTQ1_0 | 655,360 | 0 |
| Text | Q4_0 | 655,360 | 0 |
| Text | FP32 | 245,760 | 0 |
| Projector | Q8_0 | 147,456 | 0 |
| Projector | FP16 | 550,912 | 0 |
| Projector | FP32 | 2,048 | 0 |

The original Inkling probe also passed for all 15 sampled formats.
Use a Prism checkout for its GGML headers and the built Prism library
for the reference implementation.

```bash
export INK_REF=/path/to/prism-llama.cpp
export INK_REF_LIB="$ref"
INK_MODEL="$model" ./tests/verify-quant.sh
INK_MODEL="$projector" ./tests/verify-quant.sh
```

This check compares stored weights in their packed basis. Inference
also needs the matching activation transforms and model graph.

## Signed activation rotation on RDNA 2

The installed checkpoint specifies 1,024-feature normalized Sylvester
Hadamard blocks with explicit sign vectors for widths 5,120, 6,144, and
17,408. Forward projection inputs are signed before rotation. The
embedding lookup applies signs after rotation. For the Gated DeltaNet
output projection, the 48 value heads are first regrouped from three
repeats of 16 key groups to 16 groups of three value heads.
[PrismML graph reference](https://github.com/PrismML-Eng/llama.cpp/blob/43f31f400c66dd44ce52a044119db77c271fed06/src/llama-graph.cpp)

```bash
./build.sh
./tests/verify-bonsai-rotation.sh
```

The probe uses checkpoint signs and compares two activation rows per
case to direct double-precision Hadamard matrix multiplication. The
largest absolute error was 1.37e-6 across the three forward widths,
the inverse embedding transform, and the grouped DeltaNet input.

## Tokenizer parity

The InkDNA2 tokenizer supports the installed checkpoint's `qwen35`
pre-tokenizer and single-turn text chat template. Bonsai uses
`--effort none` to request the template's closed thinking block.
The default and other effort levels use its open thinking block.

```bash
./build.sh
./tests/verify-bonsai-tokenizer.sh
```

The check compares token IDs with PrismML for plain and multilingual
raw text, as well as both single-turn template variants. The
multilingual case includes combining marks, digits, punctuation, and
mixed whitespace.

## Packed projection and embedding kernels

```bash
./build.sh
INK_MODEL="$model" ./tests/verify-quant.sh build/kernels.co
```

With the Prism reference environment from the packed weight check,
this also tests the engine's wave32 matrix-vector and tiled matrix
kernels against double-precision dot products of reference-decoded
weights. Each test uses three activation rows and 128 sampled matrix
rows. The maximum absolute error across the PTQ1_0 and Q4_0 projection
cases was 4.29e-6. The GPU embedding gather matched all 15,360 sampled
values bit for bit before the inverse rotation.

## Packed text weight placement

The C23 Bonsai loader validates the supplied checkpoint's text tensor
shapes and types, rotation membership, and explicit sign vectors. The
64-layer trunk, embedding, output projection, and signs occupy one
5,982,834,688-byte device allocation. The MTP tensors and vision
projector are outside this allocation.

```bash
out=$(mktemp -d)
cc -std=c23 -O2 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_weights.c src/bonsai.c src/gguf.c src/common.c \
    -lamdhip64 -o "$out/verify-bonsai-weights"
"$out/verify-bonsai-weights" "$model"
```

The RX 6750 XT probe confirmed device pointer attributes, byte-exact
readback for selected rows across the trunk and both vocabulary
matrices, and exact readback of all signs. Available VRAM dropped by
6.14–6.15 GB across two probe runs. This measurement covers weight
loading. KV, recurrent state, and inference scratch are still pending.

## End-to-end text baseline

```bash
./build.sh
./run.sh bonsai --batch 1 --context 512 --raw -p 'The capital of France is' \
    --temperature 0 -n 8 --dump-logits "$out/inkdna2.bin"
"$ref/llama-debug" -m "$model" -ngl 99 -t 8 -ctk f16 -ctv f16 \
    "${text_args[@]}" --tensor-filter '^result_output$' --save-logits \
    --logits-output-dir "$out" -n 1
```

The 64-layer GPU path produced ` Paris.` and stopped at the end token.
All five highest-scoring next-token IDs matched both Prism builds.
Across all 248,320 logits, the maximum and RMS absolute differences
were 0.05945 and 0.01133 against the ROCm reference, and 0.06770 and
0.01318 against the CPU reference. This comparison covers one prompt.

At batch 1 with FP16 K and V, five prompt tokens from empty context
averaged 16.21 tokens/s. Two decode evaluations starting after position
5 averaged 15.54 tokens/s. The generation cap was eight. No late-context
windows were measured.

Repeating the InkDNA2 command with `--context 65536` allocated 4,096
MiB of FP16 KV on the GPU and produced a byte-identical logit dump for
the same five-token prompt. This verifies allocation capacity and
short-prompt behavior at that setting. A filled-context run is pending.

## Q4_0 KV and tiled attention

```bash
python3 -c 'print("A square has four sides. " * 13 + "The capital of France is", end="")' > "$out/kv-prompt"
./run.sh bonsai --batch 1 --context 512 --raw --file "$out/kv-prompt" --temperature 0 -n 8 --dump-logits "$out/f16.bin"
./run.sh bonsai --batch 1 --context 512 --q4-kv --raw --file "$out/kv-prompt" --temperature 0 -n 8 --dump-logits "$out/q4.bin"
for format in f16 q4_0; do
    mkdir -p "$out/prism-$format"
    "$ref/llama-debug" -m "$model" -ngl 99 -t 8 -c 512 -b 128 -ub 128 \
        -fa on -ctk "$format" -ctv "$format" -p "$(cat "$out/kv-prompt")" \
        --tensor-filter '^result_output$' --save-logits --logits-output-dir "$out/prism-$format" -n 1
    "$ref/llama-completion" -m "$model" -ngl 99 -t 8 -c 512 -b 128 -ub 128 \
        -fa on -ctk "$format" -ctv "$format" -no-cnv --temp 0 -p "$(cat "$out/kv-prompt")" -n 8
done
```

Each run used 83 prompt tokens from empty context, then eight greedy
tokens for the completion comparison. Decode rates exclude the first
sample from the prefill logits and cover seven evaluations starting after
the 83-token prompt. These are whole-phase means.

| Runtime | KV | Prefill batch limit | Prompt t/s | Decode t/s |
| --- | --- | ---: | ---: | ---: |
| InkDNA2 | FP16 | 1 | 16.13 | 15.34 |
| InkDNA2 | Q4_0 | 1 | 16.11 | 15.34 |
| PrismML ROCm | FP16 | 128 | 61.70 | 33.98 |
| PrismML ROCm | Q4_0 | 128 | 61.92 | 33.00 |

All four runs selected the same first token and produced the same
continuation. The RMS logit difference from switching FP16 to Q4_0 was
0.08271 in InkDNA2 and 0.07390 in PrismML. At matching cache precision,
InkDNA2 differed from PrismML by RMS 0.03028 for FP16 and 0.10442 for
Q4_0. This comparison covers one short prompt.

```bash
./run.sh bonsai --batch 1 --context 262144 --q4-kv --raw -p 'The capital of France is' \
    -n 0 --dump-logits "$out/max-allocated.bin"
```

The RX 6750 XT allocated all 262,144 checkpoint positions using 4,608 MiB
of Q4_0 KV and 97 MiB of attention workspace. The five-token logits were
byte-identical to the 512-position Q4_0 allocation. This verifies
allocation at the model limit, which is 196,608 positions beyond 64K.
The maximum *filled* context and sustained throughput remain unmeasured.

## Batched prefill

The prompt path batches packed projections across tokens. Convolution
and DeltaNet advance in sequence order within each layer. Full attention
writes and reads KV in position order. Decode uses the single-token
projection path.

Repeat the 83-token runs above with `--batch 32` and `--batch 83`, keeping
the other options fixed. Both batches produced the same eight greedy
tokens as batch 1 for both cache formats. Against batch 1, the two
batched runs each differed by RMS 0.0000663 with FP16 KV and 0.02761
with Q4_0 KV. The larger divergence with Q4_0 needs broader evaluation.

| KV | Prompt batch limit | Mean prompt t/s | Mean decode t/s |
| --- | ---: | ---: | ---: |
| FP16 | 1 | 16.09 | 15.32 |
| FP16 | 32 | 25.68 | 15.39 |
| FP16 | 83 | 33.89 | 15.35 |
| Q4_0 | 1 | 16.08 | 15.30 |
| Q4_0 | 32 | 25.55 | 15.41 |
| Q4_0 | 83 | 33.98 | 15.35 |

The table covers 83 prompt tokens from empty context and seven decode
evaluations after the prompt, with eight generated tokens.

```bash
./run.sh bench --model "$model" --q4-kv --context 512 --prompt-tokens 256 \
    --batch 64 --report-every 64 -n 8 --decode-report-every 4
```

This separate run averaged 31.22 prompt tokens/s from empty context.
Its four prefill windows, starting at positions 0, 64, 128, and 192,
measured 31.41, 31.17, 31.18, and 31.11 tokens/s. The eight timed decode
evaluations after position 256 averaged 15.34 tokens/s, with successive
four-token windows at 15.39 and 15.29 tokens/s.

## PTQ1_0 tiled unpacking

The tiled matrix kernel now loads the half-precision PTQ1_0 scale once
per eight weights. The 256-token Q4_0 benchmark above, at batch 64,
improved from 31.22 to 32.45 prompt tokens/s from empty context.
The four successive 64-token windows measured 32.65, 32.40, 32.42, and
32.34 tokens/s. Eight decode evaluations after position 256 averaged
15.35 tokens/s, with four-token windows of 15.40 and 15.29 tokens/s.

The projection probe matched the earlier numerical errors against
PrismML-decoded weights. The 83-token Q4_0 run at batch 83 retained
byte-identical final logits and greedy output.

Two decode experiments were discarded after running the same workload.
Assigning a whole wave to each PTQ1_0 output row and expanding each
packed byte across trit planes gave 7.93 decode tokens/s. Applying the
eight-weight unpacking change to the existing decode kernel gave
9.82 decode tokens/s. Both used eight decode evaluations after the
256-token prompt.

## GPU timeline profile

Prefix the 256-token benchmark above with `INK_PROFILE=1` to record
GPU event durations for each submission. These durations can include
launch gaps. Use the unprofiled run for throughput comparisons.

| Submission | Embedding ms | Attention projections ms | Conv and DeltaNet ms | KV and attention ms | FFN ms | Logits ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prompt [0,64) | 0.034 | 698.883 | 24.795 | 21.454 | 1214.518 | 0 |
| Prompt [192,256) | 0.026 | 699.524 | 24.806 | 37.871 | 1214.901 | 2.400 |
| Decode [256,264), per-token mean | 0.017 | 22.886 | 1.614 | 0.812 | 38.385 | 2.446 |

The run used Q4_0 K and V, prompt batch 64, and decode batch 1.
The FFN and attention projection intervals account for about 97% of
the final prompt submission. The profile leaves the 83-token Q4_0 run's
logits and greedy output byte-identical.

Keeping each DeltaNet state column in registers across the batch reduced
throughput in an unprofiled trial. On the 256-token workload, the new
kernel averaged 31.51 prompt tokens/s and 15.05 decode tokens/s over
eight evaluations, versus 32.45 and 15.35 for the existing kernel.
The register variant was discarded. These measurements describe short
context. KV attention grows as more positions are filled.

## Mixed-precision rocBLAS prefill

```bash
INK_ROCBLAS=1 ./build.sh
./run.sh bench --model "$model" --blas-prefill --q4-kv --context 512 \
    --prompt-tokens 256 --batch 64 --report-every 64 -n 8 --decode-report-every 4
./run.sh bench --model "$model" --blas-prefill --q4-kv --context 512 \
    --prompt-tokens 256 --batch 256 --report-every 256 -n 8 --decode-report-every 4
```

This optional path expands one PTQ1_0 matrix at a time into FP16 GPU
scratch, rounds the projection input to FP16, and accumulates into
FP32. It is used for PTQ1_0 projections with at least 32 prompt rows.
Decode uses the existing single-token path.

For 256 prompt tokens from empty context and eight decode evaluations
starting at position 256, all with Q4_0 KV, the batch-64 prefill mean was
44.03 tokens/s. Its 64-token windows measured 41.81, 44.83, 44.88,
and 44.77 tokens/s. A single batch of 256 averaged 72.75 tokens/s.
Both decode means were 15.30 tokens/s. Explicit scratch allocations
were 223 MiB at batch 83 and 333 MiB at batch 256.

Repeating the 83-token, batch-83 comparison with `--blas-prefill`
preserved the eight greedy tokens for both KV formats. Against the
native projection path at the same batch, the final-logit RMS
difference was 0.000974 for FP16 KV and 0.03554 for Q4_0 KV. Against the
matching PrismML ROCm runs, it was 0.03024 and 0.10643, respectively.
These are short-context measurements on one comparison prompt.

## Batched causal attention launches

```bash
INK_ROCBLAS=1 ./build.sh
./run.sh bench --model "$model" --blas-prefill --q4-kv --context 2048 \
    --prompt-tokens 1024 --batch 256 --report-every 256 -n 8 --decode-report-every 4
```

The new path writes the batch's keys and values with one launch per
full-attention layer. Attention and tile reduction process up to four
query rows per launch. A per-row position limit masks future tokens
and skips whole tiles outside that row's causal prefix.

On the RX 6750 XT with Q4_0 KV and eight timed decode evaluations
starting at position 1,024, the prompt mean rose from 72.91 to 74.64
tokens/s. The four 256-token windows from empty context measured
74.42, 75.83, 74.74, and 73.62 tokens/s. The decode mean was 15.06
tokens/s, versus 15.08 before. Explicit scratch increased from 333
to 335 MiB at a capacity of 2,048.

The 83-token, batch-83 rocBLAS comparisons retained byte-identical
logits and the same eight greedy tokens for FP16 and Q4_0 KV. The
batch-63 Q4_0 comparison starts its second submission at position 63,
so a four-row launch spans both sides of an attention tile boundary.
It also retained byte-identical logits and greedy text. At the full
262,144-position allocation, the batch-83 Q4_0 rocBLAS run used 610 MiB
of explicit scratch and reproduced its 512-position logit dump.

## Filled 64K acceptance run

```bash
INK_ROCBLAS=1 ./build.sh
./run.sh bench --model "$model" --blas-prefill --q4-kv --context 65536 \
    --file LICENSE --prompt-tokens 65408 --batch 512 --report-every 4096 \
    -n 128 --decode-report-every 32 > "$out/bonsai-64k.log" 2>&1
./tests/check-bench.py "$out/bonsai-64k.log"
```

The run starts from empty context, uses 65,408 input tokens and performs
128 greedy single-token decode evaluations to reach position 65,536.
The checker reports the whole-phase average and checks every prefill
and decode window against the respective throughput target.

## Embedded MTP reference

```bash
./tests/verify-prism-mtp.py "$out/prism-mtp"
```

This runs the PrismML server on loopback once with plain decoding and
once with embedded MTP. It saves each response and server log. Both
runs used the installed model, CPU inference with four threads, a
15-token raw prompt from empty context, batch limit 32, FP16 K and V,
and 16 emitted greedy tokens. The MTP run drafted up to three tokens
per step. It accepted 11 of 12 drafts and emitted exactly the same
16 token IDs as plain decoding. This is an external reference for
future InkDNA2 MTP verification.

## Vision input preprocessing

```bash
./tests/verify-bonsai-image.sh
```

The C23 input path takes interleaved RGB8 pixels, aligns image dimensions
to the projector's 32-pixel merge stride, and resizes with antialiased
bicubic interpolation. It reads the RGB normalization constants from
the projector GGUF. The test uses Pillow as a resize reference and
checks four cases, including upsampling to the minimum pixel budget
and downsampling to the maximum pixel budget. Maximum normalized pixel
error was 5.94e-8.

The visual position helper follows PrismML's row-major M-RoPE layout.
For example, a 224 × 224 image supplies 49 visual rows on a 7 × 7 grid
and advances the next text position by seven. The position test checks
every row of square and rectangular inputs. End-to-end projector
embeddings and decoder integration remain pending.
[PrismML position reference](https://github.com/PrismML-Eng/llama.cpp/blob/43f31f400c66dd44ce52a044119db77c271fed06/tools/mtmd/mtmd.cpp#L2788)

## Vision patch projection and reference fixture

```bash
./build.sh
cc -O2 -std=c23 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_patch.c src/bonsai_image.c src/gguf.c src/common.c \
    -lamdhip64 -lm -o "$out/verify-bonsai-patch"
"$out/verify-bonsai-patch" "$projector" build/kernels.co
```

The HIP patch kernel sums the two temporal projections for a still
image and adds the learned bias and interpolated absolute positions.
It emits patch rows in 2 × 2 merge order. The GPU probe compared all
96 patch rows of a 192 × 128 RGB fixture with direct FP64 accumulation
using the supplied projector weights. The maximum absolute difference
was 2.89e-6. The probe ran once during the 64K text benchmark, after
its position-16,384 report, and took less than 0.1 s wall time.

The same fixture can be used for a full-projector CPU reference dump
with PrismML build 12220.

```bash
python3 - "$out/fixture.png" <<'PY'
from PIL import Image
from sys import argv

w, h = 192, 128
rgb = bytes(channel for y in range(h) for x in range(w)
            for channel in ((x*3+y) % 256, (x+y*5) % 256, x^y))
Image.frombytes("RGB", (w, h), rgb).save(argv[1])
PY
MTMD_DEBUG_EMBEDDINGS="$out/embeddings.bin" "$ref/llama-mtmd-cli" \
    -m "$model" --mmproj "$projector" -ngl 0 --no-mmproj-offload -t 4 \
    -c 512 -b 128 -ub 128 --temp 0 --image "$out/fixture.png" \
    -p 'Describe the colors in one sentence.' -n 1
```

The reference dump has a two-int32 header holding 24 rows and 5,120
features. Its FP32 payload contains 122,880 finite values with an RMS
of 0.937251. InkDNA2's vision transformer and merger still need to
produce the matching embedding rows.

## Vision transformer and merger

The HIP vision path runs all 27 encoder blocks, including spatial
rotary positions, bidirectional attention, and the 2 × 2 patch merger.
It returns decoder-width embeddings in GPU memory.

```bash
./build.sh
cc -O2 -std=c23 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_vision.c src/bonsai_vision.c src/bonsai_image.c \
    src/gguf.c src/common.c -lamdhip64 -lm -o "$out/verify-bonsai-vision"
"$out/verify-bonsai-vision" "$projector" build/kernels.co > "$out/native.bin"
```

On the 192 × 128 fixture above, the GPU path and PrismML CPU output
both had 24 rows of 5,120 finite values. The cosine similarity was
0.998457, RMS difference 0.05205, and maximum absolute difference
12.0026. The largest error was at row 2, feature 3994, where the
reference value was −49.5136. Decoder integration and a matched GPU
reference comparison are pending. The standalone GPU probe overlapped
the benchmark window after position 20,480 for about 0.33 s of wall time.

## Decoder image admission and M-RoPE

The CLI inserts the image rows between the vision start and end
markers. Visual embeddings enter the decoder through device-to-device
copies. The decoder retains a separate cache-slot counter for causal
attention and a rotary cursor for the interleaved temporal, height, and
width coordinates. The cursor advances by the larger merged-grid
dimension after the image.

```bash
./build.sh
cc -O2 -std=c23 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_image_rope.c src/bonsai_image.c src/gguf.c \
    src/common.c -lamdhip64 -lm -o "$out/verify-bonsai-image-rope"
"$out/verify-bonsai-image-rope" build/kernels.co
```

The HIP rotary probe crossed a visual grid row boundary and matched
the FP64 calculation within 2.53e-7. Text tokenizer parity also passed.
The first full image CLI run failed to allocate the text model while
the 64K benchmark held its own copy in VRAM. End-to-end image response
verification awaits an independent GPU run.

## Sharing KV across four query rows

Four-row attention tiles now reuse each decoded key and value across
the four causal queries for a head. Smaller groups and single-token
decode use the existing kernel. Softmax still uses each row's own
last visible position.

```bash
./build.sh
cc -O2 -std=c23 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_attention.c src/common.c -lamdhip64 -lm -o "$out/verify-bonsai-attention"
"$out/verify-bonsai-attention" build/kernels.co --timing
```

The synthetic probe compared four query rows against the earlier
one-row-per-workgroup kernel with shared test inputs and tile reduction.
FP16 and Q4_0 outputs were byte-identical at starting KV positions 62,
511, and 8,188, including groups that straddled a tile boundary.
At 8,188 prior positions, a ten-launch GPU event sample dropped from
4.59 to 1.62 ms per FP16 launch and from 4.14 to 1.47 ms per Q4_0 launch.
These are kernel-only measurements taken while the earlier 64K
benchmark was running. The probe overlapped the benchmark after its
28,672-position report. End-to-end throughput for this kernel is
pending an independent run.

## Sharing KV across decode heads

For a single query row with at least eight tiles, the attention
kernel processes three query heads of the same KV group together.
This shares each decoded key and value within the workgroup.
The same probe above now checks the decode kernel as well. All 24
heads were byte-identical to individual-head attention at cache
positions 62, 511, and 8,188 in both FP16 and Q4_0.

At position 8,188, the ten-launch decode probe measured 1.12 ms per
FP16 launch before and 0.46 ms with grouped heads. Q4_0 measured
1.05 ms before and 0.44 ms with grouped heads. These are kernel-only
measurements while the original 64K benchmark was live. Whole-model
decode throughput remains to be measured independently.

## Embedded MTP weight placement

The draft block uses Q4_0 projections in the ordinary basis, including
the projection that combines the next token embedding with the trunk
hidden state. Its normalization tensors are FP32. The independent
loader validates the draft geometry and verifies that these tensors
are absent from the checkpoint's Hadamard transform lists. It uploads
the draft weights in one 238,983,168-byte allocation.

Use the packed weight probe above with the additional argument
`--mtp`. It confirmed HIP device residency and byte-exact readback of
one row from each of the 15 draft tensors. The probe took 0.14 s wall
time while the original 64K benchmark was running. Draft execution
and acceptance in InkDNA2 remain pending.

## Embedded MTP draft block

The standalone draft executor takes a GPU token embedding and hidden
row, applies their separate RMS norms, and combines them with the
checkpoint's Q4_0 projection. It runs the draft attention and SwiGLU
block and returns the shared-head-normalized row on the GPU. Its KV
cursor can rewind over rejected draft positions. The main decoder
still needs to supply draft inputs, project draft logits, and verify
and accept tokens.

```bash
./build.sh
cc -std=c23 -O2 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_mtp.c src/bonsai.c src/gguf.c src/common.c \
    -lamdhip64 -lm -o "$out/verify-bonsai-mtp"
"$out/verify-bonsai-mtp" "$model" build/kernels.co
```

Using the installed draft weights and deterministic input rows, this
probe confirmed that FP16 and Q4_0 draft cache modes reproduce all
5,120 normalized features byte for byte after overwriting a rejected
suffix. The probe ran alongside the original 64K benchmark and took
under 0.2 s. Reference logit parity remains pending.

## Trunk verification checkpoints for MTP

A candidate submission can now compute one vocabulary logit row per
candidate token and expose the corresponding GPU hidden rows. The
caller specifies the prefix to retain if it rejects the suffix.
Convolution and DeltaNet capture their state at that prefix while
processing the batch. Rejecting restores the state and both decoder
cursors. Subsequent writes replace stale attention KV rows.

```bash
./build.sh
cc -std=c23 -O2 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Isrc \
    tests/verify_bonsai_checkpoint.c src/common.c -lamdhip64 -lm \
    -o "$out/verify-bonsai-checkpoint"
"$out/verify-bonsai-checkpoint" build/kernels.co
```

For a two-token synthetic batch, the saved one-token prefix matched
the single-token kernel path byte for byte across 30,720 convolution
history values and 786,432 DeltaNet state values. The GPU probe ran
alongside the original 64K benchmark. The checkpoint covers the
recurrent kernels. End-to-end candidate acceptance and the numerical
effects of batching trunk projections still need verification.

## Greedy MTP CLI integration

```bash
./run.sh bonsai --mtp --temperature 0 --raw --context 512 --batch 32 \
    -p 'The first ten positive integers are 1, 2, 3,' -n 16
```

The draft cache follows the prompt using the previous normalized trunk
row and the current token embedding. During generation, the main
model verifies the known token and one proposed continuation as a
two-row batch. Rejection restores the recurrent prefix and keeps the
verifier's next-token logits. Output is greedy text only.

The standalone MTP probe confirms that the draft cache-only prompt
path produces byte-identical subsequent features to a full draft
step, with FP16 and Q4_0 KV. The trunk checkpoint probe still passes.
The full model must be run after the original 64K benchmark releases
VRAM to measure acceptance, check against plain generation and PrismML,
and measure throughput.
