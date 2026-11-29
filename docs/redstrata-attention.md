# RedStrata attention reference

The Tideglass campaign pins the standalone Release executable by SHA-256
(`8da30e06ab0196d1ed5f952e69a90155afbe6efc4a93b85cea0f8405384f423e`)
and names `35c899cb` as the production build. This source trace uses
`35c899cb722093fd526797decd03956b8e11d6d9`. The benchmark executable has
not been reproduced byte for byte.
[Campaign inputs](https://github.com/0FL01/RedStrata/blob/80bac602b2fa0c8c9927dbce78d7f2ddf97631b5/bench/results/2026-11-27-tideglass-unbound-v3/inputs.json)
· [Campaign report](https://github.com/0FL01/RedStrata/blob/80bac602b2fa0c8c9927dbce78d7f2ddf97631b5/docs/goals/2026-11-27-tideglass-unbound-v3.md)

- With the campaign's Q8_0 cache and decode flag, the single-token
  layer head writes Q8 K and V during convolution and head
  normalization. Separate cache planes hold codes and FP16 scales.
  Short calls write the sliding ring directly. For a wide append that
  would overwrite needed history, a shared scratch cache receives
  the surviving history and the new rows. After attention, only the
  new rows still needed by the ring are copied back.
  [Layer head and cache dispatch](https://github.com/0FL01/RedStrata/blob/35c899cb722093fd526797decd03956b8e11d6d9/src/poly/inkling2.cu)
- The single-token Q8 reader assigns one wave to each of eight KV
  heads. Within a wave, four groups of eight lanes each process a
  different key. Each lane reads 16 dimensions and uses them across
  the three associated query heads. Relative scores and online
  softmax accumulation stay in the kernel. A second kernel merges
  chunk partials with the sink and gate and can emit Q8_1 activations
  for the output projection. Scratch is reused across visits and
  bounded by 4,096 group/chunk/row combinations. The benchmark sets
  the decode chunk target to 160. Wide prompt batches dispatch to
  flash attention.
  [Decode and merge kernels](https://github.com/0FL01/RedStrata/blob/35c899cb722093fd526797decd03956b8e11d6d9/src/poly/inkling_attend.cu)

InkDNA2 stores FP32 K and V in head-major order, interleaved by position
within each head. Its sliding ring keeps extra rows for the active query
slice. Native attention already reuses KV loads across grouped queries
and merges online softmax partials. The rocBLAS path splits the score
and value products and uses shared scratch. InkDNA2 emits FP32
activations and launches separate output gating. The original InkDNA
64K reference also uses Q8_0 KV, which gives a second precision control
on the historical UD-Q2_K_XL benchmark.

For 65,536 positions and eight global visits, 32-element Q8_0 blocks
reduce raw KV capacity from 4 GiB to 1.0625 GiB. This is a capacity
calculation. The first independent engine experiment should isolate
Q8_0 storage, verify logit and token changes against FP32, and measure
whether the reduction prevents mapped-host reads. Reader tiling and
the fused output can then be measured independently.

The recorded RedStrata 64K replay requires an archived prompt ID file
and uses a continuation from an ordinary C++ prompt. Its reported
decode rate counts N−1 timed steps for N emitted IDs. InkDNA2's
existing local benchmark counts N completed steps. The campaign
publishes its input hashes and preparation procedure.
[Replay procedure](https://github.com/0FL01/RedStrata/blob/80bac602b2fa0c8c9927dbce78d7f2ddf97631b5/bench/results/2026-11-27-tideglass-unbound-v3/README.md)

## Expert execution

The same source revision groups compatible single-token Q, gate,
relative, K, and V projections by matrix format. A grouped launch shares
Q8_1 input activations where the projection inputs agree. The FFN
normalization also supplies a Q8_1 activation. The GPU expert path uses
ID-indexed gate/up and down matvecs, quantizing the intermediate
activation before down projection. The visit tail can sum cached
expert outputs alongside the convolution and residual update.
[Projection and visit tail](https://github.com/0FL01/RedStrata/blob/35c899cb722093fd526797decd03956b8e11d6d9/src/poly/inkling2.cu)

The campaign uses an expert profile seeded by a separate 2K warm-up
for each model, a 2,048 MiB VRAM reserve, eight host workers, and up to
64 in-flight expert swaps. Prompt staging can enqueue candidate expert
uploads before router readback. The staging path copies registered
expert spans directly from the mapped file and double-buffers pinned
bounce copies for other spans. For eligible calls, sparse misses can
execute on host workers while other experts upload. The one-token
router can send its scores and input to host memory directly from the
producing kernel. Residency determines where selected experts execute.
[Expert execution and routing](https://github.com/0FL01/RedStrata/blob/35c899cb722093fd526797decd03956b8e11d6d9/src/poly/engine.cpp)

InkDNA2 already groups tokens by expert for prefill and fuses the
single-token expert reduction with the convolution tail. It uses FP32
activations, static placement per phase, and GPU reads or staging for
mapped expert weights. In the initial 2K DASLab run every weight stayed
on the GPU. Its growing FP32 KV footprint is a separate constraint
from expert transfer overlap. The reference's Q4_0-specific projection
kernels apply to Tideglass weights, while the DASLab expert tensors
require their own formats.

## Replay the published token IDs

The 2K and 16K ID files can be reconstructed from the pinned RedStrata
checkout. The preparation script compares the comma-separated files to
the published campaign's SHA-256 values. The optional `--history`
argument verifies the 64K prompt if the original archived file is
available. The forced suffix for 64K is the same as for 16K. Use
`--context 65664` for a 65,536-ID prompt and its 128-ID suffix.
[Published measurements and input hashes](https://github.com/0FL01/RedStrata/blob/80bac602b2fa0c8c9927dbce78d7f2ddf97631b5/bench/results/2026-11-27-tideglass-unbound-v3/measurements.json)

```sh
model="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
python3 tests/prepare-redstrata.py /path/to/RedStrata "$model" /tmp/tideglass-ids
./build/inkdna bench --model "$model" --q8-kv --adaptive-kv --blas-prefill \
  --context 65536 --batch 2048 --report-every 2048 --decode-report-every 32 \
  --prompt-ids /tmp/tideglass-ids/16384-prompt.csv \
  --decode-ids /tmp/tideglass-ids/16384-decode.csv
```

The CLI uses the file lengths directly. The benchmark computes logits
after every forced ID and times all submitted decode steps. RedStrata
measures N−1 intervals after the first emitted ID. InkDNA2's
`--q8-kv` applies to global attention, while its sliding-window cache
uses FP32. The shared IDs align the token workload across the two GGUFs.
