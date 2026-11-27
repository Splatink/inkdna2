# InkDNA2

Start a fresh session with [HANDOFF.md](HANDOFF.md) for the current baseline, hardware constraints, and experiments to resume.

Build with CMake and Ninja via `./build.sh`. `./run.sh` starts an existing build and the CLI discovers models under the current user’s `~/.models`.
The next target is the installed Ternary Bonsai 2.5 27B PTQ1_0 GGUF and its matching Q8_0 vision projector on the Radeon RX 6750 XT (Navi 22, gfx1030 target). See the handoff for the exact filenames. Preserve the existing Inkling backend as a regression baseline.

Implement the engine and command-line interface in C23. Build GPU kernels with HIP's AMD compiler, using C-style code and limiting compiler-specific syntax to GPU declarations, intrinsics, launches, and the C ABI boundary.

The acceptance targets are at least 65,536 tokens of context and sustained throughput of at least 25 generated tokens/s and 500 prompt tokens/s as the context fills. For Bonsai, keep the inference working set GPU-resident and measure how much context beyond 64K fits with Q4_0 KV. Compare Bonsai against a compatible reference runtime on matched workloads. Compare Inkling against original InkDNA. Provide CLI presets, reproducible benchmarks, and user documentation.

Every agent working on InkDNA2 must make a Git commit at each meaningful milestone. Verify the work before committing and keep unrelated changes out of the commit.

Keep this an independent engine. Use other engines as references for model semantics and benchmarking. Preserve each model's execution semantics, including Inkling's expert selections, convolution history, relative attention, and loop messages. Preserve the supplied Bonsai weights. Evaluate cache precision and other numerical changes against reference inference before making quality claims.

Report prompt length, prior context, batch size, generation length, and cache precision with throughput. Keep throughput averages and per-window measurements distinct. Save reproducible commands and results in docs. Never terminate other GPU workloads for a benchmark.
