# InkDNA2

Start a fresh session with [HANDOFF.md](HANDOFF.md) for the current baseline, hardware constraints, and experiments to resume.

Build with CMake and Ninja via `./build.sh`. `./run.sh` starts an existing build and the CLI discovers models under the current user’s `~/.models`.
The target is the installed Inkling-2-Mini-UD-Q2_K_XL GGUF and Radeon RX 6750 XT (Navi 22, gfx1030 target).

Implement the engine and command-line interface in C23. Build GPU kernels with HIP's AMD compiler, using C-style code and limiting compiler-specific syntax to GPU declarations, intrinsics, launches, and the C ABI boundary.

The acceptance targets are at least 65,536 tokens of context and sustained throughput of at least 25 generated tokens/s and 500 prompt tokens/s as the context fills. Compare throughput against the original InkDNA on matched workloads. Provide CLI presets, reproducible benchmarks, and user documentation.

Every agent working on InkDNA2 must make a Git commit at each meaningful milestone. Verify the work before committing and keep unrelated changes out of the commit.

Keep this an independent engine. The sibling InkDNA project is a reference for file format semantics and benchmark comparisons only. Preserve all model layers, expert selections, convolution history, relative attention, and loop messages. Evaluate numerical changes against reference inference before making quality claims.

Report prompt length, prior context, batch size, generation length, and cache precision with throughput. Keep throughput averages and per-window measurements distinct. Save reproducible commands and results in docs. Never terminate other GPU workloads for a benchmark.
