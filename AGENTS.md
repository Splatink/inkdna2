# InkDNA2

Build with `./build.sh`. Run `./run.sh --help` for the standalone CLI.
The target is the installed Inkling-2-Mini-UD-Q2_K_XL GGUF and Radeon RX 6750 XT (Navi 22, gfx1030 target).

Keep this an independent engine. The sibling InkDNA project is a reference for file format semantics and benchmark comparisons only. Preserve all model layers, expert selections, convolution history, relative attention, and loop messages. Evaluate numerical changes against reference inference before making quality claims.

Report prompt length, prior context, batch size, generation length, and cache precision with throughput. Keep throughput averages and per-window measurements distinct. Save reproducible commands and results in docs. Never terminate other GPU workloads for a benchmark.
