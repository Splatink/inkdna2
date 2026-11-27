#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p build
defines=()
libraries=()
if [[ "${INK_ROCBLAS:-0}" == 1 ]]; then
    defines+=(-DINK_ROCBLAS)
    libraries+=(-lrocblas)
fi
"${HIPCXX:-hipcc}" --genco -O3 --offload-arch=gfx1030 -mno-wavefrontsize64 \
    "${defines[@]}" src/kernels.hip -o build/kernels.co
"${CC:-cc}" -std=c23 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -O3 -Wall -Wextra \
    "${defines[@]}" src/common.c src/gguf.c src/engine.c src/tokenizer.c src/main.c \
    -lamdhip64 -lpcre2-8 "${libraries[@]}" -lm -o build/inkdna2
