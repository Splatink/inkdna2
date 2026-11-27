#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model="${INK_MODEL:-$HOME/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf}"
ref="${INK_REF:-$HOME/Projects/inkdna/engine}"
ref_include="${INK_REF_INCLUDE:-$ref/ggml/include}"
ref_lib="${INK_REF_LIB:-$ref/build/bin}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
"${HIPCXX:-hipcc}" --genco -O3 --offload-arch=gfx1030 -mno-wavefrontsize64 \
    tests/quant_probe.hip -o "$tmp/probe.co"
"${CC:-cc}" -std=c23 -O2 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra \
    -Isrc -I"$ref_include" tests/verify_quant.c src/gguf.c src/common.c \
    -L"$ref_lib" -Wl,-rpath,"$ref_lib" -lggml-base -lamdhip64 -lm -o "$tmp/verify"
"$tmp/verify" "$model" "$tmp/probe.co" "$@"
