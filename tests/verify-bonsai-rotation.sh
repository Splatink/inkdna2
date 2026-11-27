#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model="${INK_MODEL:-$HOME/.models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
"${CC:-cc}" -std=c23 -O2 -D_GNU_SOURCE -D__HIP_PLATFORM_AMD__ -Wall -Wextra \
    -Isrc tests/verify_bonsai_rotation.c src/gguf.c src/common.c \
    -lamdhip64 -lm -o "$tmp/verify"
"$tmp/verify" "$model" "${INK_KERNELS:-build/kernels.co}"
