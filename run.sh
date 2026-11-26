#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export INK_MODEL="${INK_MODEL:-$HOME/.models/Inkling-2-Mini-UD-Q2_K_XL.gguf}"
export INK_KERNELS="${INK_KERNELS:-$root/build/kernels.co}"
if [[ ! -x "$root/build/inkdna2" || ! -f "$INK_KERNELS" ]]; then
    "$root/build.sh"
fi
exec "$root/build/inkdna2" "$@"
