#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
daslab="$HOME/.models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
if [[ -z "${INK_MODEL:-}" && -f "$daslab" ]]; then
    export INK_MODEL="$daslab"
fi
export INK_KERNELS="${INK_KERNELS:-$root/build/kernels.co}"
if [[ ! -x "$root/build/inkdna2" || ! -f "$INK_KERNELS" ]]; then
    printf '%s\n' 'InkDNA2 build artifacts are missing. Run build.sh first.' >&2
    exit 1
fi
exec "$root/build/inkdna2" "$@"
