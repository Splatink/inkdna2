#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
hip=()
if [[ -n "${HIPCXX:-}" ]]; then
    hip+=("-DINK_HIPCC:FILEPATH=$(command -v -- "$HIPCXX")")
fi
cmake -S "$root" -B "$root/build" -G Ninja -DINK_ROCBLAS="${INK_ROCBLAS:-OFF}" "${hip[@]}" "$@"
cmake --build "$root/build"
