#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
projector="${INK_MMPROJ:-$HOME/.models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf}"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"${CC:-cc}" -O2 -std=c23 -D_GNU_SOURCE -Wall -Wextra -Isrc \
    tests/verify_bonsai_image.c src/bonsai_image.c src/gguf.c src/common.c -lm -o "$tmp/probe"
python3 - "$tmp/probe" "$projector" <<'PY'
from array import array
from io import BytesIO
import subprocess
import sys
from PIL import Image

probe, projector = sys.argv[1:]
for source, target in (((224, 224), (224, 224)), ((187, 112), (192, 128)),
                       ((17, 31), (96, 128)), ((2501, 1701), (2464, 1664))):
    count = source[0] * source[1] * 3
    data = (bytes(range(256)) * ((count + 255) // 256))[:count]
    stream = BytesIO(subprocess.check_output([probe, projector, *map(str, source)], input=data))
    w, h, grid_w, grid_h, span = map(int, stream.readline().split())
    assert (w, h) == target
    assert (grid_w, grid_h, span) == (w // 32, h // 32, max(w, h) // 32)
    mean, std = zip(*(map(float, stream.readline().split()) for _ in range(3)))
    for i in range(grid_w * grid_h):
        assert list(map(int, stream.readline().split())) == [4, 4 + i // grid_w, 4 + i % grid_w, 0]

    actual = array('f', stream.read())
    expected = Image.frombytes('RGB', source, data).resize(target, Image.Resampling.BICUBIC).tobytes()
    assert len(actual) == len(expected)
    error = max(abs(pixel - (byte / 255 - mean[i % 3]) / std[i % 3])
                for i, (byte, pixel) in enumerate(zip(expected, actual)))
    assert error < 1e-6
    print(f"{source} -> {target}, {grid_w * grid_h} visual rows, position span {span}, max pixel error {error:.3g}")
PY
