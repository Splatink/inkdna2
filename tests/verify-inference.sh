#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
prompt='The quick brown fox jumps over the lazy dog. Καλημέρα — café 日本語 🚀'
# DASLab IQ3_S fixtures from original InkDNA with FP32 KV. See docs/benchmarks.md.
expected='371 157021 161319 220 32329 160581 82 150053 149876 161703 153350 13 163631 71848 70700 69246 150220 162389 220 90626 22912 220 108185'
[[ "$(./run.sh tokenize --raw -p "$prompt")" == "$expected" ]]
for batch in 1 32; do
    ./run.sh --raw -p "$prompt" -n 0 --context 4096 --batch "$batch" --dump-logits "$tmp/$batch"
done
INK_GRAPH=0 ./run.sh --raw -p "$prompt" -n 0 --context 4096 --batch 1 --dump-logits "$tmp/no-graph"
cmp -- "$tmp/1" "$tmp/no-graph"
python3 - "$tmp" <<'PY'
from array import array
from pathlib import Path
import math
import sys

directory = Path(sys.argv[1])
x, y = [array('f', (directory / str(b)).read_bytes()) for b in (1, 32)]
assert len(x) == len(y) == 200058
assert all(math.isfinite(v) for a in (x, y) for v in a)
diff = max(abs(a - b) for a, b in zip(x, y))
assert diff < 0.001, f"Batch logits diverge: max difference {diff:g}"
best = [max(range(len(a)), key=a.__getitem__) for a in (x, y)]
assert best == [68014, 68014], f"Unexpected greedy tokens: {best}"
print(f"Tokenizer, graph replay and batch consistency passed. Maximum logit difference: {diff:g}")
PY

./run.sh --raw -p "$prompt" --temperature 0 --show-special --context 4096 --batch 32 -n 8 > "$tmp/direct-text"
printf '\n\nThe quick brown fox jumps\n' > "$tmp/reference-text"
cmp -- "$tmp/reference-text" "$tmp/direct-text"
printf '%s\n' 'Greedy completion matched original InkDNA on DASLab IQ3_S.'
INK_KV_DEVICE_TOKENS=8 ./run.sh --adaptive-kv --raw -p "$prompt" --temperature 0 --show-special \
    --context 4096 --batch 32 -n 8 --record-experts "$tmp/experts" > "$tmp/adaptive-text"
cmp -- "$tmp/direct-text" "$tmp/adaptive-text"
INK_KV_DEVICE_TOKENS=0 ./run.sh --adaptive-kv --raw -p "$prompt" --temperature 0 --show-special \
    --context 4096 --batch 32 -n 8 > "$tmp/host-text"
cmp -- "$tmp/direct-text" "$tmp/host-text"
awk '{ count[$1] += $3 } END {
    for (i = 0; i < 48; ++i) if (count[i] != 30 * 8) exit 1
}' "$tmp/experts"
printf '%s\n' 'Adaptive KV migration preserved generated tokens and all expert visits.'

for device_rows in 8 4096; do
    INK_KV_DEVICE_TOKENS="$device_rows" ./run.sh --q8-kv --adaptive-kv --raw -p "$prompt" \
        --temperature 0 --show-special --context 4096 --batch 32 -n 8 \
        --dump-logits "$tmp/q8-$device_rows.logits" > "$tmp/q8-$device_rows.txt"
done
cmp -- "$tmp/q8-8.logits" "$tmp/q8-4096.logits"
cmp -- "$tmp/q8-8.txt" "$tmp/q8-4096.txt"
printf '%s\n' 'Q8_0 staging and adaptive migration preserved logits and generated text.'
