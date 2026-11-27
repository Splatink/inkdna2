#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model="${INK_MODEL:-$HOME/.models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}"
ref="${PRISM_LLAMA_BIN:-$HOME/Documents/llama-prism}"
compare() {
    local reference_prompt=$1 expected actual
    shift
    expected=$("$ref/llama-tokenize" -m "$model" --ids --no-escape -p "$reference_prompt" 2>/dev/null)
    expected=$(tr -d '[],' <<<"$expected")
    actual=$(./run.sh tokenize --model "$model" "$@")
    if [[ "$actual" != "$expected" ]]; then
        printf 'Expected %s\nActual   %s\n' "$expected" "$actual" >&2
        return 1
    fi
}
for prompt in 'The capital of France is' $'We\'RE at 2026: café, cafe\u0301, 日本語 🚀\r\n  indentation\t  '; do
    compare "$prompt" --raw -p "$prompt"
done
prefix=$'<|im_start|>user\nHello, 日本語!<|im_end|>\n<|im_start|>assistant\n'
prompt=$' \tHello, 日本語!\r\n'
compare "$prefix"$'<think>\n' -p "$prompt"
compare "$prefix"$'<think>\n\n</think>\n\n' --effort none -p "$prompt"
printf '%s\n' 'Bonsai raw and single-turn chat token IDs match PrismML.'
