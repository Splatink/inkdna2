#!/usr/bin/env python3
"""Recreate and verify the published Tideglass prompt and forced decode IDs."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

REVISION = "35c899cb722093fd526797decd03956b8e11d6d9"
EXPECTED = {
    2048: (
        "2ef214a7d142601ec402d757c1fe2eb70a8689e9e9c0f1431b366781270b14be",
        "31b28c1a2fc13219eac6ac37a2f9a876c059fc767080a3ba85f8241c9001f95e",
    ),
    16384: (
        "d50eb0f1049f2fe7cc42660b540e32597634735320bcedc950713eb9d39a29ed",
        "417baa39612443fb31d7ed7c0a672a5155fe227095b7d6078e32772eb2889395",
    ),
    65536: (
        "730d592f291c9b45e3e5f894aa062368b41fa7e4eaaf5faacc77e277946bb562",
        "417baa39612443fb31d7ed7c0a672a5155fe227095b7d6078e32772eb2889395",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("redstrata", type=Path, help="RedStrata Git checkout")
    parser.add_argument("model", type=Path, help="GGUF providing the tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, help="Original archived 64K prompt CSV")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "-C", str(args.redstrata), "show", f"{REVISION}:src/poly/main.cpp"]
    )
    ids = subprocess.check_output(
        [str(root / "build" / "inkdna"), "tokenize", "--model", str(args.model), "--raw", "--file", "-"],
        input=source,
    ).split()
    workloads = {
        2048: (ids[:2048], ids[2048:2304]),
        16384: (ids[:16384], ids[16384:16512]),
    }
    if args.history:
        prefix = [str(int(token)).encode() for token in args.history.read_bytes().split(b",")]
        workloads[65536] = (prefix[:65536], ids[16384:16512])
    checked = {}
    for length, pair in workloads.items():
        for kind, tokens, expected in zip(("prompt", "decode"), pair, EXPECTED[length]):
            data = b",".join(tokens)
            digest = sha256(data).hexdigest()
            if digest != expected:
                parser.error(f"{length} {kind} SHA-256 {digest}, expected {expected}")
            checked[f"{length}-{kind}.csv"] = data
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in checked.items():
        (args.output / name).write_bytes(data)
        print(f"{name} {sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
