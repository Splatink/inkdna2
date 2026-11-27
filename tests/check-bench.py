#!/usr/bin/env python3
"""Check a full-window InkDNA2 benchmark against the sustained targets."""

import argparse
from pathlib import Path
import re
import sys

LINE = re.compile(
    r"^(prefill|decode)(-window)? \[(\d+),(\d+)\) (\d+) tokens "
    r"(\d+\.\d+) s (\d+\.\d+) tokens/s$"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--context", type=int, default=65536)
    args = parser.parse_args()
    sections = {"prefill": [], "decode": []}
    totals = {}
    for line in args.log.read_text().splitlines():
        match = LINE.fullmatch(line)
        if not match:
            continue
        phase, window, start, end, count, elapsed, rate = match.groups()
        start, end, count = map(int, (start, end, count))
        if start + count != end or count <= 0:
            parser.error(f"invalid measurement interval: {line}")
        if window:
            sections[phase].append((start, end, float(rate)))
        else:
            if phase in totals:
                parser.error(f"multiple runs in {args.log}; use one log per run")
            totals[phase] = (start, end, float(rate))
    if set(totals) != set(sections):
        parser.error("missing a completed prefill or decode measurement")
    if totals["prefill"][0] != 0 or totals["prefill"][1] != totals["decode"][0]:
        parser.error("decode does not directly follow prefill")
    if totals["decode"][1] < args.context:
        parser.error(f"the run reached {totals['decode'][1]} tokens, expected {args.context}")

    passed = True
    for phase, threshold in (("prefill", 500), ("decode", 25)):
        start, end, average = totals[phase]
        windows = sections[phase]
        next_start = start
        for left, right, _ in windows:
            if left != next_start:
                parser.error(f"non-contiguous {phase} windows")
            next_start = right
        if not windows or next_start != end:
            parser.error(f"missing {phase} windows")
        first, last, minimum = windows[0][2], windows[-1][2], min(w[2] for w in windows)
        meets_target = minimum >= threshold
        passed &= meets_target
        print(
            f"{phase}: {end - start:,} tokens, mean {average:.2f}, "
            f"first {first:.2f}, last {last:.2f}, min {minimum:.2f} tokens/s "
            f"({'PASS' if meets_target else 'FAIL'}, target {threshold})"
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
