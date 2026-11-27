#!/usr/bin/env python3
"""Compare greedy tokens with and without embedded MTP in PrismML on CPU."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path.home() / ".models" /
                        "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")
    parser.add_argument("--reference", type=Path, default=Path(os.environ.get(
        "PRISM_LLAMA_BIN", Path.home() / "Documents/llama-prism")))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plain = run(args, "none")
    mtp = run(args, "draft-mtp")
    if plain["tokens"] != mtp["tokens"]:
        raise SystemExit("PrismML plain and MTP greedy tokens differ")
    if not mtp["timings"].get("draft_n_accepted", 0):
        raise SystemExit("PrismML MTP run accepted no draft tokens")


def run(args, mode):
    request = {
        "prompt": "The first ten positive integers are 1, 2, 3,",
        "n_predict": 16, "temperature": 0, "seed": 42,
        "cache_prompt": False, "return_tokens": True,
    }
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    address = f"http://127.0.0.1:{port}"
    with (args.output / f"{mode}.log").open("w") as log, subprocess.Popen([
        str(args.reference / 'llama-server'), "-m", str(args.model),
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-t", "4", "-c", "512", "-b", "32", "-ub", "32", "-np", "1",
        "-ctk", "f16", "-ctv", "f16", "--no-mmproj", "--spec-type", mode,
        "--spec-draft-n-max", "3",
    ], stdout=log, stderr=subprocess.STDOUT) as server:
        try:
            deadline = time.monotonic() + 30
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited: {server.returncode}; see {log.name}")
                try:
                    with urllib.request.urlopen(address + "/health", timeout=1) as health:
                        if health.status == 200:
                            break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.5)
            query = urllib.request.Request(address + "/completion", data=json.dumps(request).encode(),
                                           headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(query, timeout=120) as result:
                data = json.load(result)
            (args.output / f"{mode}.json").write_text(json.dumps(data, indent=2) + "\n")
            print(mode, data["tokens"], data["timings"], flush=True)
            return data
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=15)


if __name__ == "__main__":
    main()
