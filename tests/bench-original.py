#!/usr/bin/env python3
"""Measure the original InkDNA server on the matching raw 64K prompt."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path.home() / "Projects/inkdna")
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--model", type=Path, default=Path.home() / ".models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
    parser.add_argument("--file", type=Path, default=root / "LICENSE")
    parser.add_argument("--prompt-tokens", type=int, default=65408)
    parser.add_argument("--generate", type=int, default=128)
    parser.add_argument("--batch", type=int, default=512, help="server batch and microbatch size (default 512)")
    parser.add_argument("--server-log", type=Path, required=True)
    args = parser.parse_args()
    capacity_stop = args.prompt_tokens + args.generate == 65536
    if min(args.prompt_tokens, args.generate) < 1 or args.prompt_tokens + args.generate > 65536:
        parser.error("prompt and generation lengths must be positive and fit in 65536 tokens")
    if not 1 <= args.batch <= 65536:
        parser.error("batch size must be between 1 and 65536")
    tokens = list(map(int, subprocess.check_output([
        str(root / "build" / "inkdna"), "tokenize", "--raw", "--model", str(args.model), "--file", str(args.file),
    ], text=True).split()))
    if not tokens:
        parser.error("prompt has no tokens")
    prompt = [tokens[i % len(tokens)] for i in range(args.prompt_tokens)]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with tempfile.TemporaryDirectory(prefix="ink-bench-original-") as work, args.server_log.open("w") as log:
        profile = Path(work) / "experts.txt"
        shutil.copyfile(args.original / "experts.txt", profile)
        env = dict(os.environ, INKLING_MODEL=str(args.model), INK_EXPERT_PROFILE=str(profile))
        command = [str(args.original / "server.sh"), "64k", "--host", "127.0.0.1", "--port", str(port),
                   "--batch-size", str(args.batch), "--ubatch-size", str(args.batch),
                   "--no-warmup", "--no-context-shift"]
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                ready = time.monotonic() + 120
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"original server exited {process.returncode}; see {args.server_log}")
                    try:
                        with opener.open(base + "/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (urllib.error.URLError, TimeoutError):
                        pass
                    if time.monotonic() >= ready:
                        raise TimeoutError(f"original server did not start; see {args.server_log}")
                    time.sleep(0.25)
                request = urllib.request.Request(base + "/completion", data=json.dumps({
                    "prompt": prompt, "n_predict": args.generate, "temperature": 0, "ignore_eos": True, "cache_prompt": False,
                }).encode(), headers={"Content-Type": "application/json"})
                with opener.open(request, timeout=1200) as response:
                    result = json.load(response)
                timing = result["timings"]
                if timing["prompt_n"] != args.prompt_tokens or timing["predicted_n"] != args.generate:
                    raise RuntimeError(f"unexpected token counts; see {args.server_log}")
                if result.get("truncated") and not (capacity_stop and result.get("stop_type") == "limit"):
                    raise RuntimeError("original server reported an unexpected context truncation")
                print(json.dumps(dict(timing, prior_context=0, batch=args.batch, kv="Q8_0"), indent=2))
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()


if __name__ == "__main__":
    main()
