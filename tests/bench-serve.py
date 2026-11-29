#!/usr/bin/env python3
"""Measure streamed Chat Completions requests against an InkDNA server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import ProxyHandler, Request, build_opener


CHAT = "/v1/chat/completions"
COUNT = "/v1/messages/count_tokens"
INSTRUCTION = "\n\nWrite a detailed technical overview of the text above in at least 500 words."


def exact_prompt(count_tokens, source, target):
    def prompt(size, padding=""):
        copies, tail = divmod(size, len(source))
        return source * copies + source[:tail] + padding + INSTRUCTION

    low, high = 0, target * 4
    while count_tokens(prompt(high)) < target:
        high *= 2
    while low <= high:
        middle = (low + high) // 2
        text = prompt(middle)
        count = count_tokens(text)
        if count == target:
            return text
        if count < target:
            low = middle + 1
        else:
            high = middle - 1
    # A tokenizer boundary can skip the target when the source is sliced.
    for size in range(high, max(-1, high - 16), -1):
        missing = target - count_tokens(prompt(size))
        if 0 < missing <= 32:
            text = prompt(size, " x" * missing)
            if count_tokens(text) == target:
                return text
    raise ValueError(f"Could not construct a prompt of exactly {target} tokens")


def measure(open_request, text, wanted, generate):
    start = time.monotonic()
    first = None
    prompt = generated = None
    stop = None
    reply = hashlib.sha256()
    with open_request(CHAT, text, reasoning_effort="none", max_tokens=generate, temperature=0,
                      stream=True, stream_options={"include_usage": True}) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise RuntimeError("Expected a streaming Chat Completions response")
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event)
            if usage := event.get("usage"):
                prompt = usage["prompt_tokens"]
                generated = usage["completion_tokens"]
            for choice in event["choices"]:
                stop = choice["finish_reason"] or stop
                delta = choice["delta"]
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    if first is None:
                        first = time.monotonic()
                    reply.update(piece.encode())
        else:
            raise RuntimeError("Chat Completions stream ended before [DONE]")
    end = time.monotonic()
    if prompt != wanted or generated is None or first is None or stop is None:
        raise RuntimeError(f"Incomplete measurement with {prompt} prompt and {generated} output tokens")
    return dict(prompt_tokens=prompt, prior_context=0, requested_tokens=generate, output_tokens=generated,
                stop_reason=stop, first_content_seconds=round(first - start, 6),
                total_seconds=round(end - start, 6), reply_sha256=reply.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:3987")
    parser.add_argument("--file", type=Path, default=Path(__file__).resolve().parents[1] / "LICENSE")
    parser.add_argument("--prompt-tokens", nargs="+", type=int, default=[2048, 16384])
    parser.add_argument("--generate", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if min(*args.prompt_tokens, args.generate, args.repeat) < 1:
        parser.error("token counts and repeat count must be positive")
    opener = build_opener(ProxyHandler({}))
    key = os.environ.get("INK_API_KEY")

    def open_request(path, text, **options):
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        if path == COUNT:
            headers["anthropic-version"] = "2023-06-01"
        body = dict(model="inkling-2-mini", messages=[dict(role="user", content=text)], **options)
        request = Request(args.base_url.rstrip("/") + path, json.dumps(body).encode(), headers)
        return opener.open(request, timeout=600)

    def count_tokens(text):
        # For a single user message, disabled thinking gives the same template as Chat's none.
        with open_request(COUNT, text, thinking={"type": "disabled"}) as response:
            return json.load(response)["input_tokens"]

    source = args.file.read_text(encoding="utf-8")
    if not source:
        parser.error("the prompt source is empty")
    source += "\n"
    for wanted in args.prompt_tokens:
        text = exact_prompt(count_tokens, source, wanted)
        for trial in range(1, args.repeat + 1):
            result = measure(open_request, text, wanted, args.generate)
            print(json.dumps(dict(trial=trial, **result)), flush=True)


if __name__ == "__main__":
    main()
