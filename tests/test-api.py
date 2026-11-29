#!/usr/bin/env python3
"""Smoke-test a running InkDNA API with the default DASLab model."""

import argparse
import json
import os
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


MODEL = "inkling-2-mini"
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"


class Client:
    def __init__(self, base_url, key):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.http = build_opener(ProxyHandler({}))

    def open(self, path, body=None, *, anthropic=False):
        headers = {}
        if anthropic or path.startswith(MESSAGES):
            headers["anthropic-version"] = "2023-06-01"
        if self.key:
            if "anthropic-version" in headers:
                headers["x-api-key"] = self.key
            else:
                headers["Authorization"] = f"Bearer {self.key}"
        encoded = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            encoded = json.dumps({"model": MODEL, **body}).encode()
        return self.http.open(Request(self.base_url + path, encoded, headers), timeout=60)

    def json(self, path, body=None, **kwargs):
        with self.open(path, body, **kwargs) as response:
            return json.load(response)

    def events(self, path, body):
        events = []
        with self.open(path, {**body, "stream": True}) as response:
            assert response.headers.get_content_type() == "text/event-stream"
            for raw_line in response:
                line = raw_line.decode().rstrip("\r\n")
                if line.startswith("data: "):
                    data = line.removeprefix("data: ")
                    events.append(data if data == "[DONE]" else json.loads(data))
        return events


def check_chat(client, prompt):
    request = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
               "reasoning_effort": "none", "max_tokens": 128}
    reply = client.json(CHAT, request)
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["content"] == "hello"
    events = client.events(CHAT, {**request, "stream_options": {"include_usage": True}})
    assert events[-1] == "[DONE]"
    assert events[-2]["choices"] == [] and events[-2]["usage"] == reply["usage"]
    assert events[-3]["choices"][0]["finish_reason"] == "stop"
    deltas = [event["choices"][0]["delta"] for event in events[:-2]]
    assert deltas[0]["role"] == "assistant"
    assert "".join(delta.get("content", "") for delta in deltas) == "hello"
    stopped = client.json(CHAT, {**request, "stop": "llo"})["choices"][0]
    assert stopped["finish_reason"] == "stop" and stopped["message"]["content"] == "he"
    limited = client.json(CHAT, {**request, "max_tokens": 1})["choices"][0]
    assert limited["finish_reason"] == "length"
    return request, reply


def check_messages(client, prompt):
    request = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
               "thinking": {"type": "disabled"}, "max_tokens": 128}
    counted = client.json(MESSAGES + "/count_tokens", request)["input_tokens"]
    reply = client.json(MESSAGES, request)
    assert reply["usage"]["input_tokens"] == counted
    assert reply["content"] == [{"type": "text", "text": "hello"}]
    assert reply["stop_reason"] == "end_turn"
    events = client.events(MESSAGES, request)
    assert events[0]["type"] == "message_start"
    assert events[-1]["type"] == "message_stop"
    assert events[-2]["usage"]["output_tokens"] == reply["usage"]["output_tokens"]
    deltas = [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"]
    assert "".join(deltas) == "hello"


def check_responses(client, prompt):
    request = {"input": prompt, "temperature": 0, "reasoning": {"effort": "none"},
               "store": False, "max_output_tokens": 128}
    reply = client.json(RESPONSES, request)
    assert reply["status"] == "completed"
    assert reply["output"][0]["content"][0]["text"] == "hello"
    events = client.events(RESPONSES, request)
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"
    assert events[-1]["response"]["usage"] == reply["usage"]
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    assert "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta") == "hello"


def check_tools(client):
    prompt = "Call get_weather to check the weather in Paris. Use the tool before answering."
    name, description = "get_weather", "Returns the current weather for a city"
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    args = {"city": "Paris"}
    user = {"role": "user", "content": prompt}
    chat_fn = {"name": name, "description": description, "parameters": schema}
    chat = {"messages": [user], "tools": [{"type": "function", "function": chat_fn}],
            "temperature": 0, "max_tokens": 256, "reasoning_effort": "none"}
    chat_events = client.events(CHAT, chat)
    choice = [event["choices"][0] for event in chat_events[:-1]]
    delta = next(item["delta"]["tool_calls"][0] for item in choice if "tool_calls" in item["delta"])
    assert choice[-1]["finish_reason"] == "tool_calls"
    assert delta["function"]["name"] == name and json.loads(delta["function"]["arguments"]) == args
    call = {key: value for key, value in delta.items() if key != "index"}
    chat["messages"].extend([{"role": "assistant", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": call["id"], "content": "17 degrees Celsius"}])
    reply = client.json(CHAT, chat)
    assert "17" in reply["choices"][0]["message"]["content"]

    messages = {"messages": [user], "tools": [{"name": name, "description": description, "input_schema": schema}],
                "temperature": 0, "max_tokens": 256, "thinking": {"type": "disabled"}}
    events = client.events(MESSAGES, messages)
    block = next(event["content_block"] for event in events if event["type"] == "content_block_start")
    delta = next(event["delta"] for event in events if event["type"] == "content_block_delta")
    assert block["type"] == "tool_use" and block["name"] == name
    assert json.loads(delta["partial_json"]) == args
    assert events[-2]["delta"]["stop_reason"] == "tool_use"
    block["input"] = args
    messages["messages"].extend([{"role": "assistant", "content": [block]},
                                 {"role": "user", "content": [{"type": "tool_result",
                                   "tool_use_id": block["id"], "content": "17 degrees Celsius"}]}])
    reply = client.json(MESSAGES, messages)
    assert any("17" in block.get("text", "") for block in reply["content"])

    responses = {"input": [user], "tools": [{"type": "function", **chat_fn}], "temperature": 0,
                 "max_output_tokens": 256, "reasoning": {"effort": "none"}, "store": False}
    events = client.events(RESPONSES, responses)
    assert events[-1]["type"] == "response.completed"
    call = events[-1]["response"]["output"][0]
    assert call["type"] == "function_call" and call["name"] == name and json.loads(call["arguments"]) == args
    responses["input"].extend([call, {"type": "function_call_output", "call_id": call["call_id"],
                                     "output": "17 degrees Celsius"}])
    reply = client.json(RESPONSES, responses)
    assert any("17" in part.get("text", "") for item in reply["output"] for part in item.get("content", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:3987")
    args = parser.parse_args()
    client = Client(args.base_url, os.environ.get("INK_API_KEY"))
    assert client.json("/health")["status"] == "ok"
    assert client.json("/v1/models")["data"][0]["id"] == MODEL
    assert client.json("/v1/models", anthropic=True)["data"][0]["type"] == "model"
    if client.key:
        try:
            Client(args.base_url, None).json("/v1/models")
        except HTTPError as error:
            assert error.code == 401
            error.close()
        else:
            raise AssertionError("Server accepted a request without the configured API key")
    prompt = "Reply with only the word hello."
    original, initial_reply = check_chat(client, prompt)
    check_messages(client, prompt)
    check_responses(client, prompt)
    check_tools(client)
    repeated = client.json(CHAT, original)
    assert repeated["choices"] == initial_reply["choices"] and repeated["usage"] == initial_reply["usage"]
    print("Model discovery, authentication, streaming, tool round trips, and fresh requests passed.")


if __name__ == "__main__":
    main()
