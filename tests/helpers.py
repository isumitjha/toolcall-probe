"""Answers that a server handling tool calls correctly gives, and a transport that serves them."""

import json
from typing import Any

from toolcall_probe.client import Reply

FACTS = {
    "city": "Paris",
    "country": "France",
    "population_millions": 2.1,
    "landmarks": ["Eiffel Tower", "Louvre"],
}
EVENT = {
    "title": "Design review",
    "priority": "high",
    "start": {"date": "2027-03-15", "time": "14:30"},
    "duration_minutes": 45,
    "attendees": [{"name": "Ana", "email": "ana@example.com"}, {"name": "Ben"}],
}


def call(name: str, arguments: Any, id: str = "call_1") -> dict[str, Any]:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def answer(content: Any = None, calls: Any = None, finish: Any = "") -> dict[str, Any]:
    if finish == "":
        finish = "tool_calls" if calls else "stop"
    message = {"role": "assistant", "content": content, "tool_calls": calls}
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


PARIS = call("get_weather", {"city": "Paris"})


def correct(payload: dict[str, Any]) -> dict[str, Any]:
    """The answer to one of the scenario requests from a server that gets everything right."""
    last, choice = payload["messages"][-1], payload.get("tool_choice")
    if "response_format" in payload:
        return answer(json.dumps(FACTS))
    if last["role"] == "tool":
        return answer("It is 17 °C with light rain in Paris.")
    if choice == "none" or "2 + 2" in last["content"]:
        return answer("4")
    if isinstance(choice, dict):  # a forced call ends with "stop", as OpenAI's API does
        return answer(calls=[call("get_time", {"timezone": "Europe/Paris"})], finish="stop")
    if "Tokyo" in last["content"]:
        tokyo = call("get_weather", {"city": "Tokyo"}, id="call_2")
        return answer(calls=[PARIS, tokyo])
    if payload["tools"][0]["function"]["name"] == "create_event":
        return answer(calls=[call("create_event", EVENT)])
    return answer(calls=[PARIS])


def sse(*chunks: Any, done: bool = True) -> bytes:
    events = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return "".join(events + ["data: [DONE]\n\n"] * done).encode()


def delta(finish: str | None = None, **fields: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


def stream(full: dict[str, Any]) -> bytes:
    """`full` as server-sent events, with each call's arguments split into 4-character pieces."""
    choice = full["choices"][0]
    message = choice["message"]
    chunks = [delta(role="assistant")]
    if message["content"]:
        chunks.append(delta(content=message["content"]))
    for index, made in enumerate(message["tool_calls"] or []):
        function, arguments = made["function"], made["function"]["arguments"]
        first = {"name": function["name"], "arguments": ""}
        chunks.append(delta(tool_calls=[{"index": index, "id": made["id"], "function": first}]))
        for start in range(0, len(arguments), 4):
            piece = {"arguments": arguments[start : start + 4]}
            chunks.append(delta(tool_calls=[{"index": index, "function": piece}]))
    chunks.append(delta(choice["finish_reason"]))
    return sse(*chunks)


def server(respond=correct, requests: list | None = None):
    """A transport that answers each request with `respond(payload)`: a Reply as it is,
    otherwise as JSON, or as an event stream when the request asks for one."""

    def transport(request, timeout):
        payload = json.loads(request.data)
        if requests is not None:
            requests.append((request, timeout))
        found = respond(payload)
        if isinstance(found, Reply):
            return found
        return Reply(200, stream(found) if payload.get("stream") else json.dumps(found).encode())

    return transport
