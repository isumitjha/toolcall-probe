"""Requests to an OpenAI-compatible chat completions endpoint, and reading the answers."""

import ipaddress
import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPException
from importlib.metadata import version
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

VERSION = version("isumitjha-toolcall-probe")
MAX_BYTES = 8 * 2**20
# Statuses that mean a wrong URL, key or model name, so no scenario can be judged.
FATAL = {401: "check the API key", 403: "check the API key", 404: "check the URL and model name"}


class Failed(Exception):
    """One run of a scenario failed; the message says why."""


class Fatal(Exception):
    """Nothing can be judged: the server cannot be reached, or the URL, key or model is wrong."""


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    location: str = ""  # where a redirect points


Transport = Callable[[Request, float], Reply]


def printable(text: str) -> str:
    """Replace control characters, so a server cannot write escape codes to the terminal."""
    return "".join(char if char.isprintable() else "?" for char in text)


def quote(value: Any) -> str:
    """A value from the server as one line of JSON, for failure reasons. The output shortens
    reasons only after it has masked the API key, so a cut cannot leave part of the key."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (ValueError, RecursionError):
        return f"<{type(value).__name__}>"


def no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def loads(text: str | bytes) -> Any:
    """Strict JSON: Python's parser also accepts NaN and Infinity, which other clients reject."""
    try:
        return json.loads(text, parse_constant=no_constant)
    except RecursionError:
        raise ValueError("nested too deeply") from None


def redact(url: str) -> str:
    """The URL without credentials, query string or fragment, which often carry secrets."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        netloc = f"[{host}]" if ":" in host else host
        if parts.port:
            netloc += f":{parts.port}"
    except ValueError:
        return "<invalid URL>"
    query = "…" if parts.query else ""
    return urlunsplit((parts.scheme, netloc, parts.path, query, ""))


def loopback(host: str | None) -> bool:
    """Whether `host` is this machine, judged from the name alone (nothing is resolved).
    Connecting to 0.0.0.0, which some servers print as their address, also reaches it."""
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return False
    return address.is_loopback or address.is_unspecified


def endpoint(value: str) -> str:
    """The chat completions URL for an API base such as http://localhost:11434/v1. A URL that
    already ends in /chat/completions is used as it is."""
    if not (value.isascii() and value.isprintable()) or " " in value:
        raise ValueError("the URL must be ASCII without spaces; percent-encode anything else")
    try:
        parts = urlsplit(value)
        hostname, _ = parts.hostname, parts.port
    except ValueError:
        raise ValueError("not a valid URL") from None
    if parts.scheme not in ("http", "https") or not hostname:
        raise ValueError(f"not an http(s) URL: {redact(value)}")
    if "@" in parts.netloc:
        raise ValueError("URLs with embedded credentials are not accepted; see --api-key-env")
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # following it would send the API key wherever the server points


DIRECT = build_opener(NoRedirects, ProxyHandler({}))  # this machine is never reached via a proxy
PROXIED = build_opener(NoRedirects)


def urllib_transport(request: Request, timeout: float) -> Reply:
    """Send `request` and read the whole answer, which must arrive within `timeout` seconds.
    A socket timeout only limits each receive, and a server can keep http.client busy for ever
    (endless 100 Continue answers, headers or trailers sent a byte at a time), so the request
    runs in a thread that is abandoned once the time is up."""
    outcome: list[Reply | Exception] = []

    def fetch() -> None:
        try:
            outcome.append(read_reply(request, timeout))
        except Exception as exc:  # noqa: BLE001 - raised again below, in the caller's thread
            outcome.append(exc)

    worker = threading.Thread(target=fetch, daemon=True)
    worker.start()
    worker.join(timeout)
    if not outcome:
        raise TimeoutError
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0]


def read_reply(request: Request, timeout: float) -> Reply:
    deadline = time.monotonic() + timeout
    opener = DIRECT if loopback(urlsplit(request.full_url).hostname) else PROXIED
    try:
        response = opener.open(request, timeout=timeout)
    except HTTPError as exc:
        response = exc
    with response:
        chunks, size = [], 0
        while chunk := response.read1(65536):  # returns after each receive, unlike readline()
            size += len(chunk)
            if size > MAX_BYTES:
                raise Failed(f"the answer is larger than {MAX_BYTES >> 20} MiB")
            if time.monotonic() > deadline:  # stops reading once the caller has given up
                raise TimeoutError
            chunks.append(chunk)
        return Reply(response.status or 0, b"".join(chunks), response.headers.get("Location", ""))


def error_text(body: bytes) -> str:
    """The message in an error answer, or the start of the answer itself."""
    text = body.decode(errors="replace")
    try:
        data = loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            error = error.get("message")
        message = error if isinstance(error, str) else data.get("message", data.get("detail"))
        if isinstance(message, str) and message.strip():
            return quote(message)
    return quote(text) if text.strip() else "(empty answer)"


def completion(body: bytes) -> dict[str, Any]:
    try:
        answer = loads(body)
    except ValueError:
        raise Failed(f"the answer is not JSON: {quote(body.decode(errors='replace'))}") from None
    if not isinstance(answer, dict):
        raise Failed(f"the answer is not a JSON object: {quote(answer)}")
    if answer.get("error"):
        raise Failed(f"error: {error_text(body)}")
    return answer


def events(body: bytes) -> tuple[list[str], bool]:
    """The data of each server-sent event before `data: [DONE]`, and whether that came."""
    found: list[str] = []
    data: list[str] = []
    # Only CR and LF end a line: str.splitlines() would also split JSON text at U+2028.
    for line in [*re.split(r"\r\n|\r|\n", body.decode(errors="replace")), ""]:
        if line:
            field, _, value = line.partition(":")
            if field == "data":  # comments (": ...") and fields such as "event:" carry no chunk
                data.append(value.removeprefix(" "))
        elif data:
            if data == ["[DONE]"]:
                return found, True
            found.append("\n".join(data))
            data = []
    return found, False


def reassemble(body: bytes) -> dict[str, Any]:
    """A streamed answer put together into the shape of a non-streamed one, the way clients
    such as the OpenAI SDK do: tool call fragments are joined by their index."""
    found, done = events(body)
    if not found and not done:
        raise Failed(f"the answer is not an event stream: {quote(body.decode(errors='replace'))}")
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finish = None
    for number, data in enumerate(found, 1):
        try:
            chunk = loads(data)
        except ValueError:
            raise Failed(f"stream event {number} is not JSON: {quote(data)}") from None
        if not isinstance(chunk, dict):
            raise Failed(f"stream event {number} is not a JSON object: {quote(chunk)}")
        if chunk.get("error"):
            raise Failed(f"error in the stream: {error_text(data.encode())}")
        choices = chunk.get("choices", [])  # chunks with only usage or timings have none
        if not isinstance(choices, list):
            raise Failed(f"stream event {number} has choices that are not a list: {quote(chunk)}")
        for choice in choices:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise Failed(f"stream event {number} has a delta that is not an object")
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
            parts = delta.get("tool_calls") or []
            if not isinstance(parts, list):
                raise Failed(
                    f"stream event {number} has tool_calls that are not a list: {quote(parts)}"
                )
            for part in parts:
                merge(calls, part, number)
            finish = choice.get("finish_reason") or finish
    if not done:
        raise Failed("the stream ended without data: [DONE]")
    message = {"content": "".join(content) or None, "tool_calls": [*calls.values()] or None}
    return {"choices": [{"message": message, "finish_reason": finish}]}


def merge(calls: dict[int, dict[str, Any]], part: Any, number: int) -> None:
    """Add one streamed tool call fragment to the calls put together so far."""
    index = part.get("index") if isinstance(part, dict) else None
    if not isinstance(index, int) or isinstance(index, bool):
        raise Failed(f"stream event {number} has a tool call without an index: {quote(part)}")
    call = calls.setdefault(index, {"id": "", "function": {"name": "", "arguments": ""}})
    if isinstance(part.get("id"), str) and part["id"]:
        if call["id"]:  # the OpenAI SDK would join the two into one id
            joined = quote(call["id"] + part["id"])
            raise Failed(f"stream event {number} sends tool call {index} another id: {joined}")
        call["id"] = part["id"]
    function = part.get("function")
    if not isinstance(function, dict):
        return
    for key in ("name", "arguments"):
        value, so_far = function.get(key), call["function"][key]
        if isinstance(value, str) and isinstance(so_far, str):
            call["function"][key] = so_far + value
        elif value is not None:
            call["function"][key] = value  # not a string: the judgement reports it


@dataclass(frozen=True)
class Client:
    url: str
    key: str = ""
    timeout: float = 120.0
    transport: Transport = urllib_transport

    def ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The answer to one request. A streamed answer is put together into the same shape."""
        body = self.post(payload)
        return reassemble(body) if payload.get("stream") else completion(body)

    def post(self, payload: dict[str, Any]) -> bytes:
        headers = {"Content-Type": "application/json", "User-Agent": f"toolcall-probe/{VERSION}"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        request = Request(self.url, json.dumps(payload).encode(), headers, method="POST")
        try:
            reply = self.transport(request, self.timeout)
        except URLError as exc:  # raised before any answer: the server cannot be reached
            raise Fatal(f"cannot connect to {redact(self.url)}: {exc.reason}") from None
        except TimeoutError:
            raise Failed(f"no complete answer within {self.timeout:g} s") from None
        except (HTTPException, ValueError) as exc:
            # Their messages can quote the request line, query string included.
            raise Failed(f"broken HTTP answer ({type(exc).__name__})") from None
        except OSError as exc:
            raise Failed(f"connection lost ({exc.strerror or type(exc).__name__})") from None
        if 300 <= reply.status < 400:
            target = f": {redact(reply.location)}" if reply.location else ""
            raise Fatal(f"{redact(self.url)} redirects; pass the final URL instead{target}")
        if reply.status in FATAL:
            raise Fatal(f"HTTP {reply.status} ({FATAL[reply.status]}): {error_text(reply.body)}")
        if reply.status != 200:
            raise Failed(f"HTTP {reply.status}: {error_text(reply.body)}")
        return reply.body

    def mask(self, text: str) -> str:
        """`text` with the API key replaced by ***, as written or as escaped in JSON, since the
        output gets shared. Short values are placeholders such as "ollama" or "x" rather than
        secrets, and masking them would garble the output."""
        if len(self.key) < 8:
            return text
        for form in (self.key, json.dumps(self.key)[1:-1]):
            text = text.replace(form, "***")
        return text
