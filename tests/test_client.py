import io
import json
import threading
import time
from email.message import Message
from http.client import InvalidURL, RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request

import pytest

from tests.helpers import answer, delta, server, sse
from toolcall_probe import client
from toolcall_probe.client import (
    VERSION,
    Client,
    Failed,
    Fatal,
    NoRedirects,
    Reply,
    endpoint,
    events,
    loopback,
    printable,
    quote,
    reassemble,
    redact,
    urllib_transport,
)

KEY = "probe-test-key-0123456789"  # not a real credential format
URL = "https://api.example.com/v1/chat/completions"


def replying(status, body=b"", location=""):
    return lambda request, timeout: Reply(status, body, location)


def raising(exc):
    def transport(request, timeout):
        raise exc

    return transport


def failure(probe, payload=None):
    with pytest.raises(Failed) as exc:
        probe.ask(payload or {"model": "m"})
    return str(exc.value)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("http://localhost:11434/v1", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:8080/v1/", "http://localhost:8080/v1/chat/completions"),
        ("HTTPS://api.example.com/v1/chat/completions", URL),
        ("https://api.example.com/v1/chat/completions/", URL),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1/chat/completions"),
        ("https://h.example/openai?api-version=1#x", "https://h.example/openai/chat/completions?api-version=1"),
    ],
)  # fmt: skip
def test_endpoint_appends_the_chat_completions_path(given, expected):
    assert endpoint(given) == expected


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ("file:///etc/passwd", "not an http(s) URL"),
        ("ftp://example.com/v1", "not an http(s) URL"),
        ("localhost:11434/v1", "not an http(s) URL"),
        ("http:///v1", "not an http(s) URL"),
        ("http://user:secret@example.com/v1", "embedded credentials"),
        ("http://example.com:99999/v1", "not a valid URL"),
        ("http://[::1/v1", "not a valid URL"),
        ("http://example.com/v1 x", "ASCII without spaces"),
        ("http://exämple.com/v1", "ASCII without spaces"),
        ("http://example.com/\x1b[2Jv1", "ASCII without spaces"),
    ],
)
def test_endpoint_rejects(given, message):
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")) as exc:
        endpoint(given)
    assert "secret" not in str(exc.value)


def test_redact_drops_credentials_query_and_fragment():
    assert redact("https://u:p@h.example:8443/v1?key=abc#f") == "https://h.example:8443/v1?…"
    assert redact("http://[::1]:8000/v1") == "http://[::1]:8000/v1"
    assert redact("http://[::1/v1") == "<invalid URL>"
    assert redact("/v1/chat/completions/") == "/v1/chat/completions/"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("localhost", True),
        ("127.0.0.1", True),
        ("127.8.9.10", True),
        ("::1", True),
        ("0.0.0.0", True),
        ("::", True),
        ("localhost.example.com", False),
        ("127.0.0.1.example.com", False),
        ("10.0.0.5", False),
        ("192.168.1.20", False),
        ("api.example.com", False),
        ("", False),
        (None, False),
    ],
)
def test_loopback_is_judged_from_the_name_alone(host, expected):
    assert loopback(host) is expected


def test_printable_replaces_escapes_and_bidi_controls():
    assert (
        printable("ok \x1b[31mred\x07 \u202egnp.exe \x9b2J\nnext")
        == "ok ?[31mred? ?gnp.exe ?2J?next"
    )


def test_quote_is_one_line_and_survives_deep_nesting():
    assert quote("a\nb\x1b") == '"a\\nb\\u001b"'
    deep: list = []
    for _ in range(100_000):
        deep = [deep]
    assert quote(deep).startswith(("<list>", "[[["))  # 3.14+ can encode it


def test_request_shape_and_user_agent():
    requests = []
    probe = Client(URL, timeout=7, transport=server(lambda payload: answer("4"), requests))
    probe.ask({"model": "m", "messages": []})
    ((request, timeout),) = requests
    assert request.get_method() == "POST" and request.full_url == URL and timeout == 7
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("User-agent") == f"toolcall-probe/{VERSION}"
    assert json.loads(request.data) == {"model": "m", "messages": []}
    assert request.get_header("Authorization") is None


def test_the_key_is_sent_as_a_bearer_token():
    requests = []
    Client(URL, KEY, transport=server(lambda payload: answer("4"), requests)).ask({})
    assert requests[0][0].get_header("Authorization") == f"Bearer {KEY}"


@pytest.mark.parametrize(
    ("status", "body", "reason"),
    [
        (400, b'{"error": {"message": "tool_choice is not supported"}}', 'HTTP 400: "tool_choice is'),
        (400, b'{"object": "error", "message": "bad schema", "code": 400}', 'HTTP 400: "bad schema"'),
        (500, b'{"error": "template failed"}', 'HTTP 500: "template failed"'),
        (422, b'{"detail": "field required"}', 'HTTP 422: "field required"'),
        (500, b"<html>Internal Server Error</html>", 'HTTP 500: "<html>Internal Server'),
        (502, b"", "HTTP 502: (empty answer)"),
        (429, b'{"error": {"message": ""}}', 'HTTP 429: "{\\"error\\"'),
        (200, b"not json", 'the answer is not JSON: "not json"'),
        (200, b"[1, 2]", "the answer is not a JSON object: [1, 2]"),
        (200, b'{"error": {"message": "model crashed"}}', 'error: "model crashed"'),
        (200, b"[" * 100_000 + b"]" * 100_000, "the answer is not "),  # JSON, or an object
        (200, b"\xff\xfe", "the answer is not JSON"),
        (200, b'{"choices": [], "x": NaN}', "the answer is not JSON"),
        (200, b'{"choices": [], "x": -Infinity}', "the answer is not JSON"),
    ],
)  # fmt: skip
def test_answers_that_fail_one_run(status, body, reason):
    assert reason in failure(Client(URL, transport=replying(status, body)))


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (401, b'{"error": {"message": "Invalid API key"}}', 'HTTP 401 (check the API key): "Invalid API key"'),
        (403, b"forbidden", 'HTTP 403 (check the API key): "forbidden"'),
        (404, b'{"error": {"message": "model \\"x\\" not found"}}', "(check the URL and model name)"),
    ],
)  # fmt: skip
def test_wrong_key_url_or_model_stops_the_run(status, body, message):
    with pytest.raises(Fatal) as exc:
        Client(URL, transport=replying(status, body)).ask({})
    assert message in str(exc.value)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_redirects_stop_the_run_and_name_the_target_redacted(status):
    target = "https://other.example/v1/chat/completions?token=abc"
    with pytest.raises(Fatal) as exc:
        Client(URL, transport=replying(status, location=target)).ask({})
    assert str(exc.value) == (
        f"{URL} redirects; pass the final URL instead: https://other.example/v1/chat/completions?…"
    )
    with pytest.raises(Fatal) as exc:
        Client(URL, transport=replying(status)).ask({})
    assert str(exc.value) == f"{URL} redirects; pass the final URL instead"


@pytest.mark.parametrize(
    ("exc", "kind", "message"),
    [
        (URLError(ConnectionRefusedError(61, "Connection refused")), Fatal, "cannot connect to"),
        (URLError(TimeoutError("timed out")), Fatal, "cannot connect to"),
        (URLError("[SSL: CERTIFICATE_VERIFY_FAILED]"), Fatal, "CERTIFICATE_VERIFY_FAILED"),
        (TimeoutError(), Failed, "no complete answer within 7 s"),
        (RemoteDisconnected("Remote end closed"), Failed, "broken HTTP answer (RemoteDisconnected)"),
        (InvalidURL(f"can't contain control characters '/v1?key={KEY} x'"), Failed, "(InvalidURL)"),
        (ValueError(f"Invalid header value b'Bearer {KEY}\\n'"), Failed, "(ValueError)"),
        (ConnectionResetError(54, "Connection reset by peer"), Failed, "(Connection reset by peer)"),
    ],
)  # fmt: skip
def test_transport_errors(exc, kind, message):
    probe = Client(f"{URL}?key=abc", KEY, timeout=7, transport=raising(exc))
    with pytest.raises(kind) as caught:
        probe.ask({})
    assert message in str(caught.value)
    assert KEY not in str(caught.value) and "key=abc" not in str(caught.value)


def test_mask_hides_the_key_as_written_and_as_escaped_in_json():
    assert Client(URL, KEY).mask(f"a {KEY} b {KEY}") == "a *** b ***"
    odd = 'key"with\\quotes'
    assert Client(URL, odd).mask(f"x {json.dumps(odd)} y") == 'x "***" y'


def test_short_placeholder_keys_are_not_masked():
    assert Client(URL, "ollama").mask("ollama and index") == "ollama and index"
    assert Client(URL, "x").mask("index") == "index"
    assert Client(URL, "12345678").mask("a12345678b") == "a***b"


# The default transport


class Response(io.BytesIO):
    """An answer that arrives one line per receive."""

    def __init__(self, body=b"", status=200):
        super().__init__(body)
        self.status, self.headers = status, Message()

    def read1(self, size=-1):
        return self.readline(size)


def test_redirects_are_never_followed():
    assert NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://x") is None
    assert Client(URL).transport is urllib_transport
    for opener in (client.DIRECT, client.PROXIED):
        assert any(isinstance(h, NoRedirects) for h in vars(opener)["handlers"])


def test_this_machine_is_reached_without_a_proxy(monkeypatch):
    assert any(isinstance(h, ProxyHandler) for h in vars(client.PROXIED)["handlers"])
    assert not any(isinstance(h, ProxyHandler) for h in vars(client.DIRECT)["handlers"])
    used = []
    for name in ("DIRECT", "PROXIED"):
        opener = getattr(client, name)
        monkeypatch.setattr(
            opener, "open", lambda request, timeout, n=name: used.append(n) or Response(b"{}")
        )
    for url in ("http://localhost:1234/v1", "http://127.0.0.1/v1", "https://api.example.com/v1"):
        assert urllib_transport(Request(url, b"{}"), 5) == Reply(200, b"{}")
    assert used == ["DIRECT", "DIRECT", "PROXIED"]  # fmt: skip


def test_error_answers_are_read_with_their_status_and_location(monkeypatch):
    headers = Message()
    headers["Location"] = "https://other.example/"
    error = HTTPError(URL, 307, "Temporary Redirect", headers, io.BytesIO(b"moved"))
    monkeypatch.setattr(client.PROXIED, "open", raising(error))
    assert urllib_transport(Request(URL), 5) == Reply(307, b"moved", "https://other.example/")


def test_answers_are_capped_in_size(monkeypatch):
    monkeypatch.setattr(client, "MAX_BYTES", 10)
    monkeypatch.setattr(client.PROXIED, "open", lambda request, timeout: Response(b"x\n" * 6))
    with pytest.raises(Failed, match="larger than"):
        urllib_transport(Request(URL), 5)


def test_a_server_that_stalls_inside_http_client_is_given_up_on(monkeypatch):
    released = threading.Event()

    def stall(request, timeout):  # such as endless 100 Continue answers
        released.wait()
        return Response(b"{}")

    monkeypatch.setattr(client.PROXIED, "open", stall)
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            urllib_transport(Request(URL), 0.05)
        assert time.monotonic() - start < 2
    finally:
        released.set()


def test_errors_in_the_request_thread_reach_the_caller(monkeypatch):
    monkeypatch.setattr(client.PROXIED, "open", raising(URLError("refused")))
    with pytest.raises(URLError):
        urllib_transport(Request(URL), 5)


def test_a_slow_stream_hits_the_deadline(monkeypatch):
    clock = iter(range(0, 1000, 4))
    monkeypatch.setattr(client.time, "monotonic", lambda: next(clock))
    body = b"data: {}\n\n" * 10
    monkeypatch.setattr(client.PROXIED, "open", lambda request, timeout: Response(body))
    with pytest.raises(TimeoutError):
        urllib_transport(Request(URL), 10)


# Streams


def test_events_follow_the_sse_rules():
    body = (
        b": keep-alive comment\r\n"
        b"event: message\r\n"
        b'data: {"a":\r\n'
        b"data: 1}\r\n"
        b"\r\n"
        b'data:{"b": 2}\r'
        b"\r"
        b'data: {"c": "\xe2\x80\xa8"}\n'  # U+2028 inside a JSON string is not a line break
        b"\n"
        b"data: [DONE]\n\n"
        b'data: {"after": "done"}\n\n'
    )
    assert events(body) == (['{"a":\n1}', '{"b": 2}', '{"c": " "}'], True)
    assert events(b'data: {"x": 1}') == (['{"x": 1}'], False)  # no blank line before the end


def test_streamed_tool_call_fragments_are_joined_by_index():
    body = sse(
        delta(role="assistant", content=None),
        delta(tool_calls=[{"index": 0, "id": "a", "type": "function", "function": {"name": "get_", "arguments": ""}}]),
        delta(tool_calls=[{"index": 1, "id": "b", "function": {"name": "get_weather", "arguments": '{"ci'}}]),
        delta(tool_calls=[{"index": 0, "function": {"name": "weather", "arguments": '{"city"'}}]),
        delta(tool_calls=[{"index": 0, "id": "", "function": {"arguments": ': "Paris"}'}}]),
        delta(tool_calls=[{"index": 1, "function": {"arguments": 'ty": "Tokyo"}'}}]),
        {"choices": [{"index": 1, "delta": {"content": "other choice"}}]},
        delta("tool_calls"),
        delta(None),
        {"usage": {"total_tokens": 9}},
        {"choices": [], "usage": {"total_tokens": 9}},
    )  # fmt: skip
    assert reassemble(body) == {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "a", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
                        {"id": "b", "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'}},
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }  # fmt: skip


def test_streamed_text_is_joined():
    body = sse(delta(content="It is "), delta(content="17 °C."), delta("stop"))
    found = reassemble(body)["choices"][0]
    assert found == {
        "message": {"content": "It is 17 °C.", "tool_calls": None},
        "finish_reason": "stop",
    }


def test_streamed_arguments_that_are_not_a_string_are_kept_for_the_judgement():
    body = sse(
        delta(
            tool_calls=[
                {"index": 0, "id": "a", "function": {"name": "f", "arguments": {"city": "Paris"}}}
            ]
        )
    )
    made = reassemble(body)["choices"][0]["message"]["tool_calls"][0]
    assert made["function"]["arguments"] == {"city": "Paris"}


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (sse(delta(content="hi"), done=False), "the stream ended without data: [DONE]"),
        (json.dumps(answer("hi")).encode(), 'the answer is not an event stream: "{\\"choices'),
        (b"", 'the answer is not an event stream: ""'),
        (b"data: {not json}\n\ndata: [DONE]\n\n", 'stream event 1 is not JSON: "{not json}"'),
        (b'data: {"choices": []}\n\ndata: [1]\n\ndata: [DONE]\n\n', "stream event 2 is not a JSON object: [1]"),
        (sse({"choices": "x"}), "stream event 1 has choices that are not a list"),
        (sse({"choices": [{"index": 0, "delta": "hi"}]}), "stream event 1 has a delta that is not an object"),
        (sse(delta(tool_calls=[{"id": "a", "function": {"name": "f"}}])), "stream event 1 has a tool call without an index"),
        (sse(delta(tool_calls=[{"index": "0"}])), "stream event 1 has a tool call without an index"),
        (sse(delta(tool_calls=["x"])), "stream event 1 has a tool call without an index"),
        (sse(delta(tool_calls=5)), "stream event 1 has tool_calls that are not a list: 5"),
        (
            sse(
                delta(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "f"}}]),
                delta(tool_calls=[{"index": 0, "id": "call_1", "function": {"arguments": "{}"}}]),
            ),
            'stream event 2 sends tool call 0 another id: "call_1call_1"',
        ),
        (sse(delta(tool_calls=True)), "stream event 1 has tool_calls that are not a list: true"),
        (sse(delta(tool_calls={"index": 0})), "stream event 1 has tool_calls that are not a list"),
        (sse({"error": {"message": "out of memory"}}), 'error in the stream: "out of memory"'),
        (b"data: " + b"[" * 100_000 + b"\n\ndata: [DONE]\n\n", "stream event 1 is not JSON"),
    ],
)  # fmt: skip
def test_broken_streams_fail_with_the_reason(body, reason):
    assert failure(Client(URL, transport=replying(200, body)), {"stream": True}).startswith(reason)
