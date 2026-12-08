import json

import pytest

from tests.helpers import answer, correct, delta, server, sse
from toolcall_probe.cli import KEY_VARIABLE, code, main
from toolcall_probe.client import VERSION, Reply
from toolcall_probe.scenarios import SCENARIOS

KEY = "probe-test-key-0123456789"  # not a real credential format
LOCAL = "http://localhost:11434/v1"
NAMES = [scenario.name for scenario in SCENARIOS]


def text_only(payload):
    return answer("Sure! \x1b]0;pwned\x07Here you go.")


def probe(*args, respond=correct, requests=None):
    return main([*args], transport=server(respond, requests))


def test_all_pass(capsys):
    requests = []
    assert probe(LOCAL, "--model", "qwen3:8b", requests=requests) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "qwen3:8b at http://localhost:11434/v1/chat/completions, 3 runs per scenario"
    assert out[1:-1] == [f"{name:<15}  3/3  pass" for name in NAMES]
    assert out[-1] == "10 of 10 scenarios passed every run"
    assert len(requests) == 30
    assert all(json.loads(r.data)["model"] == "qwen3:8b" and t == 120 for r, t in requests)


def test_failures_exit_one_with_the_first_reason(capsys):
    assert probe(LOCAL, "--model", "m", "--repeat", "1", respond=text_only) == 1
    out = capsys.readouterr().out
    assert out.startswith("m at http://localhost:11434/v1/chat/completions, 1 run per scenario\n")
    assert "single-call      0/1  fail   no tool call; answered with text: " in out
    assert "choice-none      1/1  pass\n" in out and "no-call-needed   1/1  pass\n" in out
    assert "2 of 10 scenarios passed every run" in out
    assert "\x1b" not in out and "\x07" not in out


def test_some_runs_failing_is_flaky(capsys):
    count = iter(range(100))

    def sometimes(payload):
        return correct(payload) if next(count) % 3 else answer("I forgot the tool.")

    assert probe(LOCAL, "--model", "m", respond=sometimes) == 1
    assert (
        "single-call      2/3  flaky  no tool call; answered with text: " in capsys.readouterr().out
    )


def test_json_output(capsys):
    assert (
        probe(f"{LOCAL}?tenant=t1", "--model", "m", "--repeat", "2", "--json", respond=text_only)
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["url"] == "http://localhost:11434/v1/chat/completions?…"
    assert [r["scenario"] for r in report["results"]] == NAMES
    first = report["results"][0]
    assert first["model"] == "m" and first["runs"] == 2 and first["passed"] == 0
    assert len(first["failures"]) == 2 and first["failures"][0].startswith("no tool call")
    assert "\x1b" not in first["failures"][0]
    assert report["results"][3] == {
        "model": "m", "scenario": "choice-none", "runs": 2, "passed": 2, "failures": []
    }  # fmt: skip


def test_json_output_when_everything_passes(capsys):
    assert probe(LOCAL, "--model", "m", "--repeat", "1", "--json") == 0
    assert all(r["passed"] == 1 for r in json.loads(capsys.readouterr().out)["results"])


def test_markdown_output(capsys):
    args = (
        "--model",
        "m",
        "--repeat",
        "2",
        "--scenario",
        "single-call",
        "--scenario",
        "choice-none",
    )
    assert probe(f"{LOCAL}?tenant=t1", *args, "--markdown", respond=text_only) == 1
    assert capsys.readouterr().out == (
        f"toolcall-probe {VERSION} against `http://localhost:11434/v1/chat/completions?…`, "
        "2 runs per scenario:\n"
        "\n"
        "| Scenario | `m` |\n"
        "| --- | --- |\n"
        "| single-call | 0/2 fail |\n"
        "| choice-none | 2/2 pass |\n"
        "\n"
        "First failure of each scenario that did not pass every run:\n"
        "\n"
        '- single-call: `no tool call; answered with text: "Sure! \\u001b]0;pwned\\u0007Here you go."`\n'
    )


def test_markdown_when_everything_passes_has_no_failure_list(capsys):
    assert probe(LOCAL, "--model", "m", "--repeat", "1", "--markdown") == 0
    out = capsys.readouterr().out
    assert out.count(" 1/1 pass |") == 10 and "First failure" not in out


def test_markdown_shows_server_text_literally(capsys):
    hostile = "<tool_call>`x` | ``y`` @octocat [link](https://example.com)"
    assert (
        probe(
            LOCAL,
            "--model",
            "a|`b`",
            "--repeat",
            "1",
            "--markdown",
            respond=lambda p: answer(hostile),
        )
        == 1
    )
    out = capsys.readouterr().out
    assert "| Scenario | `` a\\|`b` `` |" in out
    reason = 'no tool call; answered with text: "<tool_call>`x` | ``y`` @octocat [link](https://example.com)"'
    assert f"- single-call: ```{reason}```" in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [("plain", "`plain`"), ("a`b", "``a`b``"), ("``x", "``` ``x ```"), ("x`", "`` x` ``")],
)
def test_code_spans_outlast_backticks_in_the_text(text, expected):
    assert code(text) == expected


def test_markdown_and_json_cannot_be_combined(capsys):
    with pytest.raises(SystemExit) as exc:
        probe(LOCAL, "--model", "m", "--json", "--markdown")
    assert exc.value.code == 2 and "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize(("seconds", "expected"), [("4.5", 4.5), ("86400", 86400)])
def test_options_reach_the_requests(seconds, expected):
    requests = []
    assert (
        probe(LOCAL, "--model", "m", "--repeat", "2", "--timeout", seconds, requests=requests) == 0
    )
    assert len(requests) == 20 and {timeout for _, timeout in requests} == {expected}


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        (["parallel-calls"], ["parallel-calls"]),
        (["json-schema", "single-call"], ["single-call", "json-schema"]),
        (["tool-result", "tool-result"], ["tool-result"]),
    ],
)
def test_scenario_runs_only_the_named_ones_in_table_order(chosen, expected, capsys):
    requests = []
    args = [arg for name in chosen for arg in ("--scenario", name)]
    assert probe(LOCAL, "--model", "m", "--repeat", "2", *args, requests=requests) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out[1:-1]] == expected
    assert out[-1] == f"{len(expected)} of {len(expected)} scenarios passed every run"
    assert len(requests) == 2 * len(expected)


def test_scenario_decides_the_exit_code_and_json(capsys):
    args = ("--model", "m", "--repeat", "1", "--json", "--scenario", "choice-none")
    assert probe(LOCAL, *args, respond=text_only) == 0
    results = json.loads(capsys.readouterr().out)["results"]
    assert [r["scenario"] for r in results] == ["choice-none"]
    assert probe(LOCAL, *args[:-1], "single-call", respond=text_only) == 1


def test_an_unknown_scenario_lists_the_valid_names(capsys):
    requests = []
    with pytest.raises(SystemExit) as exc:
        probe(LOCAL, "--model", "m", "--scenario", "parallel", requests=requests)
    assert exc.value.code == 2 and requests == []
    err = capsys.readouterr().err
    assert "invalid choice" in err and "'parallel'" in err and all(name in err for name in NAMES)


TEXT_ONLY_REASON = 'no tool call; answered with text: "Sure! \\u001b]0;pwned\\u0007Here you go."'


def by_model(payload):
    """Model "a" gets everything right; any other model answers only with text."""
    return correct(payload) if payload["model"] == "a" else text_only(payload)


TWO = ("--repeat", "1", "--scenario", "single-call", "--scenario", "choice-none")


def test_several_models_run_one_after_another_and_are_compared(capsys):
    requests = []
    assert (
        probe(LOCAL, "--model", "a", "--model", "bb", *TWO, respond=by_model, requests=requests)
        == 1
    )
    assert [json.loads(r.data)["model"] for r, _ in requests] == ["a", "a", "bb", "bb"]
    assert capsys.readouterr().out.splitlines() == [
        "a at http://localhost:11434/v1/chat/completions, 1 run per scenario",
        "single-call  1/1  pass",
        "choice-none  1/1  pass",
        "2 of 2 scenarios passed every run",
        "",
        "bb at http://localhost:11434/v1/chat/completions, 1 run per scenario",
        f"single-call  0/1  fail   {TEXT_ONLY_REASON}",
        "choice-none  1/1  pass",
        "1 of 2 scenarios passed every run",
        "",
        "             a         bb",
        "single-call  1/1 pass  0/1 fail",
        "choice-none  1/1 pass  1/1 pass",
    ]


def test_several_models_pass_together(capsys):
    assert probe(LOCAL, "--model", "a", "--model", "b", *TWO) == 0
    assert capsys.readouterr().out.endswith(
        "single-call  1/1 pass  1/1 pass\nchoice-none  1/1 pass  1/1 pass\n"
    )


def test_a_failure_with_any_model_fails_the_run():
    assert probe(LOCAL, "--model", "b", "--model", "a", *TWO, respond=by_model) == 1


def test_a_model_given_twice_runs_once(capsys):
    requests = []
    assert probe(LOCAL, "--model", "a", "--model", "a", *TWO, requests=requests) == 0
    assert len(requests) == 2 and capsys.readouterr().out.count(" at http") == 1


def test_several_models_in_json(capsys):
    assert probe(LOCAL, "--model", "a", "--model", "b", *TWO, "--json", respond=by_model) == 1
    results = json.loads(capsys.readouterr().out)["results"]
    assert [(r["model"], r["scenario"], r["passed"]) for r in results] == [
        ("a", "single-call", 1),
        ("a", "choice-none", 1),
        ("b", "single-call", 0),
        ("b", "choice-none", 1),
    ]


def test_several_models_in_markdown(capsys):
    assert probe(LOCAL, "--model", "a", "--model", "b", *TWO, "--markdown", respond=by_model) == 1
    out = capsys.readouterr().out
    assert "| Scenario | `a` | `b` |\n| --- | --- | --- |\n" in out
    assert "| single-call | 1/1 pass | 0/1 fail |\n| choice-none | 1/1 pass | 1/1 pass |\n" in out
    assert "\n- single-call with `b`: `no tool call; answered with text: " in out


def stops_at(model, scenario):
    def respond(payload):
        if payload["model"] == model and (scenario is None or scenario in str(payload)):
            return Reply(404, b'{"error": "not found"}')
        return correct(payload)

    return respond


def test_json_still_reports_the_models_that_ran_when_a_later_one_is_missing(capsys):
    assert (
        probe(
            LOCAL, "--model", "a", "--model", "typo", *TWO, "--json", respond=stops_at("typo", None)
        )
        == 2
    )
    out, err = capsys.readouterr()
    assert [(r["model"], r["scenario"]) for r in json.loads(out)["results"]] == [
        ("a", "single-call"),
        ("a", "choice-none"),
    ]
    assert err.startswith("toolcall-probe: single-call with typo: HTTP 404")


def test_markdown_marks_scenarios_a_stopped_model_did_not_run(capsys):
    respond = stops_at("b", "'tool_choice': 'none'")
    assert probe(LOCAL, "--model", "a", "--model", "b", *TWO, "--markdown", respond=respond) == 2
    out = capsys.readouterr().out
    assert "| Scenario | `a` | `b` |\n" in out
    assert "| single-call | 1/1 pass | 1/1 pass |\n| choice-none | 1/1 pass | not run |\n" in out


def test_nothing_is_reported_when_the_first_request_stops_the_run(capsys):
    for extra in ("--json", "--markdown"):
        assert probe(LOCAL, "--model", "typo", *TWO, extra, respond=stops_at("typo", None)) == 2
        assert capsys.readouterr().out == ""


def test_a_missing_second_model_stops_the_run_and_is_named(capsys):
    def respond(payload):
        return (
            correct(payload) if payload["model"] == "a" else Reply(404, b'{"error": "not found"}')
        )

    assert probe(LOCAL, "--model", "a", "--model", "missing", *TWO, respond=respond) == 2
    out, err = capsys.readouterr()
    assert "2 of 2 scenarios passed every run" in out
    assert err == (
        "toolcall-probe: single-call with missing: HTTP 404 (check the URL and model name): "
        '"not found"\n'
    )


# API keys


def sent_key(requests):
    return {request.get_header("Authorization") for request, _ in requests}


def test_no_key_by_default():
    requests = []
    assert probe(LOCAL, "--model", "m", "--repeat", "1", requests=requests) == 0
    assert sent_key(requests) == {None}


def test_the_key_comes_from_the_default_variable(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, f"  {KEY}\n")
    requests = []
    assert (
        probe("https://api.example.com/v1", "--model", "m", "--repeat", "1", requests=requests) == 0
    )
    assert sent_key(requests) == {f"Bearer {KEY}"}


def test_api_key_env_picks_another_variable(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, "not-this-one")
    monkeypatch.setenv("OTHER_KEY", KEY)
    requests = []
    args = (
        "https://api.example.com/v1",
        "--model",
        "m",
        "--repeat",
        "1",
        "--api-key-env",
        "OTHER_KEY",
    )
    assert probe(*args, requests=requests) == 0
    assert sent_key(requests) == {f"Bearer {KEY}"}


def test_a_named_variable_that_is_not_set_is_an_error(capsys):
    requests = []
    with pytest.raises(SystemExit) as exc:
        probe(LOCAL, "--model", "m", "--api-key-env", "OTHER_KEY", requests=requests)
    assert exc.value.code == 2 and requests == []
    assert "OTHER_KEY is not set" in capsys.readouterr().err


@pytest.mark.parametrize(
    "url",
    ["http://api.example.com/v1", "http://192.168.1.20:8000/v1", "http://localhost.example.com/v1"],
)
def test_the_key_is_never_sent_over_plain_http_to_another_host(url, monkeypatch, capsys):
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    requests = []
    with pytest.raises(SystemExit) as exc:
        probe(url, "--model", "m", requests=requests)
    assert exc.value.code == 2 and requests == []
    err = capsys.readouterr().err
    assert f"refusing to send the API key in {KEY_VARIABLE} over plain http" in err
    assert KEY not in err


def test_allow_http_key_sends_it_anyway(monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    requests = []
    args = ("http://192.168.1.20:8000/v1", "--model", "m", "--repeat", "1", "--allow-http-key")
    assert probe(*args, requests=requests) == 0
    assert sent_key(requests) == {f"Bearer {KEY}"}


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8080/v1",
        "http://127.0.0.1:1234/v1",
        "http://[::1]:8000/v1",
        "http://0.0.0.0:8000/v1",
    ],
)
def test_plain_http_to_this_machine_is_fine(url, monkeypatch):
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    requests = []
    assert probe(url, "--model", "m", "--repeat", "1", requests=requests) == 0
    assert sent_key(requests) == {f"Bearer {KEY}"}


@pytest.mark.parametrize("bad", [f"{KEY}\r\nX-Injected: 1", f"{KEY}\tx", f"{KEY}é"])
def test_a_key_that_cannot_go_in_a_header_is_refused_without_printing_it(bad, monkeypatch, capsys):
    monkeypatch.setenv(KEY_VARIABLE, bad)
    with pytest.raises(SystemExit) as exc:
        probe(LOCAL, "--model", "m")
    err = capsys.readouterr().err
    assert exc.value.code == 2 and "cannot be sent in a header" in err and KEY not in err


def test_the_key_never_appears_in_the_output(monkeypatch, capsys):
    monkeypatch.setenv(KEY_VARIABLE, KEY)

    def echo(payload):
        return answer(f"Your key is {KEY}") if "2 + 2" not in str(payload) else answer("4")

    for extra in ([], ["--json"]):
        assert probe(LOCAL, "--model", "m", "--repeat", "1", *extra, respond=echo) == 1
        out, err = capsys.readouterr()
        assert KEY not in out + err and "Your key is ***" in out


# Stopping early


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (Reply(404, b'{"error": {"message": "model \\"m\\" not found"}}'), '(check the URL and model name): "model \\"m\\" not found"'),
        (Reply(401, b'{"error": {"message": "Invalid key"}}'), "HTTP 401"),
        (Reply(301, b"", "https://other.example/v1/chat/completions"), "pass the final URL instead: https://other.example/"),
    ],
)  # fmt: skip
def test_wrong_url_key_or_model_exits_two(reply, message, capsys):
    assert probe(LOCAL, "--model", "m", respond=lambda payload: reply) == 2
    out, err = capsys.readouterr()
    assert err.startswith("toolcall-probe: single-call with m: ") and message in err
    assert "scenarios passed" not in out


def test_unreachable_server_exits_two_and_names_the_scenario(capsys):
    from urllib.error import URLError

    calls = iter(range(100))

    def transport(request, timeout):
        if next(calls) >= 4:
            raise URLError(ConnectionRefusedError(61, "Connection refused"))
        return server()(request, timeout)

    assert main([LOCAL, "--model", "m", "--repeat", "2"], transport=transport) == 2
    out, err = capsys.readouterr()
    assert "choice-required  2/2  pass" in out
    assert err == (
        "toolcall-probe: choice-named with m: cannot connect to "
        "http://localhost:11434/v1/chat/completions: [Errno 61] Connection refused\n"
    )


def test_interrupt_exits_130():
    def transport(request, timeout):
        raise KeyboardInterrupt

    assert main([LOCAL, "--model", "m"], transport=transport) == 130


# Usage


@pytest.mark.parametrize(
    "args",
    [
        [LOCAL],
        ["--model", "m"],
        ["file:///etc/passwd", "--model", "m"],
        ["http://user:pw@example.com/v1", "--model", "m"],
        [LOCAL, "--model", "m", "--repeat", "0"],
        [LOCAL, "--model", "m", "--repeat", "-1"],
        [LOCAL, "--model", "m", "--timeout", "0"],
        [LOCAL, "--model", "m", "--timeout", "nan"],
        [LOCAL, "--model", "m", "--timeout", "inf"],
        [LOCAL, "--model", "m", "--timeout", "1e308"],
    ],
)
def test_usage_errors_exit_two_before_any_request(args, capsys):
    requests = []
    with pytest.raises(SystemExit) as exc:
        probe(*args, requests=requests)
    assert exc.value.code == 2 and requests == []
    assert "pw@" not in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0 and capsys.readouterr().out.strip() == VERSION


CONTROLS = "\x9b\u202e\x85"  # json.dumps leaves these alone, unlike ESC
HOSTILE = "\x9b2J\u202egnp.exe\x85"


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_c1_controls_and_bidi_overrides_from_the_server_are_replaced(extra, capsys):
    assert (
        probe(LOCAL, "--model", "m", "--repeat", "1", *extra, respond=lambda p: answer(HOSTILE))
        == 1
    )
    out = capsys.readouterr().out
    assert "?2J?gnp.exe?" in out and not any(char in out for char in CONTROLS)


def test_controls_in_a_fatal_error_are_replaced(capsys):
    message = json.dumps({"error": {"message": HOSTILE}}).encode()
    assert probe(LOCAL, "--model", "m", respond=lambda p: Reply(404, message)) == 2
    err = capsys.readouterr().err
    assert '"?2J?gnp.exe?"' in err and not any(char in err for char in CONTROLS)


def echoes(key):
    """Servers that send the key back: as written, JSON-escaped, split across streamed text,
    and in an error."""
    escaped = key.replace("/", "\\/")
    half = len(key) // 2

    def respond(payload):
        text = str(payload)
        if payload.get("stream"):
            return Reply(
                200, sse(delta(content=f"key {key[:half]}"), delta(content=f"{key[half:]} end"))
            )
        if "2 + 2" in text:
            return Reply(400, f'{{"error": {{"message": "bad key {escaped}"}}}}'.encode())
        if "Introduce" in text:
            return Reply(
                200, f'{{"choices": [{{"message": {{"content": "{escaped}"}}}}]}}'.encode()
            )
        return answer(f"Your key is {key}")

    return respond


@pytest.mark.parametrize("extra", [[], ["--json"], ["--markdown"]])
def test_an_echoed_key_is_masked_in_every_form(extra, monkeypatch, capsys):
    key = "probe/test+key/0123456789"
    monkeypatch.setenv(KEY_VARIABLE, key)
    assert probe(LOCAL, "--model", "m", "--repeat", "1", *extra, respond=echoes(key)) == 1
    out, err = capsys.readouterr()
    assert key not in out + err and key.replace("/", "\\/") not in out + err
    assert out.count("***") >= 4


def test_an_echoed_key_is_masked_in_errors_that_stop_the_run(monkeypatch, capsys):
    monkeypatch.setenv(KEY_VARIABLE, KEY)
    for reply in (
        Reply(401, f'{{"error": "Invalid key {KEY}"}}'.encode()),
        Reply(302, b"", f"https://other.example/{KEY}/v1"),
    ):
        assert probe(LOCAL, "--model", "m", respond=lambda p, r=reply: r) == 2
        err = capsys.readouterr().err
        assert KEY not in err and "***" in err


@pytest.mark.parametrize("extra", [[], ["--json"]])
def test_long_server_text_is_cut(extra, capsys):
    name = "get_weather" * 50
    many = [{"id": f"c{i}", "function": {"name": name, "arguments": "{}"}} for i in range(2000)]
    respond = lambda p: answer("w " * 9999, many)
    assert probe(LOCAL, "--model", "m", "--repeat", "1", *extra, respond=respond) == 1
    out = capsys.readouterr().out
    lines = out.splitlines()[1:-1]
    reasons = json.loads(out)["results"][0]["failures"] if extra else lines
    assert max(map(len, reasons)) <= 230 and all(r.endswith("…") for r in reasons if len(r) > 200)


def test_a_model_name_with_escapes_is_printed_safely(capsys):
    assert probe(LOCAL, "--model", "m\x1b[2J", "--repeat", "1") == 0
    assert capsys.readouterr().out.startswith("m?[2J at ")
