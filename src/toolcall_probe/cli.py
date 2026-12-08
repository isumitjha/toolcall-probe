"""Run the tool-calling scenarios against an endpoint and print a pass/fail matrix."""

import argparse
import json
import math
import os
import re
import sys
from urllib.parse import urlsplit

from toolcall_probe.client import (
    VERSION,
    Client,
    Failed,
    Fatal,
    Transport,
    endpoint,
    loopback,
    printable,
    redact,
    urllib_transport,
)
from toolcall_probe.scenarios import SCENARIOS, Scenario

KEY_VARIABLE = "TOOLCALL_PROBE_API_KEY"
LIMIT = 200  # characters of a failure reason or error that are printed


def url_argument(value: str) -> str:
    try:
        return endpoint(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(printable(str(exc))) from None


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not 0 < seconds <= 86400:  # a day; far larger values overflow the socket timeout
        raise argparse.ArgumentTypeError("must be a number of seconds from 0 to 86400")
    return seconds


def positive_count(value: str) -> int:
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return int(value)


def api_key(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """The key from the environment, once it is clear it may be sent to the URL."""
    name = args.api_key_env or KEY_VARIABLE
    key = os.environ.get(name, "").strip()
    if not key:
        if args.api_key_env:
            parser.error(f"{name} is not set or empty")
        return ""
    if not (key.isascii() and key.isprintable()):
        parser.error(f"the API key in {name} has characters that cannot be sent in a header")
    parts = urlsplit(args.url)
    if parts.scheme == "http" and not loopback(parts.hostname) and not args.allow_http_key:
        parser.error(
            f"refusing to send the API key in {name} over plain http to {parts.hostname}; "
            "use https, or pass --allow-http-key if the network is trusted"
        )
    return key


def shown(client: Client, text: str) -> str:
    """Text that holds server output, as it may be printed: the API key masked, control
    characters replaced, and cut to LIMIT characters."""
    text = printable(client.mask(text))
    return text if len(text) <= LIMIT else text[: LIMIT - 1] + "…"


def run(client: Client, model: str, scenario: Scenario, repeat: int) -> list[str | None]:
    """Each run's failure reason, or None for a run that passed."""
    results: list[str | None] = []
    for _ in range(repeat):
        try:
            scenario.judge(client.ask({"model": model, **scenario.request}))
        except Failed as exc:
            results.append(shown(client, str(exc)))
        else:
            results.append(None)
    return results


def verdict(passed: int, runs: int) -> str:
    return "pass" if passed == runs else "flaky" if passed else "fail"


def row(name: str, results: list[str | None], width: int) -> str:
    passed, runs = results.count(None), len(results)
    reason = next((result for result in results if result), "")
    return f"{name:<{width}}  {passed}/{runs}  {verdict(passed, runs):<5}  {reason}".rstrip()


def code(text: str) -> str:
    """`text` as a Markdown code span, which GitHub shows as it is: no tags, links or
    @mentions. The fence is longer than any run of backticks in the text."""
    fence = "`" * (max(map(len, re.findall("`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def markdown(url: str, runs: str, records: list[dict]) -> str:
    """The results as a table for an issue, with the first failure of each scenario below."""
    model = code(printable(records[0]["model"])).replace("|", "\\|")  # a pipe would end the cell
    lines = [
        f"toolcall-probe {VERSION} against {code(redact(url))}, {runs} per scenario:",
        "",
        f"| Scenario | {model} |",
        "| --- | --- |",
    ]
    for record in records:
        passed, total = record["passed"], record["runs"]
        lines.append(f"| {record['scenario']} | {passed}/{total} {verdict(passed, total)} |")
    failures = [f"- {r['scenario']}: {code(r['failures'][0])}" for r in records if r["failures"]]
    if failures:
        lines += ["", "First failure of each scenario that did not pass every run:", "", *failures]
    return "\n".join(lines)


def main(argv: list[str] | None = None, transport: Transport = urllib_transport) -> int:
    parser = argparse.ArgumentParser(
        prog="toolcall-probe",
        description="Send tool-calling requests to an OpenAI-compatible endpoint and check "
        "each answer's shape. URL is the API base, such as http://localhost:11434/v1.",
        epilog="Exit status: 0 if every run of every scenario passed, 1 if any failed, 2 on "
        "usage errors, a connection error, or an HTTP 401, 403, 404 or redirect.",
    )
    parser.add_argument("url", metavar="URL", type=url_argument)
    parser.add_argument("--model", required=True, metavar="NAME", help="the model to test")
    parser.add_argument(
        "--repeat",
        type=positive_count,
        default=3,
        metavar="N",
        help="runs per scenario, since answers vary (default: 3)",
    )
    parser.add_argument(
        "--timeout",
        type=positive_seconds,
        default=120.0,
        metavar="SECONDS",
        help="time limit for each request, streamed answers included (default: 120)",
    )
    parser.add_argument(
        "--api-key-env",
        metavar="NAME",
        help=f"environment variable that holds the API key (default: {KEY_VARIABLE})",
    )
    parser.add_argument(
        "--allow-http-key",
        action="store_true",
        help="send the API key over plain http to a host other than this machine",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=[scenario.name for scenario in SCENARIOS],
        metavar="NAME",
        help="run only this scenario; repeat to run several (default: all)",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="print the results as JSON")
    output.add_argument(
        "--markdown",
        action="store_true",
        help="print the results as a Markdown table, for pasting into an issue",
    )
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args(argv)
    client = Client(args.url, api_key(parser, args), args.timeout, transport)
    runs = "1 run" if args.repeat == 1 else f"{args.repeat} runs"
    chosen = [s for s in SCENARIOS if not args.scenario or s.name in args.scenario]
    width = max(len(scenario.name) for scenario in chosen)
    quiet = args.json or args.markdown  # these print everything at the end
    if not quiet:
        print(printable(f"{args.model} at {redact(args.url)}, {runs} per scenario"), flush=True)
    records = []
    for scenario in chosen:
        try:
            results = run(client, args.model, scenario, args.repeat)
        except Fatal as exc:
            print(shown(client, f"toolcall-probe: {scenario.name}: {exc}"), file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            return 130
        records.append(
            {
                "model": args.model,
                "scenario": scenario.name,
                "runs": len(results),
                "passed": results.count(None),
                "failures": [result for result in results if result],
            }
        )
        if not quiet:
            print(row(scenario.name, results, width), flush=True)
    passed = sum(record["passed"] == record["runs"] for record in records)
    if args.json:
        print(json.dumps({"url": redact(args.url), "results": records}, indent=2))
    elif args.markdown:
        print(markdown(args.url, runs, records))
    else:
        print(f"{passed} of {len(records)} scenarios passed every run")
    return 0 if passed == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
