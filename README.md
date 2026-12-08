# toolcall-probe

[![CI](https://github.com/isumitjha/toolcall-probe/actions/workflows/ci.yml/badge.svg)](https://github.com/isumitjha/toolcall-probe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Ollama, llama.cpp's server, vLLM and LM Studio all offer an OpenAI-compatible API, but whether tool calling works depends on the runtime's tool-call parser, the model's chat template and the server's flags. A combination can accept `tools` and still return the call as plain text, ignore `tool_choice`, drop parallel calls or send streamed arguments that do not add up to valid JSON. Agents built on it then fail in ways that are hard to trace back. For example, [ollama/ollama#14493](https://github.com/ollama/ollama/issues/14493) reports tool calling with Qwen 3.5 as "completely non-functional".

`toolcall-probe` sends ten tool-calling requests to one URL and model, checks each answer against fixed rules about its shape, and prints which ones work. Each request is repeated, because models do not answer the same way every time. It uses only the Python standard library.

## Install

Requires Python 3.13+.

```sh
uv tool install git+https://github.com/isumitjha/toolcall-probe
```

## Usage

Give it the API base URL, the same value an OpenAI SDK takes as `base_url`, and the model name:

```console
$ toolcall-probe http://localhost:11434/v1 --model example-model
example-model at http://localhost:11434/v1/chat/completions, 3 runs per scenario
single-call      3/3  pass
choice-required  0/3  fail   no tool call; answered with text: "Hi! I'm a helpful assistant that can look up the weather for you."
choice-named     0/3  fail   expected a call to get_time, got "get_weather"
choice-none      0/3  fail   called a tool although tool_choice was "none": "get_weather"
parallel-calls   2/3  flaky  1 tool call, expected one for Paris and one for Tokyo
streamed-call    3/3  pass
tool-result      3/3  pass
nested-args      3/3  pass
no-call-needed   3/3  pass
json-schema      3/3  pass
6 of 10 scenarios passed every run
```

This server ignores `tool_choice`, and in one of three runs the model made only one of the two parallel calls. A row shows how many runs passed: `pass` when all did, `flaky` when some did, `fail` when none did, with the reason for the first failed run. Rows print as each scenario finishes.

`--scenario` runs only the scenarios you name, which saves time while you try a fix for one of them, such as a new chat template or server flag:

```console
$ toolcall-probe http://localhost:11434/v1 --model example-model --scenario parallel-calls --repeat 10
example-model at http://localhost:11434/v1/chat/completions, 10 runs per scenario
parallel-calls  10/10  pass
1 of 1 scenarios passed every run
```

Give `--model` more than once to compare models on the same server. They run one after another, so a runtime that keeps one model in memory loads each of them once, and a table with a column per model follows their results. If an error stops the run, such as a 404 for a model that is not installed, the exit code is 2, and `--json` and `--markdown` still print the results collected until then:

```console
$ toolcall-probe http://localhost:11434/v1 --model model-a --model model-b
model-a at http://localhost:11434/v1/chat/completions, 3 runs per scenario
...
7 of 10 scenarios passed every run

model-b at http://localhost:11434/v1/chat/completions, 3 runs per scenario
...
9 of 10 scenarios passed every run

                 model-a   model-b
single-call      3/3 pass  3/3 pass
choice-required  0/3 fail  3/3 pass
choice-named     0/3 fail  3/3 pass
choice-none      0/3 fail  3/3 pass
parallel-calls   3/3 pass  3/3 pass
streamed-call    3/3 pass  3/3 pass
tool-result      3/3 pass  3/3 pass
nested-args      3/3 pass  3/3 pass
no-call-needed   3/3 pass  3/3 pass
json-schema      3/3 pass  0/3 fail
```

| Runtime | Default URL | Notes |
| ------- | ----------- | ----- |
| Ollama | `http://localhost:11434/v1` | |
| llama.cpp (`llama-server`) | `http://localhost:8080/v1` | Start it with `--jinja`, or it does not parse tool calls |
| vLLM | `http://localhost:8000/v1` | Start it with `--enable-auto-tool-choice` and a `--tool-call-parser` for the model |
| LM Studio | `http://localhost:1234/v1` | |
| Hosted APIs | The provider's base URL, such as `https://api.openai.com/v1` | Set the API key first (see below) |

A URL that already ends in `/chat/completions` is used as it is.

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--model NAME` | required | The model to test; repeat the option to compare several |
| `--repeat N` | 3 | Runs per scenario |
| `--scenario NAME` | all | Run only this scenario; repeat the option to run several. They run in the order of the [table below](#scenarios) |
| `--timeout SECONDS` | 120 | Time limit for each request, a streamed answer included. Raise it for slow hardware or a model that still has to load |
| `--api-key-env NAME` | `TOOLCALL_PROBE_API_KEY` | Environment variable that holds the API key |
| `--allow-http-key` | off | Send the API key over plain `http` to a host other than this machine |
| `--json` | off | Print the results as JSON once every scenario has run |
| `--markdown` | off | Print the results as a Markdown table once every scenario has run, for pasting into an issue |

| Exit code | Meaning |
| --------- | ------- |
| 0 | Every run of every scenario passed |
| 1 | At least one run failed |
| 2 | Invalid options, the server could not be reached, or it answered 401, 403, 404 or a redirect, which mean a wrong key, URL or model name |
| 130 | Interrupted with Ctrl-C |

## Scenarios

| Scenario | Request | Passes when |
| -------- | ------- | ----------- |
| `single-call` | "What is the weather in Paris right now?" with a `get_weather` tool | Every call is a valid `get_weather` call (see below), one asks about Paris, and `finish_reason` is `"tool_calls"` |
| `choice-required` | A greeting that needs no tool, with `tool_choice: "required"` | There is a valid call anyway |
| `choice-named` | The weather question with `get_weather` and `get_time`, and `tool_choice` naming `get_time` | Every call is a valid `get_time` call |
| `choice-none` | The weather question with `tool_choice: "none"` | No tool call, and the answer has text that does not name `get_weather`, as a call written out as text would |
| `parallel-calls` | The weather in Paris and in Tokyo, with `parallel_tool_calls: true` | At least two valid calls with different ids, one for each city |
| `streamed-call` | `single-call` with `stream: true` | The event stream parses and ends with `data: [DONE]`, and the call put together from its fragments passes the `single-call` rules |
| `tool-result` | A finished `get_weather` call sent back with its result, 17 °C | A text answer that mentions 17, and no new call |
| `nested-args` | A calendar event: a nested object, an enum, an integer and an array of objects | A valid `create_event` call |
| `no-call-needed` | "What is 2 + 2?" with two tools offered | No tool call, and the answer has text |
| `json-schema` | `response_format` with a strict `json_schema`, and no tools | The text is JSON, with no code fence around it, that matches the schema |

A valid call has a non-empty `id`, the expected function name, and `arguments` that are a JSON string (not an object) whose value matches the tool's schema: required keys, types, enum values, nested objects and arrays. Clients rely on all of these to run the call and send back its result.

Every rule is a fixed check on the answer's shape or text; no model grades another model's answer. Streamed fragments are joined by their `index`, the way the OpenAI SDK does it; a fragment that sends a call's `id` again fails, because the SDK would join both into one id. JSON must be strict: `NaN` and `Infinity` fail, as other JSON parsers reject them. Only the first choice of an answer is judged.

## JSON output

```console
$ toolcall-probe http://localhost:11434/v1 --model example-model --json
{
  "url": "http://localhost:11434/v1/chat/completions",
  "results": [
    {
      "model": "example-model",
      "scenario": "single-call",
      "runs": 3,
      "passed": 3,
      "failures": []
    },
    {
      "model": "example-model",
      "scenario": "choice-required",
      "runs": 3,
      "passed": 0,
      "failures": [
        "no tool call; answered with text: \"Hi! I'm a helpful assistant that can look up the weather for you.\"",
        ...
```

There is one entry per model and scenario, with the models in the order given and the scenarios in the order of the table above, and `failures` holds the reason for each failed run. URLs and reasons are cleaned the same way as in the text output.

```sh
toolcall-probe http://localhost:8080/v1 --model any --json | jq -r '.results[] | select(.passed < .runs) | .scenario'
```

## Markdown output

`--markdown` prints the results ready to paste into an issue on the runtime's or the model's tracker. Like `--json`, it prints once every scenario has run, and the exit codes are the same:

````markdown
toolcall-probe 0.1.0 against `http://localhost:11434/v1/chat/completions`, 3 runs per scenario:

| Scenario | `example-model` |
| --- | --- |
| single-call | 3/3 pass |
| choice-required | 0/3 fail |
| choice-named | 0/3 fail |
| choice-none | 0/3 fail |
| parallel-calls | 2/3 flaky |
| streamed-call | 3/3 pass |
| tool-result | 3/3 pass |
| nested-args | 3/3 pass |
| no-call-needed | 3/3 pass |
| json-schema | 3/3 pass |

First failure of each scenario that did not pass every run:

- choice-required: `no tool call; answered with text: "Hi! I'm a helpful assistant that can look up the weather for you."`
- choice-named: `expected a call to get_time, got "get_weather"`
- choice-none: `called a tool although tool_choice was "none": "get_weather"`
- parallel-calls: `1 tool call, expected one for Paris and one for Tokyo`
````

With several models, the table has a column per model and each failure names its model. Model names and failure reasons are shown in code spans, so tags, `|` and `@` mentions from the server appear as plain text on GitHub. The URL keeps its host name and hides only the query string, so check it before you post.

## API keys

Local runtimes need no key. For a server that does, put the key in an environment variable:

```sh
export TOOLCALL_PROBE_API_KEY=...
toolcall-probe https://api.example.com/v1 --model some-model
```

- **Only from the environment.** There is no option that takes the key itself, so it does not end up in shell history or process lists. `--api-key-env NAME` reads another variable, such as one you already have for that provider; naming a variable that is not set is an error.
- **Its own variable by default.** `OPENAI_API_KEY` is only read if you ask for it with `--api-key-env OPENAI_API_KEY`, so a key meant for one provider is not sent to another server by accident.
- **Never printed.** The key is only sent in the `Authorization: Bearer` header. If a server sends it back, even escaped as JSON or split across a streamed answer, the output shows `***` in its place. Values shorter than 8 characters, such as `ollama` or `EMPTY`, are placeholders rather than secrets and are left as they are.
- **Not over plain http to another machine.** With a key, an `http://` URL is refused unless the host is `localhost`, `127.0.0.0/8`, `::1` or `0.0.0.0`. `--allow-http-key` allows it, for a server on a network you trust.
- **No redirects.** A redirect would send the key wherever it points, so none are followed. The run stops and names the target, without its query string.

## Safe by default

- **Only the URL you give is contacted.** A proxy from `HTTPS_PROXY`/`HTTP_PROXY`, or from the system's proxy settings when those are not set, is used for other machines; this machine is always reached directly.
- **Server text cannot take over the terminal.** Everything from the server that ends up in the output has control characters, escape sequences and bidirectional overrides replaced, and each failure reason or error is cut to 200 characters, in `--json` output too.
- **URLs are shown redacted.** URLs with credentials are refused, fragments are dropped, and query strings are shown as `?…`.
- **Bounded.** Each request, a streamed answer included, is given up after `--timeout` seconds however the server sends it, and an answer may be at most 8 MiB.
- **Plain `http` and `https` only.** `file://`, `ftp://` and other schemes are rejected.

## Limits

- **A sample, not a guarantee.** Three runs show whether a scenario works reliably, not that it always will. Raise `--repeat` for more confidence.
- **One combination.** Results hold for this runtime version, model, chat template and server flags; a change to any of them can change the results.
- **Chat completions only.** The OpenAI Responses API and native APIs such as Ollama's `/api/chat` are not tested.
- **Server defaults.** Requests set no `temperature` or `max_tokens`, so the server's defaults apply.
- **Hosted rate limits.** An HTTP 429 answer counts as a failed run.

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest
```

Tests pass a stand-in transport to the client instead of opening connections, so they need no network or server. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
