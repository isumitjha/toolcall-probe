# Changelog

Notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0]

### Added

- `--scenario NAME` runs only the named scenarios; repeat it to run several. An unknown name exits 2 and lists the valid ones.
- `--markdown` prints the results as a Markdown table, with the first failure of each scenario below it, for pasting into an issue. Server text is shown in code spans, so it cannot add markup, links or mentions.
- `--model` can be repeated to compare several models in one run. They run one after another, and the text output ends with a table that has a column per model; the JSON and Markdown output cover every model. Errors that stop a run name the model, and `--json` and `--markdown` still print the results collected before the error.

## [0.1.0]

### Added

- `toolcall-probe URL --model NAME` sends ten tool-calling scenarios to an OpenAI-compatible chat completions endpoint and prints a row per scenario with its pass rate: a single call, `tool_choice` set to `"required"`, a named function and `"none"`, parallel calls, a streamed call, a tool result sent back, nested and enum arguments, a question that needs no tool, and `response_format` with a JSON schema.
- Every answer is judged by fixed rules on its shape: tool call ids and names, arguments as a JSON string that matches the tool's schema, `finish_reason`, and streamed fragments joined by index. No model grades the answers.
- `--repeat` (default 3) runs each scenario several times; rows show `pass`, `flaky` or `fail`. `--json` prints every result as JSON. Exit code 0 when every run passed, 1 when any failed, 2 on usage or connection errors and on HTTP 401, 403, 404 or a redirect.
- The API key is read only from an environment variable (`TOOLCALL_PROBE_API_KEY`, or the one named with `--api-key-env`), never printed, masked if a server echoes it, and not sent over plain http to another machine unless `--allow-http-key` is given. Redirects are not followed.
- URLs are shown without credentials or query strings, server text in the output has control characters replaced and each reason is cut to 200 characters, and every request has a total time limit (`--timeout`, default 120 seconds) and an 8 MiB size limit.
