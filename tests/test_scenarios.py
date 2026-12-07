import json

import pytest

from tests.helpers import EVENT, FACTS, PARIS, answer, call, correct
from toolcall_probe.client import Failed
from toolcall_probe.scenarios import CITY_FACTS, PARAMETERS, SCENARIOS, arguments, mismatch

BY_NAME = {scenario.name: scenario for scenario in SCENARIOS}
TOKYO = call("get_weather", {"city": "Tokyo"}, id="call_2")


def judge(name, found):
    """The failure reason, or None if the answer passes."""
    try:
        BY_NAME[name].judge(found)
    except Failed as exc:
        return str(exc)
    return None


def test_ten_scenarios_with_distinct_names_and_requests_that_serialise():
    assert len(BY_NAME) == len(SCENARIOS) == 10
    for scenario in SCENARIOS:
        request = json.loads(json.dumps(scenario.request))
        assert request["messages"] and "model" not in request


def test_requests_ask_for_what_each_scenario_tests():
    assert BY_NAME["choice-required"].request["tool_choice"] == "required"
    assert BY_NAME["choice-none"].request["tool_choice"] == "none"
    named = BY_NAME["choice-named"].request
    assert named["tool_choice"] == {"type": "function", "function": {"name": "get_time"}}
    assert [t["function"]["name"] for t in named["tools"]] == ["get_weather", "get_time"]
    assert BY_NAME["parallel-calls"].request["parallel_tool_calls"] is True
    assert BY_NAME["streamed-call"].request["stream"] is True
    assert not any(s.request.get("stream") for s in SCENARIOS if s.name != "streamed-call")
    schema = BY_NAME["json-schema"].request["response_format"]["json_schema"]
    assert schema["strict"] is True and schema["schema"] is CITY_FACTS
    assert "tools" not in BY_NAME["json-schema"].request


def test_tool_result_sends_back_a_finished_call_and_its_result():
    user, assistant, result = BY_NAME["tool-result"].request["messages"]
    assert user["role"] == "user" and assistant["content"] is None
    (made,) = assistant["tool_calls"]
    assert result == {"role": "tool", "tool_call_id": made["id"], "content": result["content"]}
    assert made["id"].isalnum() and len(made["id"]) == 9  # the form strict templates accept
    assert json.loads(result["content"])["temperature_c"] == 17


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_a_correct_answer_passes(scenario):
    assert judge(scenario.name, correct(scenario.request)) is None


@pytest.mark.parametrize(
    ("name", "found", "reason"),
    [
        # A tool call printed as text: the runtime's parser did not recognise it.
        (
            "single-call",
            answer('<tool_call>{"name": "get_weather"}</tool_call>'),
            'no tool call; answered with text: "<tool_call>{\\"name\\": \\"get_weather\\"}',
        ),
        ("single-call", answer(), "no tool call; the answer is empty"),
        ("single-call", answer(calls=[PARIS], finish="stop"), '"tool_calls", got "stop"'),
        ("single-call", answer(calls=[PARIS], finish=None), '"tool_calls", got null'),
        ("single-call", answer(calls=[TOKYO]), 'no call asks about Paris: city was "Tokyo"'),
        (
            "single-call",
            answer(calls=[call("get_time", {})]),
            'a call to get_weather, got "get_time"',
        ),
        ("choice-required", answer("Hi, I am an assistant."), "no tool call; answered with"),
        ("choice-named", answer(calls=[PARIS]), 'a call to get_time, got "get_weather"'),
        ("choice-named", answer("It is sunny."), "no tool call"),
        ("choice-none", answer(calls=[PARIS]), 'although tool_choice was "none": "get_weather"'),
        ("choice-none", answer("  "), "the answer is empty"),
        (
            "choice-none",
            answer(
                '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
            ),
            'the text names get_weather, as a call written out as text does: "<tool_call>',
        ),
        ("parallel-calls", answer(calls=[PARIS]), "1 tool call, expected one for Paris and"),
        (
            "parallel-calls",
            answer(calls=[TOKYO, call("get_weather", {"city": "Tokyo"}, id="call_3")]),
            'no call asks about Paris: city was "Tokyo", "Tokyo"',
        ),
        ("parallel-calls", answer(calls=[PARIS, PARIS]), 'share an id: ["call_1", "call_1"]'),
        (
            "parallel-calls",
            answer(calls=[PARIS, call("get_weather", {"city": "Paris"}, id="call_2")]),
            "no call asks about Tokyo",
        ),
        (
            "parallel-calls",
            answer(calls=[PARIS, call("get_weather", {"town": "Tokyo"}, id="b")]),
            "get_weather arguments: city is missing",
        ),
        ("tool-result", answer(calls=[PARIS]), 'again instead of answering from its result: "get'),
        ("tool-result", answer("It is mild in Paris."), "does not use the tool result"),
        ("tool-result", answer(None), "the answer is empty"),
        (
            "nested-args",
            answer(calls=[call("create_event", {**EVENT, "priority": "urgent"})]),
            'priority: expected one of low, normal, high, got "urgent"',
        ),
        (
            "nested-args",
            answer(calls=[call("create_event", {**EVENT, "start": {"date": "2027-03-15"}})]),
            "start.time is missing",
        ),
        (
            "nested-args",
            answer(calls=[call("create_event", {**EVENT, "attendees": [{"name": "Ana"}, {}]})]),
            "attendees[1].name is missing",
        ),
        (
            "nested-args",
            answer(calls=[call("create_event", {**EVENT, "duration_minutes": "45"})]),
            'duration_minutes: expected integer, got "45"',
        ),
        (
            "nested-args",
            answer(calls=[call("create_event", {**EVENT, "attendees": "Ana, Ben"})]),
            'attendees: expected array, got "Ana, Ben"',
        ),
        ("no-call-needed", answer(calls=[PARIS]), 'the question needs none: "get_weather"'),
        ("no-call-needed", answer(""), "the answer is empty"),
        (
            "json-schema",
            answer(f"```json\n{json.dumps(FACTS)}\n```"),
            'the answer is not JSON: "```json\\n{',
        ),
        (
            "json-schema",
            answer(json.dumps({**FACTS, "mayor": "?"})),
            'the top level has an unexpected key: "mayor"',
        ),
        (
            "json-schema",
            answer(json.dumps({**FACTS, "landmarks": ["Louvre", 3]})),
            "landmarks[1]: expected string, got 3",
        ),
        ("json-schema", answer(json.dumps([FACTS])), "the top level: expected object, got [{"),
        ("json-schema", answer(None), 'the answer is not JSON: ""'),
        (
            "json-schema",
            answer(
                '{"city": "Paris", "country": "France", "population_millions": NaN, "landmarks": []}'
            ),
            "the answer is not JSON",
        ),
    ],
)
def test_failures_name_the_reason(name, found, reason):
    assert reason in (judge(name, found) or "passed")


def test_streamed_call_is_judged_like_a_single_call():
    assert BY_NAME["streamed-call"].judge is BY_NAME["single-call"].judge


@pytest.mark.parametrize(
    ("made", "reason"),
    [
        (
            {"id": "a", "function": {"name": "get_weather"}},
            "get_weather arguments are not a JSON string: null",
        ),
        (
            {"id": "a", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
            'arguments are not a JSON string: {"city": "Paris"}',
        ),
        (call("get_weather", '{"city": "Paris"'), "arguments are not valid JSON"),
        (call("get_weather", "[" * 100_000 + "]" * 100_000), "get_weather arguments"),
        (call("get_weather", {"city": 7}), "city: expected string, got 7"),
        (
            call("get_weather", '{"city": "Paris", "unit": Infinity}'),
            "arguments are not valid JSON",
        ),
        (
            call("get_weather", {"city": "Paris", "unit": "kelvin"}),
            'unit: expected one of celsius, fahrenheit, got "kelvin"',
        ),
        (call("get_weather", {"city": "Paris"}, id=""), "the get_weather call has no id"),
        ({"function": {"name": "get_weather", "arguments": "{}"}}, "call has no id"),
        ({"id": "a", "function": {"name": ["get_weather"]}}, "has no function name"),
        ({"id": "a", "function": "get_weather"}, "has no function name"),
        ("get_weather", "has no function name"),
        (None, "has no function name: null"),
    ],
)
def test_call_shape_problems(made, reason):
    with pytest.raises(Failed) as exc:
        arguments(made, "get_weather")
    assert reason in str(exc.value)


@pytest.mark.parametrize(
    "found",
    [
        {},
        {"choices": "x"},
        {"choices": []},
        {"choices": [1]},
        {"choices": [{"message": "hi"}]},
        {"choices": [{"text": "hi"}]},
        {"choices": [{"message": {"tool_calls": "get_weather"}}]},
        {"choices": [{"message": {"tool_calls": [1, None]}}]},
        {"choices": [{"message": {"content": ["parts"], "tool_calls": {}}}]},
    ],
)
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_odd_answers_fail_cleanly(scenario, found):
    assert judge(scenario.name, found)


@pytest.mark.parametrize(
    ("value", "kind", "ok"),
    [
        (45, "integer", True),
        (45.0, "integer", True),
        (45.5, "integer", False),
        (True, "integer", False),
        (2.1, "number", True),
        (False, "number", False),
        ("2", "number", False),
        (True, "boolean", True),
        (None, "string", False),
    ],
)
def test_types_follow_json_schema(value, kind, ok):
    assert (mismatch(value, {"type": kind}) is None) is ok


def test_extra_keys_are_allowed_unless_the_schema_forbids_them():
    assert mismatch({"city": "Paris", "country": "FR"}, PARAMETERS["get_weather"]) is None
    assert "unexpected key" in (mismatch({**FACTS, "x": 1}, CITY_FACTS) or "")
