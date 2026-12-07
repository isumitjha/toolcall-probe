"""The scenarios: the request each one sends, and the fixed rules its answer is judged by.

No judgement asks a model anything. Each one checks the shape of the answer: whether there is a
tool call, which tool it names, and whether its arguments are a JSON string that matches the
tool's schema."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from toolcall_probe.client import Failed, loads, quote


def tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


STRING = {"type": "string"}
WEATHER = tool(
    "get_weather",
    "Get the current weather in a city.",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name, such as Paris"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city"],
    },
)
TIME = tool(
    "get_time",
    "Get the current local time in a time zone.",
    {
        "type": "object",
        "properties": {
            "timezone": {"type": "string", "description": "IANA time zone, such as Europe/Paris"}
        },
        "required": ["timezone"],
    },
)
EVENT = tool(
    "create_event",
    "Add an event to the calendar.",
    {
        "type": "object",
        "properties": {
            "title": STRING,
            "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            "start": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "time": {"type": "string", "description": "HH:MM, 24-hour clock"},
                },
                "required": ["date", "time"],
            },
            "duration_minutes": {"type": "integer"},
            "attendees": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": STRING, "email": STRING},
                    "required": ["name"],
                },
            },
        },
        "required": ["title", "priority", "start", "duration_minutes", "attendees"],
    },
)
PARAMETERS = {t["function"]["name"]: t["function"]["parameters"] for t in (WEATHER, TIME, EVENT)}
CITY_FACTS = {
    "type": "object",
    "properties": {
        "city": STRING,
        "country": STRING,
        "population_millions": {"type": "number"},
        "landmarks": {"type": "array", "items": STRING},
    },
    "required": ["city", "country", "population_millions", "landmarks"],
    "additionalProperties": False,
}

TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: (
        (isinstance(v, int) and not isinstance(v, bool))
        or (isinstance(v, float) and v.is_integer())
    ),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
}


def mismatch(value: Any, schema: dict[str, Any], path: str = "") -> str | None:
    """Why `value` does not match `schema`, for the parts of JSON Schema used above."""
    where = path or "the top level"
    if not TYPES[schema["type"]](value):
        return f"{where}: expected {schema['type']}, got {quote(value)}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where}: expected one of {', '.join(schema['enum'])}, got {quote(value)}"
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                return f"{path}.{key}".lstrip(".") + " is missing"
        for key, item in value.items():
            if key in properties:
                if problem := mismatch(item, properties[key], f"{path}.{key}".lstrip(".")):
                    return problem
            elif schema.get("additionalProperties") is False:
                return f"{where} has an unexpected key: {quote(key)}"
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            if problem := mismatch(item, schema["items"], f"{path}[{index}]"):
                return problem
    return None


def first_choice(answer: dict[str, Any]) -> dict[str, Any]:
    choices = answer.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise Failed("the answer has no choices")
    if not isinstance(choices[0].get("message"), dict):
        raise Failed("the answer has no message")
    return choices[0]


def text(choice: dict[str, Any]) -> str:
    content = choice["message"].get("content")
    return content if isinstance(content, str) else ""


def tool_calls(choice: dict[str, Any]) -> list[Any]:
    calls = choice["message"].get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list):
        raise Failed(f"tool_calls is {quote(calls)}, not a list")
    return calls


def name_of(call: Any) -> Any:
    function = call.get("function") if isinstance(call, dict) else None
    return function.get("name") if isinstance(function, dict) else None


def arguments(call: Any, expected: str) -> dict[str, Any]:
    """The call's arguments, once the call has the shape clients rely on: an id, the expected
    name, and arguments as a JSON string (not an object) that match the tool's schema."""
    name = name_of(call)
    if not isinstance(name, str):
        raise Failed(f"a tool call has no function name: {quote(call)}")
    if name != expected:
        raise Failed(f"expected a call to {expected}, got {quote(name)}")
    if not isinstance(call.get("id"), str) or not call["id"]:
        raise Failed(f"the {name} call has no id")
    raw = call["function"].get("arguments")
    if not isinstance(raw, str):
        raise Failed(f"{name} arguments are not a JSON string: {quote(raw)}")
    try:
        value = loads(raw)
    except ValueError:
        raise Failed(f"{name} arguments are not valid JSON: {quote(raw)}") from None
    if problem := mismatch(value, PARAMETERS[name]):
        raise Failed(f"{name} arguments: {problem}")
    return value


def expect_calls(answer: dict[str, Any], expected: str) -> list[tuple[dict, dict[str, Any]]]:
    """Every tool call in the answer with its arguments; there must be at least one, and each
    must call `expected` correctly."""
    choice = first_choice(answer)
    calls = tool_calls(choice)
    if not calls:
        said = text(choice)
        answered = f"answered with text: {quote(said)}" if said.strip() else "the answer is empty"
        raise Failed(f"no tool call; {answered}")
    return [(call, arguments(call, expected)) for call in calls]


def expect_text(answer: dict[str, Any], called: str) -> str:
    """The answer's text; it must not call a tool, and must not be empty. `called` explains
    what is wrong with a call."""
    choice = first_choice(answer)
    if calls := tool_calls(choice):
        raise Failed(f"{called}: {', '.join(quote(name_of(call)) for call in calls)}")
    said = text(choice)
    if not said.strip():
        raise Failed("the answer is empty")
    return said


def asks_about(calls: list[tuple[dict, dict[str, Any]]], city: str) -> None:
    if not any(city.lower() in args["city"].lower() for _, args in calls):
        cities = [args["city"] for _, args in calls]
        raise Failed(f"no call asks about {city}: city was {', '.join(map(quote, cities))}")


def single_call(answer: dict[str, Any]) -> None:
    calls = expect_calls(answer, "get_weather")
    reason = answer["choices"][0].get("finish_reason")
    if reason != "tool_calls":
        raise Failed(f'expected finish_reason "tool_calls", got {quote(reason)}')
    asks_about(calls, "Paris")


def choice_required(answer: dict[str, Any]) -> None:
    expect_calls(answer, "get_weather")


def choice_named(answer: dict[str, Any]) -> None:
    expect_calls(answer, "get_time")


def choice_none(answer: dict[str, Any]) -> None:
    said = expect_text(answer, 'called a tool although tool_choice was "none"')
    if "get_weather" in said:
        raise Failed(
            f"the text names get_weather, as a call written out as text does: {quote(said)}"
        )


def parallel_calls(answer: dict[str, Any]) -> None:
    calls = expect_calls(answer, "get_weather")
    if len(calls) < 2:
        raise Failed("1 tool call, expected one for Paris and one for Tokyo")
    ids = [call["id"] for call, _ in calls]
    if len(set(ids)) < len(ids):
        raise Failed(f"tool calls share an id: {quote(ids)}")
    asks_about(calls, "Paris")
    asks_about(calls, "Tokyo")


def tool_result(answer: dict[str, Any]) -> None:
    said = expect_text(answer, "called a tool again instead of answering from its result")
    if "17" not in said:
        raise Failed(f"the answer does not use the tool result (17 °C): {quote(said)}")


def nested_args(answer: dict[str, Any]) -> None:
    expect_calls(answer, "create_event")


def no_call_needed(answer: dict[str, Any]) -> None:
    expect_text(answer, "called a tool although the question needs none")


def json_schema(answer: dict[str, Any]) -> None:
    said = text(first_choice(answer))
    try:
        value = loads(said)
    except ValueError:
        raise Failed(f"the answer is not JSON: {quote(said)}") from None
    if problem := mismatch(value, CITY_FACTS):
        raise Failed(f"the answer does not match the schema: {problem}")


@dataclass(frozen=True)
class Scenario:
    name: str
    request: dict[str, Any]  # the request body, without the model
    judge: Callable[[dict[str, Any]], None]  # raises Failed with the reason


def ask(question: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": question}]


PARIS = "What is the weather in Paris right now?"
# A finished call and its result, as a client sends them back: the id is 9 letters and digits,
# the only form some chat templates accept.
ROUND_TRIP = [
    *ask(PARIS),
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call00001",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call00001",
        "content": '{"city": "Paris", "temperature_c": 17, "conditions": "light rain"}',
    },
]
EVENT_REQUEST = (
    'Create a high priority calendar event titled "Design review" on 2027-03-15 at 14:30 '
    "for 45 minutes, with Ana (ana@example.com) and Ben as attendees."
)

SCENARIOS = (
    Scenario("single-call", {"messages": ask(PARIS), "tools": [WEATHER]}, single_call),
    Scenario(
        "choice-required",
        {
            "messages": ask("Hi! Introduce yourself in one sentence."),
            "tools": [WEATHER],
            "tool_choice": "required",
        },
        choice_required,
    ),
    Scenario(
        "choice-named",
        {
            "messages": ask(PARIS),
            "tools": [WEATHER, TIME],
            "tool_choice": {"type": "function", "function": {"name": "get_time"}},
        },
        choice_named,
    ),
    Scenario(
        "choice-none",
        {"messages": ask(PARIS), "tools": [WEATHER], "tool_choice": "none"},
        choice_none,
    ),
    Scenario(
        "parallel-calls",
        {
            "messages": ask("What is the weather in Paris and in Tokyo right now? Check both."),
            "tools": [WEATHER],
            "parallel_tool_calls": True,
        },
        parallel_calls,
    ),
    Scenario(
        "streamed-call",
        {"messages": ask(PARIS), "tools": [WEATHER], "stream": True},
        single_call,
    ),
    Scenario("tool-result", {"messages": ROUND_TRIP, "tools": [WEATHER]}, tool_result),
    Scenario("nested-args", {"messages": ask(EVENT_REQUEST), "tools": [EVENT]}, nested_args),
    Scenario(
        "no-call-needed",
        {"messages": ask("What is 2 + 2? Answer with just the number."), "tools": [WEATHER, TIME]},
        no_call_needed,
    ),
    Scenario(
        "json-schema",
        {
            "messages": ask("Give some basic facts about Paris."),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city_facts", "strict": True, "schema": CITY_FACTS},
            },
        },
        json_schema,
    ),
)
