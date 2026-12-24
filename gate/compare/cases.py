"""Generates the cases of the comparison from the scenarios of tck/wire. README.md says how."""

import base64
import copy
import itertools
import json
import random
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

FIELDS = {"id", "description", "mode", "profile", "credential", "request", "exchanges", "expected"}
RESPONSE_FIELDS = {"status", "headers", "body_json", "body_text", "body_base64", "stream_chunks"}
PROFILE_FIELDS = {
    *("id", "kind", "base_url_suffix", "api_version", "deployment", "reasoning_field"),
}

# What a value in a request or a response can be replaced with.
VALUES: list[Any] = [
    *(None, True, False, 0, -1, 1, 7, 64, 0.5, 1.5, 3000000000, "", "zzz", " ", " a ", "5"),
    *([], {}, [None], ["x"], {"type": "zzz"}, {"text": "q"}, {"kind": "text", "text": "q"}),
    *("auto", "none", "high", "stop", "error", "text", "user", "assistant", "image/png"),
    "\u00e6\u0001/\u2028\U0001f600",
]
KEYS = ["error", "type", "status", "code", "usage", "content", "zzz"]
STATUSES = [200, 201, 400, 401, 402, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504, 529]
DELAY_HEADERS = ["retry-after", "retry-after-ms"]
DELAYS = ["0", "1", "7", "-1", "1.5", "007", " 3 ", "60", "61", "abc", "", "1e2", "+5", "5;q=1"]
DELAYS += ["86400", "Wed, 21 Oct 2015 07:28:00 GMT"]
CONTENT_TYPES = ["", "x", "text/html", "text/event-stream", "application/json", "audio/mpeg"]
CONTENT_TYPES += ["Audio/PCM; rate=8000", "application/json; charset=latin-1"]


# What every run does to every field.
STEPS = ("removed", "null", "empty", "another type")


def scenarios(wire: Path) -> list[dict[str, Any]]:
    """The scenarios the clients of the comparison can run: one exchange, no option, no timing."""
    usable = []
    for file in sorted(wire.glob("*.json")):
        for scenario in json.loads(file.read_text())["scenarios"]:
            credential = scenario.get("credential") or {}
            exchanges = scenario.get("exchanges", [])
            if (
                set(scenario) <= FIELDS
                and set(scenario["profile"]) <= PROFILE_FIELDS
                and set(credential) <= {"kind", "key"}
                and len(exchanges) <= 1
                and scenario["expected"]["outcome"] in ("ok", "error")
                and all(plain(exchange["response"]) for exchange in exchanges)
            ):
                usable.append(scenario)
    return usable


def plain(response: dict[str, Any]) -> bool:
    chunks = response.get("stream_chunks") or []
    return set(response) <= RESPONSE_FIELDS and all(
        set(chunk) <= {"data", "data_base64"} for chunk in chunks
    )


def paths(value: Any, path: tuple = ()) -> Iterator[tuple]:
    """The path of every value inside a JSON value."""
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, item in items:
        yield (*path, key)
        if isinstance(item, dict | list):
            yield from paths(item, (*path, key))


class Generator:
    """Changes scenarios at random. The same seed gives the same cases."""

    def __init__(self, seed: int, wire: Path) -> None:
        self.random = random.Random(seed)
        self.scenarios = scenarios(wire)
        self.answered = [scenario for scenario in self.scenarios if scenario.get("exchanges")]
        self.asked = [scenario for scenario in self.scenarios if scenario.get("request")]
        self.seen: dict[str, list[Any]] = {}
        for scenario in self.asked:
            self.collect(scenario["request"])
        self.fields = sorted({key for scenario in self.asked for key in scenario["request"]})
        self.request_places = self.places(self.asked, lambda s: paths(s["request"]))
        self.answer_places = self.places(self.answered, answer_places)

    @staticmethod
    def places(
        scenarios: list[dict[str, Any]], inside: Callable[[dict[str, Any]], Iterator[tuple]]
    ) -> list[list[tuple[dict[str, Any], tuple]]]:
        """Where every field occurs, one list for each field of each provider and operation."""
        fields: dict[tuple, list[tuple[dict[str, Any], tuple]]] = {}
        for scenario in scenarios:
            for path in inside(scenario):
                names = tuple(key for key in path if isinstance(key, str))
                field = (scenario["profile"]["kind"], scenario["mode"], names)
                fields.setdefault(field, []).append((scenario, path))
        return list(fields.values())

    def collect(self, request: Any) -> None:
        """Keeps the values each key has in the scenarios, to replace others of that key with."""
        for path in paths(request):
            value = request
            for key in path:
                value = value[key]
            seen = self.seen.setdefault(self.name(path), [])
            if value not in seen:
                seen.append(value)

    @staticmethod
    def name(path: tuple) -> str:
        """The key of a value; for an item of an array, the key of the array and `[]`."""
        if isinstance(path[-1], str):
            return path[-1]
        return f"{path[-2]}[]" if len(path) > 1 else "[]"

    def changed(self, value: Any, seen: dict[str, list[Any]], path: tuple | None = None) -> Any:
        """The value with the part at `path`, or any part, removed, replaced, repeated or added."""
        value = copy.deepcopy(value)
        places = list(paths(value)) if isinstance(value, dict | list) else []
        if not places:
            return copy.deepcopy(self.random.choice(VALUES))
        path = path or self.random.choice(places)
        parent, key = parent_of(value, path)
        old = parent[key]
        change = self.random.random()
        if change < 0.18:
            del parent[key]
        elif change < 0.4 and self.name(path) in seen:
            parent[key] = copy.deepcopy(self.random.choice(seen[self.name(path)]))
        elif change < 0.65:
            parent[key] = self.near(old)
        elif change < 0.85:
            parent[key] = copy.deepcopy(self.random.choice(VALUES))
        elif change < 0.93 and isinstance(parent, list):
            parent.insert(key, copy.deepcopy(old))
        elif isinstance(parent, dict):
            parent[self.random.choice(KEYS)] = copy.deepcopy(self.random.choice(VALUES))
        else:
            parent[key] = {"zzz": old}
        return value

    def near(self, value: Any) -> Any:
        """A value of the same type that is almost the same, or at a limit of the type."""
        if isinstance(value, bool):
            return not value
        if isinstance(value, int | float):
            near = [0, value + 1, -value, value + 0.5, 2**31 - 1, 2**31, 2**53 - 1]
            return self.random.choice(near)
        if isinstance(value, str):
            half = value[: len(value) // 2]
            return self.random.choice(["", "", half, half, f" {value} ", value.upper(), value * 2])
        return copy.deepcopy(self.random.choice(VALUES))

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        for _ in range(self.random.choice([1, 1, 2, 2, 3])):
            if self.random.random() < 0.4:
                field = self.random.choice(self.fields)
                value = copy.deepcopy(self.random.choice(self.seen[field]))
                request = {**request, field: value}
            elif request:
                request = self.changed(request, self.seen)
        return request

    def events(self, body: str) -> str:
        """The event stream with events lost, repeated, swapped, cut short or changed."""
        end = "\n\n" if body.endswith("\n\n") else ""
        events = split(body)
        if not events:
            return body
        at = self.random.randrange(len(events))
        change = self.random.random()
        if change < 0.12:
            del events[at]
        elif change < 0.22:
            events.insert(at, events[at])
        elif change < 0.32 and at + 1 < len(events):
            events[at], events[at + 1] = events[at + 1], events[at]
        elif change < 0.42:
            events = events[: at + 1]
        elif change < 0.46:
            events[at] = events[at][: self.random.randrange(len(events[at]) + 1)]
        else:
            for _ in range(self.random.choice([1, 1, 2, 3])):
                at = self.random.randrange(len(events))
                events[at] = "\n".join(self.line(line) for line in events[at].split("\n"))
        return "\n\n".join(events) + end

    def line(self, line: str) -> str:
        data = event_data(line)
        return line if data is None else "data: " + json_text(self.changed(data, {}))

    def headers(self, headers: dict[str, str]) -> dict[str, str]:
        kept = {key.lower(): value for key, value in headers.items()}
        if self.random.random() < 0.8:
            name = self.random.choice(DELAY_HEADERS)
            return {**kept, name: self.random.choice(DELAYS)}
        return {**kept, "content-type": self.random.choice(CONTENT_TYPES)}

    def answer(self, response: dict[str, Any]) -> dict[str, Any]:
        """The response with its body changed, and now and then its headers and status."""
        if "body_json" in response:
            body = response["body_json"]
            for _ in range(self.random.choice([1, 1, 2, 3])):
                body = self.changed(body, {})
            data = json_text(body).encode()
            if self.random.random() < 0.02:
                data = data[: self.random.randrange(len(data) + 1)]
        else:
            data = body_of(response)
            if "stream_chunks" in response and is_text(data):
                data = self.events(data.decode()).encode()
            else:
                data = self.cut(data)
        headers = response["headers"]
        if self.random.random() < 0.12:
            headers = self.headers(headers)
        status = response["status"]
        if self.random.random() < 0.08:
            status = self.random.choice(STATUSES)
        return answer(status, headers, data)

    def cut(self, data: bytes) -> bytes:
        return data[: self.random.randrange(len(data) + 1)] if self.random.random() < 0.3 else data

    def heads(self) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
        """Every status on every provider, every delay, every content type on every operation."""
        failed: dict[str, list[dict[str, Any]]] = {}
        answered: dict[str, list[dict[str, Any]]] = {}
        limited = []
        for scenario in self.answered:
            status = scenario["exchanges"][0]["response"]["status"]
            if status >= 400:
                failed.setdefault(scenario["profile"]["kind"], []).append(scenario)
            else:
                answered.setdefault(scenario["mode"], []).append(scenario)
            if status == 429:
                limited.append(scenario)
        for several, status in itertools.product(failed.values(), STATUSES):
            yield self.random.choice(several), {"status": status}
        for name, delay in itertools.product(DELAY_HEADERS, DELAYS):
            yield self.random.choice(limited), {"headers": {name: delay}}
        for several, content_type in itertools.product(answered.values(), CONTENT_TYPES):
            yield self.random.choice(several), {"headers": {"content-type": content_type}}

    def cases(self, count: int) -> Iterator[dict[str, Any]]:
        """Every scenario as it is, the fixed changes, and `count` random ones."""
        numbers = itertools.count()
        for scenario in self.scenarios:
            yield case(next(numbers), scenario)
        for scenario, head in self.heads():
            response = {**scenario["exchanges"][0]["response"], **head}
            changed = answer(response["status"], response["headers"], body_of(response))
            yield case(next(numbers), scenario, response=changed)
        for step in STEPS:
            for field in self.request_places:
                scenario, path = self.random.choice(field)
                request = stepped(scenario["request"], path, step)
                yield case(next(numbers), scenario, request=request)
            for field in self.answer_places:
                scenario, path = self.random.choice(field)
                response = scenario["exchanges"][0]["response"]
                if "body_json" in response:
                    data = json_text(stepped(response["body_json"], path, step)).encode()
                else:
                    data = stepped_event(body_of(response).decode(), path, step).encode()
                changed = answer(response["status"], response["headers"], data)
                yield case(next(numbers), scenario, response=changed)
        for number in range(count):
            if number % 2:
                scenario = self.random.choice(self.asked)
                yield case(next(numbers), scenario, request=self.request(scenario["request"]))
            else:
                scenario = self.random.choice(self.answered)
                changed = self.answer(scenario["exchanges"][0]["response"])
                yield case(next(numbers), scenario, response=changed)


def case(
    number: int,
    scenario: dict[str, Any],
    request: dict[str, Any] | None = None,
    response: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A case of the scenario, with its own request and response where none is given."""
    if response is None and scenario.get("exchanges"):
        own = scenario["exchanges"][0]["response"]
        response = answer(own["status"], own["headers"], body_of(own))
    return {
        "id": f"case-{number}",
        "scenario": scenario["id"],
        "operation": scenario["mode"],
        "profile": scenario["profile"],
        "key": (scenario.get("credential") or {}).get("key"),
        "request": scenario.get("request") if request is None else request,
        "answer": response or answer(400, {}, b"{}"),
    }


def answer(status: int, headers: dict[str, str], body: bytes) -> dict[str, Any]:
    """The answer of the server; the body in base64, because it can hold any bytes."""
    return {"status": status, "headers": headers, "body": base64.b64encode(body).decode()}


def body_of(response: dict[str, Any]) -> bytes:
    if "body_json" in response:
        return json_text(response["body_json"]).encode()
    if "body_base64" in response:
        return base64.b64decode(response["body_base64"])
    if "stream_chunks" not in response:
        return response.get("body_text", "").encode()
    return b"".join(
        base64.b64decode(chunk["data_base64"]) if "data_base64" in chunk else chunk["data"].encode()
        for chunk in response["stream_chunks"]
    )


def parent_of(value: Any, path: tuple) -> tuple[Any, Any]:
    """The object or array that holds the part at `path`, and the part's key in it."""
    for key in path[:-1]:
        value = value[key]
    return value, path[-1]


def empty(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return 0
    return type(value)() if value is not None else ""


def stepped(value: Any, path: tuple, step: str) -> Any:
    """The value with the part at `path` removed or replaced, as `step` says."""
    value = copy.deepcopy(value)
    parent, key = parent_of(value, path)
    old = parent[key]
    if step == "removed":
        del parent[key]
    elif step == "null":
        parent[key] = None
    elif step == "empty":
        parent[key] = empty(old)
    else:
        parent[key] = 7 if isinstance(old, str) else "zzz"
    return value


def stepped_event(body: str, path: tuple, step: str) -> str:
    """As `stepped`, for an event stream: the path starts with the number of the event."""
    number, *inside = path
    events = split(body)
    lines = events[number].split("\n")
    for index, line in enumerate(lines):
        if (data := event_data(line)) is not None:
            lines[index] = "data: " + json_text(stepped(data, tuple(inside), step))
    events[number] = "\n".join(lines)
    return "\n\n".join(events) + ("\n\n" if body.endswith("\n\n") else "")


def split(body: str) -> list[str]:
    return [event for event in body.split("\n\n") if event]


def event_data(line: str) -> Any:
    """The JSON object or array of a `data:` line; None for any other line."""
    if not line.startswith("data:"):
        return None
    try:
        data = json.loads(line[5:])
    except ValueError:
        return None
    return data if isinstance(data, dict | list) else None


def answer_places(scenario: dict[str, Any]) -> Iterator[tuple]:
    """The path of every value in a JSON answer; in a stream, after the number of its event."""
    response = scenario["exchanges"][0]["response"]
    if isinstance(response.get("body_json"), dict | list):
        yield from paths(response["body_json"])
    elif "stream_chunks" in response and is_text(data := body_of(response)):
        for number, event in enumerate(split(data.decode())):
            for value in filter(None, map(event_data, event.split("\n"))):
                yield from ((number, *path) for path in paths(value))


def json_text(value: Any) -> str:
    """JSON with characters as they are; with escapes when it holds half a surrogate pair."""
    written = json.dumps(value, ensure_ascii=False)
    return json.dumps(value) if any("\ud800" <= c <= "\udfff" for c in written) else written


def is_text(data: bytes) -> bool:
    try:
        data.decode()
    except UnicodeDecodeError:
        return False
    return True
