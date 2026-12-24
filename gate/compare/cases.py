"""Generates the cases of the comparison from the scenarios of tck/wire. README.md says how."""

import base64
import copy
import json
import random
from collections.abc import Iterator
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
DELAYS = ["0", "1", "7", "-1", "1.5", "007", " 3 ", "60", "61", "abc", "", "1e2", "+5", "5;q=1"]
DELAYS += ["86400", "Wed, 21 Oct 2015 07:28:00 GMT"]
CONTENT_TYPES = ["", "x", "text/html", "text/event-stream", "application/json", "audio/mpeg"]
CONTENT_TYPES += ["Audio/PCM; rate=8000", "application/json; charset=latin-1"]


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

    def changed(self, value: Any, seen: dict[str, list[Any]]) -> Any:
        """The value with one part removed, replaced, repeated, cut short or added."""
        value = copy.deepcopy(value)
        places = list(paths(value)) if isinstance(value, dict | list) else []
        if not places:
            return copy.deepcopy(self.random.choice(VALUES))
        path = self.random.choice(places)
        parent = value
        for key in path[:-1]:
            parent = parent[key]
        key = path[-1]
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
        events = [event for event in body.split("\n\n") if event]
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
        if not line.startswith("data:"):
            return line
        try:
            data = json.loads(line[5:])
        except ValueError:
            return line
        return "data: " + json_text(self.changed(data, {}))

    def headers(self, headers: dict[str, str]) -> dict[str, str]:
        kept = {key.lower(): value for key, value in headers.items()}
        if self.random.random() < 0.8:
            name = self.random.choice(["retry-after", "retry-after-ms"])
            return {**kept, name: self.random.choice(DELAYS)}
        return {**kept, "content-type": self.random.choice(CONTENT_TYPES)}

    def answer(self, response: dict[str, Any], change: bool) -> dict[str, Any]:
        """The answer of the server; the body in base64, because it can hold any bytes."""
        headers = response["headers"]
        status = response["status"]
        if "body_json" in response:
            body = response["body_json"]
            for _ in range(self.random.choice([1, 1, 2, 3]) if change else 0):
                body = self.changed(body, {})
            data = json_text(body).encode()
            if change and self.random.random() < 0.02:
                data = data[: self.random.randrange(len(data) + 1)]
        elif "stream_chunks" in response:
            data = b"".join(
                base64.b64decode(chunk["data_base64"])
                if "data_base64" in chunk
                else chunk["data"].encode()
                for chunk in response["stream_chunks"]
            )
            if change:
                data = self.events(data.decode()).encode() if text(data) else self.cut(data)
        else:
            data = base64.b64decode(response.get("body_base64", ""))
            data = data or response.get("body_text", "").encode()
            data = self.cut(data) if change else data
        if change and self.random.random() < 0.12:
            headers = self.headers(headers)
        if change and self.random.random() < 0.08:
            status = self.random.choice(STATUSES)
        return {"status": status, "headers": headers, "body": base64.b64encode(data).decode()}

    def cut(self, data: bytes) -> bytes:
        return data[: self.random.randrange(len(data) + 1)] if self.random.random() < 0.3 else data

    def cases(self, count: int) -> Iterator[dict[str, Any]]:
        """Every scenario as it is, then changed answers and changed requests in turn."""
        for number in range(count):
            unchanged = number < len(self.scenarios)
            answers = number % 2 == 0
            if unchanged:
                scenario = self.scenarios[number]
            else:
                scenario = self.random.choice(self.answered if answers else self.asked)
            request = scenario.get("request")
            if not unchanged and not answers:
                request = self.request(request)
            exchanges = scenario.get("exchanges")
            response = {"status": 400, "headers": {}, "body_text": "{}"}
            if exchanges:
                response = exchanges[0]["response"]
            yield {
                "id": f"case-{number}",
                "scenario": scenario["id"],
                "operation": scenario["mode"],
                "profile": scenario["profile"],
                "key": (scenario.get("credential") or {}).get("key"),
                "request": request,
                "answer": self.answer(response, change=answers and not unchanged),
            }


def json_text(value: Any) -> str:
    """JSON with characters as they are; with escapes when it holds half a surrogate pair."""
    written = json.dumps(value, ensure_ascii=False)
    return json.dumps(value) if any("\ud800" <= c <= "\udfff" for c in written) else written


def text(data: bytes) -> bool:
    try:
        data.decode()
    except UnicodeDecodeError:
        return False
    return True
