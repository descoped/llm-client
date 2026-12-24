#!/usr/bin/env python3
"""The comparison: generated requests and answers, the same for all five clients.

    python3 gate/compare/run.py [--seed N] [--random N] [--case case-N] [--no-build]

README.md says what is compared. The exit code is 1 when two clients did something different.
"""

import argparse
import base64
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from ctypes import c_float
from pathlib import Path
from typing import Any

from cases import Generator
from server import Server

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORK = HERE / "target"
LANGUAGES = ("rust", "ts", "python", "java", "go")
RANDOM_CASES = 5_000
# Creating a provider takes Python longest, so several processes share its cases.
PROCESSES = {"rust": 1, "ts": 1, "python": 4, "java": 1, "go": 1}
CLIENT_SECONDS = 600
SHOWN = 20

# The kinds whose message is the provider's. The message of any other error is in the words of the
# language and its parser, and the specification does not define it.
PROVIDER_MESSAGES = {"rate_limited", "status", "transient"}
MEASURED = {"call_id", "duration_ms", "ttft_ms"}
# The id a client creates for a tool call when the provider sent none.
CREATED_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def build(name: str) -> None:
    java = REPO / "java"
    if name == "rust":  # the versions the library is tested with
        shutil.copy(REPO / "rust" / "Cargo.lock", HERE / "rust" / "Cargo.lock")
    steps: dict[str, list[list[str | Path]]] = {
        "go": [["go", "-C", HERE / "go", "build", "-o", WORK / "go-client", "."]],
        "rust": [["cargo", "build", "--release", "--manifest-path", HERE / "rust" / "Cargo.toml"]],
        "ts": [
            ["pnpm", "--dir", REPO / "ts", "install", "--frozen-lockfile"],
            ["pnpm", "--dir", REPO / "ts", "run", "build"],
        ],
        "python": [["uv", "--directory", REPO / "python", "sync", "--frozen"]],
        "java": [
            [
                *(java / "mvnw", "-q", "-B", "-f", java / "pom.xml"),
                *("compile", "dependency:copy-dependencies"),
                *("-DincludeScope=runtime", f"-DoutputDirectory={WORK / 'java-libraries'}"),
            ],
            ["javac", "-cp", java_classpath(), "-d", WORK / "java", HERE / "java" / "Client.java"],
        ],
    }
    for step in steps[name]:
        args = [str(part) for part in step]
        # Cargo takes the toolchain pinned for the directory it runs in.
        cwd = REPO / "rust" if name == "rust" else HERE
        done = subprocess.run(args, capture_output=True, text=True, cwd=cwd)
        if done.returncode != 0:
            raise SystemExit(f"{name} does not build:\n{done.stdout}{done.stderr}")


def java_classpath() -> str:
    parts = (REPO / "java" / "target" / "classes", WORK / "java", WORK / "java-libraries" / "*")
    return os.pathsep.join(str(part) for part in parts)


def command(language: str) -> list[str]:
    python = REPO / "python" / ".venv" / "bin" / "python"
    return {
        "rust": [str(HERE / "rust" / "target" / "release" / "llm-client-comparison")],
        "ts": ["node", str(HERE / "ts" / "client.mjs")],
        "python": [str(python), str(HERE / "python" / "client.py")],
        "java": ["java", "-cp", java_classpath(), "Client"],
        "go": [str(WORK / "go-client")],
    }[language]


def run_client(
    language: str, part: int, cases: list[dict[str, Any]], answers: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """By case: what the client reported, and the requests that reached its server."""
    plan = WORK / f"{language}-{part}.cases.jsonl"
    plan.write_text("".join(json.dumps(case) + "\n" for case in cases))
    server = Server(answers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    output = WORK / f"{language}-{part}.reports.jsonl"
    with output.open("w") as out, tempfile.TemporaryFile("w+") as errors:
        args = [*command(language), server.url, str(plan)]
        done = subprocess.run(args, stdout=out, stderr=errors, timeout=CLIENT_SECONDS)
        errors.seek(0)
        written = errors.read()
    if done.returncode != 0 or written:
        raise SystemExit(f"{language} ended with {done.returncode}:\n{written[-4000:]}")
    with output.open(newline="\n") as lines:
        return {report["id"]: report for report in map(json.loads, lines)}, server.requests


def alike(value: Any) -> Any:
    """The value without what may differ: a created id and a measured time."""
    if isinstance(value, dict):
        return {k: alike(v) for k, v in value.items() if v is not None and k not in MEASURED}
    if isinstance(value, list):
        return [alike(item) for item in value]
    return CREATED_ID.sub("<created id>", value) if isinstance(value, str) else value


def request_view(request: dict[str, Any]) -> dict[str, Any]:
    body: bytes = request["body"]
    headers = dict(request["headers"])
    content_type = headers.get("content-type", "")
    if boundary := re.search(r'boundary="?([^";]+)', content_type):
        headers["content-type"] = content_type.replace(boundary[1], "B").replace('"', "")
        body = body.replace(boundary[1].encode(), b"B")
        return {**request, "headers": headers, "body": repr(body)}
    try:
        return {**request, "body": json.loads(body) if body else None}
    except ValueError:
        return {**request, "body": repr(body)}


def view(report: dict[str, Any], requests: list[dict[str, Any]]) -> dict[str, Any]:
    """What the clients must agree on."""
    error = report.get("error")
    if error and error["kind"] not in PROVIDER_MESSAGES:
        error = {key: value for key, value in error.items() if key not in ("message", "detail")}
    parts = {key: value for key, value in report.items() if key not in ("id", "error")}
    result = parts.get("result")
    if isinstance(result, dict) and "embeddings" in result:
        # 32-bit numbers, which a language writes with as many digits as it likes.
        vectors = [[c_float(number).value for number in row] for row in result["embeddings"]]
        parts["result"] = {**result, "embeddings": vectors}
    # Go has no absent string: an event without a model has an empty one there.
    parts["events"] = [
        {**event, "model": event.get("model") or None} for event in report.get("events", [])
    ]
    sent = [request_view(request) for request in requests]
    return alike({**parts, "error": error, "requests": sent})


def difference(first: Any, second: Any, path: str = "") -> str:
    """The first place where two values differ."""
    if isinstance(first, dict) and isinstance(second, dict):
        for key in sorted({*first, *second}):
            if first.get(key) != second.get(key):
                return difference(first.get(key), second.get(key), f"{path}.{key}")
    if isinstance(first, list) and isinstance(second, list):
        for index, (one, other) in enumerate(zip(first, second, strict=False)):
            if one != other:
                return difference(one, other, f"{path}[{index}]")
        return f"{path[1:]}: {len(first)} and {len(second)} items"
    return f"{path[1:]}: {json.dumps(first)[:160]} and {json.dumps(second)[:160]}"


def run_clients(cases: list[dict[str, Any]], answers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """By case and language, what the client reported and the requests that reached its server.

    Every client has a server of its own, in a process of its own, so that none waits for another.
    """
    done: dict[str, Any] = {case["id"]: {} for case in cases}
    with ProcessPoolExecutor(sum(PROCESSES.values())) as pool:
        running = [
            (language, share, pool.submit(run_client, language, part, share, answers))
            for language, count in PROCESSES.items()
            for part in range(count)
            if (share := cases[part::count])
        ]
        for language, share, client in running:
            reports, requests = client.result()
            for name in (case["id"] for case in share):
                report = reports.get(name, {"crash": "no report"})
                done[name][language] = (report, requests.get(name, []))
    return done


def judge(views: dict[str, dict[str, Any]]) -> tuple[str, str] | None:
    """Which languages differ, and how; None when all did the same."""
    crashed = [language for language in LANGUAGES if "crash" in views[language]]
    if crashed:
        return f"crash in {', '.join(crashed)}", str(views[crashed[0]]["crash"])[:300]
    groups: list[list[str]] = []
    for language in LANGUAGES:
        same = (group for group in groups if views[group[0]] == views[language])
        if group := next(same, None):
            group.append(language)
        else:
            groups.append([language])
    if len(groups) == 1:
        return None
    found = difference(views[groups[0][0]], views[groups[1][0]])
    return " | ".join(", ".join(group) for group in groups), found


def show(case: dict[str, Any], answer: dict[str, Any], done: dict[str, Any]) -> None:
    """One case in full: the request, the answer, and what each client did."""
    clients = {
        language: {**report, "requests": [request_view(request) for request in requests]}
        for language, (report, requests) in done.items()
    }
    body = repr(base64.b64decode(answer["body"]))
    print(json.dumps({**case, "answer": {**answer, "body": body}, "clients": clients}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="The comparison of the five clients, on loopback.")
    parser.add_argument("--seed", type=int, default=random.randrange(1_000_000))
    parser.add_argument("--random", type=int, default=RANDOM_CASES, help="cases changed at random")
    parser.add_argument("--case", help="run one case of the seed and show it in full")
    parser.add_argument("--no-build", action="store_true", help="use what the last run built")
    args = parser.parse_args()

    generated = Generator(args.seed, REPO / "tck" / "wire").cases(args.random)
    cases = [case for case in generated if args.case in (None, case["id"])]
    if not cases:
        parser.error(f"seed {args.seed} has no {args.case}")
    answers = {case["id"]: case.pop("answer") for case in cases}
    print(f"seed {args.seed}, {len(cases)} cases", flush=True)

    WORK.mkdir(exist_ok=True)
    if not args.no_build:
        with ThreadPoolExecutor() as pool:
            list(pool.map(build, LANGUAGES))
    done = run_clients(cases, answers)

    differences = defaultdict(list)
    outcomes: Counter[str] = Counter()
    for case in cases:
        name = case["id"]
        if args.case:
            show(case, answers[name], done[name])
        views = {language: view(*done[name][language]) for language in LANGUAGES}
        sent = "sent" if views["rust"]["requests"] else "refused before sending"
        outcomes[f"{sent}, {'error' if 'error' in views['rust'] else 'ok'}"] += 1
        if found := judge(views):
            differences[found[0]].append(f"{name} from {case['scenario']}: {found[1]}")

    for outcome, number in sorted(outcomes.items()):
        print(f"  {number:6} {outcome}")
    for languages, found in sorted(differences.items(), key=lambda item: -len(item[1])):
        print(f"{languages}: {len(found)}")
        print("".join(f"  {line}\n" for line in found[:SHOWN]), end="")
    different = sum(len(found) for found in differences.values())
    if different:
        print(f"{different} of {len(cases)} cases differ; show one with --seed {args.seed} --case")
        return 1
    print(f"all five clients did the same in all {len(cases)} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
