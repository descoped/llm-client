#!/usr/bin/env python3
"""The load check: many calls at once and broken connections, the same for all five clients.

    python3 gate/load/run.py [--lang rust,ts,python,java,go] [--no-build]

README.md says what is checked. The exit code is 1 when a client did not do what the plan expects.
"""

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
TLS = REPO / "tck" / "tls"
WORK = HERE / "target"
LANGUAGES = ("rust", "ts", "python", "java", "go")

# scenario: (calls, what every call must end as, all but the first are open at the server at once)
PLAN = {
    "unary": (300, "ok", True),
    "stream": (200, "ok", True),
    "close": (200, "closed", False),
    "cancel": (200, "cancelled", False),
    "cut": (100, "http", False),
    "refused": (100, "http", False),
    "sequential": (50, "ok", False),
}
CLIENT_SECONDS = 90
RELEASE_SECONDS = 5
OPEN_FILES = 8192


def build(name: str) -> None:
    java = REPO / "java"
    if name == "rust":  # the versions the library is tested with
        shutil.copy(REPO / "rust" / "Cargo.lock", HERE / "rust" / "Cargo.lock")
    steps: dict[str, list[list[str | Path]]] = {
        "server": [["go", "-C", HERE / "server", "build", "-o", WORK / "server", "."]],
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
        "rust": [str(HERE / "rust" / "target" / "release" / "llm-client-load-check")],
        "ts": ["node", str(HERE / "ts" / "client.mjs")],
        "python": [str(python), str(HERE / "python" / "client.py")],
        "java": ["java", "-cp", java_classpath(), "Client"],
        "go": [str(WORK / "go-client")],
    }[language]


def stats(port: int, language: str) -> dict[str, dict]:
    """What the server counted for one client, by scenario."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/stats", timeout=5) as answer:
        counted = json.load(answer)
    pairs = ((key.split("/"), count) for key, count in counted.items())
    return {scenario: count for (client, scenario), count in pairs if client == language}


def run_client(language: str, url: str, port: int) -> tuple[dict[str, dict], dict[str, dict], str]:
    """The outcomes per scenario, what the server counted, and what the client wrote to stderr."""
    plan = [f"{scenario}:{calls}" for scenario, (calls, _, _) in PLAN.items()]
    with tempfile.TemporaryFile("w+") as errors:
        client = subprocess.Popen(
            [*command(language), url, str(TLS / "authority.pem"), *plan],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        )
        with ThreadPoolExecutor(1) as clock:
            limit = clock.submit(stop_after, client)
            outcomes = {}
            stray = ""
            for line in client.stdout:
                if line.strip() == "done":
                    break
                try:
                    entry = json.loads(line)
                    outcomes[entry["scenario"]] = entry["outcomes"]
                except (ValueError, KeyError, TypeError):
                    stray += line
            # The client still holds its providers: whatever is open now, it did not let go of.
            deadline = time.monotonic() + RELEASE_SECONDS
            counted = stats(port, language)
            while time.monotonic() < deadline and any(c["open"] for c in counted.values()):
                time.sleep(0.1)
                counted = stats(port, language)
            client.stdin.close()
            limit.result()
        errors.seek(0)
        written = stray + errors.read()
    if client.returncode != 0:
        written += f"\nexit code {client.returncode}"
    return outcomes, counted, written.strip()


def stop_after(client: subprocess.Popen) -> None:
    try:
        client.wait(CLIENT_SECONDS)
    except subprocess.TimeoutExpired:
        client.kill()
        client.wait()


def judge(scenario: str, outcomes: dict[str, int], count: dict) -> list[str]:
    calls, expected, at_once = PLAN[scenario]
    problems = []
    if outcomes != {expected: calls}:
        problems.append(f"expected {calls} {expected}, got {json.dumps(outcomes)}")
    if count.get("requests") != calls:
        problems.append(f"{count.get('requests', 0)} requests arrived for {calls} calls")
    if count.get("open"):
        problems.append(f"{count['open']} requests are still open")
    if at_once and count.get("peak") != calls - 1:
        problems.append(f"{count.get('peak', 0)} calls were open at once, not {calls - 1}")
    return problems


def check(protocol: str, languages: list[str]) -> list[tuple[str, str, str, dict, list[str]]]:
    rows = []
    at_once = [
        f"{scenario}:{calls - 1}" for scenario, (calls, _, together) in PLAN.items() if together
    ]
    binary = WORK / "server"
    if not binary.exists():
        raise SystemExit("the server is not built: run without --no-build")
    server = subprocess.Popen([str(binary), str(TLS), *at_once], stdout=subprocess.PIPE, text=True)
    try:
        line = server.stdout.readline()
        if not line:
            raise SystemExit("the server did not start: see its message above")
        ports = json.loads(line)
        url = f"https://127.0.0.1:{ports[protocol]}"
        for language in languages:
            outcomes, counted, written = run_client(language, url, ports["stats"])
            for scenario in PLAN:
                count = counted.get(scenario, {})
                problems = judge(scenario, outcomes.get(scenario, {}), count)
                rows.append((protocol, language, scenario, count, problems))
            if written:
                rows.append((protocol, language, "stderr", {}, [written[-2000:]]))
    finally:
        server.kill()
        server.wait()
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="The load check of the five clients, on loopback.")
    parser.add_argument("--lang", default=",".join(LANGUAGES), help="comma-separated languages")
    parser.add_argument("--no-build", action="store_true", help="use what the last run built")
    args = parser.parse_args()
    languages = args.lang.split(",")
    if unknown := set(languages) - set(LANGUAGES):
        parser.error(f"unknown language: {', '.join(sorted(unknown))}")

    _, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    files = OPEN_FILES if most == resource.RLIM_INFINITY else min(OPEN_FILES, most)
    resource.setrlimit(resource.RLIMIT_NOFILE, (files, most))
    WORK.mkdir(exist_ok=True)
    with ThreadPoolExecutor() as pool:
        if not args.no_build:
            list(pool.map(build, ["server", *languages]))
        parts = pool.map(lambda protocol: check(protocol, languages), ("http2", "http1"))
        rows = [row for part in parts for row in part]

    line = "{:8}{:8}{:12}{:>9}{:>9}  {:10}{}"
    print(line.format("server", "client", "scenario", "requests", "at once", "protocol", "result"))
    for protocol, language, scenario, count, problems in rows:
        numbers = (count.get("requests", 0), count.get("peak", 0), count.get("protocol", "-"))
        print(line.format(protocol, language, scenario, *numbers, "; ".join(problems) or "ok"))
    failed = sum(1 for row in rows if row[4])
    print(f"{failed} of {len(rows)} checks failed" if failed else f"all {len(rows)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
