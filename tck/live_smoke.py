#!/usr/bin/env python3
"""Runs the live vendor smoke tests of the five implementations, on this machine only.

Each vendor runs when its credentials are found, in the environment or in a file of the
secrets directory (`LLM_CLIENT_SECRETS_DIR`, by default `~/.config/llm-client/secrets`); a
vendor without them is skipped. A vendor that fails in one language is skipped in the
languages after it, so a bad key or a retired model costs one failed call, not one per
language (`--keep-going` runs it everywhere). Every passing target leaves a cassette of its
unary replies in `target/live-smoke/`, except `system_one`, a decision server of one's own,
whose decisions no cassette records. The run ends with a summary of checks and tokens.

    python3 tck/live_smoke.py [VENDOR ...] [--lang rust,ts,...] [--keep-going] [--dry-run]
    python3 tck/live_smoke.py VENDOR --models m1,m2,... [--lang rust]

`--models` runs one vendor once per model, each with its own cassettes in
`target/live-smoke/<model>/` and its own summary; a model that fails does not stop the next.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CASSETTES = REPO / "target" / "live-smoke"

LANGUAGES: dict[str, list[str]] = {
    "rust": [
        "cargo",
        "test",
        "--manifest-path",
        "rust/Cargo.toml",
        "--test",
        "live_smoke",
        "--",
        "--ignored",
        "--nocapture",
    ],
    "ts": [
        "pnpm",
        "--dir",
        "ts",
        "exec",
        "vitest",
        "run",
        "tests/live-smoke.test.ts",
        "-t",
        "live vendor smoke",
        # vitest hides what a passing test prints unless told otherwise
        "--silent=false",
    ],
    "python": [
        "uv",
        "--directory",
        "python",
        "run",
        "pytest",
        "-s",
        "tests/test_live_smoke.py",
        "-k",
        "test_live_vendor_smoke",
    ],
    "java": [
        "./java/mvnw",
        "-B",
        "-f",
        "java/pom.xml",
        "-Dtest=LiveSmokeTest#liveVendorSmoke",
        "test",
    ],
    "go": ["go", "-C", "go", "test", "-v", "-count=1", "-run", "TestLiveVendorSmoke", "./..."],
}


@dataclass(frozen=True)
class Vendor:
    # Environment variable -> file name in the secrets directory
    required: dict[str, str]
    optional: dict[str, str] = field(default_factory=dict)


def _model_and_url(prefix: str, name: str) -> dict[str, str]:
    return {
        f"SMOKE_{prefix}_MODEL": f"{name}-model",
        f"SMOKE_{prefix}_BASE_URL": f"{name}-base-url",
    }


VENDORS: dict[str, Vendor] = {
    "openai": Vendor({"OPENAI_API_KEY": "openai-api-key"}, _model_and_url("OPENAI", "openai")),
    "gemini": Vendor({"GEMINI_API_KEY": "gemini-api-key"}, _model_and_url("GEMINI", "gemini")),
    "anthropic": Vendor(
        {"ANTHROPIC_API_KEY": "anthropic-api-key"}, _model_and_url("ANTHROPIC", "anthropic")
    ),
    "openrouter": Vendor(
        {"OPENROUTER_API_KEY": "openrouter-api-key"}, _model_and_url("OPENROUTER", "openrouter")
    ),
    "azure": Vendor(
        {
            "AZURE_OPENAI_API_KEY": "azure-openai-api-key",
            "AZURE_OPENAI_ENDPOINT": "azure-openai-endpoint",
            "AZURE_OPENAI_DEPLOYMENT": "azure-openai-deployment",
        },
        {"SMOKE_AZURE_MODEL": "azure-model", "SMOKE_AZURE_API_VERSION": "azure-api-version"},
    ),
    "compat": Vendor(
        {"SMOKE_COMPAT_BASE_URL": "compat-base-url", "SMOKE_COMPAT_MODEL": "compat-model"},
        {
            "SMOKE_COMPAT_API_KEY": "compat-api-key",
            "SMOKE_COMPAT_EMBEDDING_MODEL": "compat-embedding-model",
            "SMOKE_COMPAT_TRANSCRIPTION_MODEL": "compat-transcription-model",
            "SMOKE_COMPAT_SPEECH_MODEL": "compat-speech-model",
        },
    ),
    "system_one": Vendor(
        {
            "SMOKE_SYSTEM_ONE_BASE_URL": "system-one-base-url",
            "SMOKE_SYSTEM_ONE_MODEL": "system-one-model",
        },
        {"SMOKE_SYSTEM_ONE_API_KEY": "system-one-api-key"},
    ),
}
# Another environment variable the runners accept for a required one, never passed on itself.
ALIASES = {"GEMINI_API_KEY": "GOOGLE_API_KEY"}

# The cassette entry of tool turn 2 carries the vendor's call id, so it differs from run to run;
# every other entry is made from fixed inputs.
TOOL_TURN_2 = 2

OK = re.compile(
    r"\[smoke\] target=(\w+) model=\S+ check=(\w+) ok"
    r"(?: input_tokens=(\d+) output_tokens=(\d+)(?: cached_tokens=(\d+))?"
    r"| models=\d+|( refused_by_model))"
)
# A check sending one request per parameter (sampling) names each refused one `<name>:refused`.
REFUSED_PARAM = re.compile(r"\b(\w+):refused\b")
# What the vendor chose not to do, reported on an ok line: not a failure of the client.
VENDOR_NOTE = re.compile(r"\b(not_cached|not_cited|not_reasoned)\b")
FAIL = re.compile(r"\[smoke\] FAIL (\w+)")
# A runner calls with ResilientRetry and reports every HTTP attempt (its status, "none" when no
# response head arrived, and the time to the head or the failure; a retried one adds the wait the
# policy chose) and every call (its whole time, retries and their waits included).
ATTEMPT = re.compile(
    r"\[smoke\] attempt target=(\w+) attempt=\d+ status=(\w+) duration_ms=(\d+)(?: delay_ms=(\d+))?"
)
CALL = re.compile(
    r"\[smoke\] call target=(\w+) operation=(\w+) outcome=(\w+) attempts=\d+ duration_ms=(\d+)"
)
# The order every runner checks a target in: a failure is at the first check not reported ok.
# anthropic, openai and gemini add prompt_cache (anthropic's wire changes with the flag, openai and
# gemini cache a long prompt on their own); they and openrouter add the edge checks: every request
# feature their adapters map. A check a model refuses with a 400 is reported as refused_by_model,
# not failed. openai and gemini cache as best effort: a prompt_cache reply that reads nothing back
# is reported ok with not_cached, and a web_search answer that names no source with not_cited. An
# openai model decides whether to reason: a thinking_replay turn without reasoning is ok with
# not_reasoned.
CHECKS = ("unary_text", "stream_text", "tool_roundtrip", "structured_output", "list_models")
EDGE_CHECKS = (
    *CHECKS[:-1],
    "prompt_cache",
    CHECKS[-1],
    "unicode",
    "reasoning",
    "max_tokens",
    "sampling",
    "structured_reasoning",
    "tool_choice_required",
    "tool_choice_named",
    "parallel_tools",
    "stream_tool",
    "tool_loop",
    "media_input",
    "tool_media",
    "web_search",
    "web_fetch",
    "code_execution",
    "computer_use",
    "mcp",
    "tool_search",
    "thinking_replay",
    "cancel_stream",
    "embeddings",
    "transcription",
    "image",
    "speech",
    "speech_stream",
    "decisions",
    "error_unknown_model",
    "error_bad_key",
)
EDGE_VENDORS = ("anthropic", "openai", "gemini", "openrouter")
# The openrouter adapter does not offer prompt caching.
NO_PROMPT_CACHE = ("openrouter",)
# Anthropic's API has no sampling values: the check calls nothing there.
NO_SAMPLING = ("anthropic",)
# OpenAI has no web fetch.
NO_WEB_FETCH = ("openai",)
# OpenRouter has no code execution the library sends.
NO_CODE_EXECUTION = ("openrouter",)
# OpenRouter has no computer use the library sends.
NO_COMPUTER_USE = ("openrouter",)
# OpenRouter has no MCP servers.
NO_MCP = ("openrouter",)
# Gemini's generateContent and OpenRouter's Chat Completions have no tool search.
NO_TOOL_SEARCH = ("gemini", "openrouter")

# Anthropic has no embeddings.
NO_EMBEDDINGS = ("anthropic",)
# Anthropic has no speech to text.
NO_TRANSCRIPTION = ("anthropic",)
# Anthropic makes no images.
NO_IMAGE = ("anthropic",)
# OpenAI's speech models are deprecated, and Anthropic has no text to speech.
NO_SPEECH = ("anthropic", "openai")
# The billed calls of the decisions check, for the vendors with a decision model: a text state, and
# on openai a JSON state too.
DECISION_CALLS = {"openai": 2, "openrouter": 1}


# What a server of one's own can do beside chat: checked when its model is named.
COMPAT_CHECKS = {
    "SMOKE_COMPAT_EMBEDDING_MODEL": ("embeddings",),
    "SMOKE_COMPAT_TRANSCRIPTION_MODEL": ("transcription",),
    "SMOKE_COMPAT_SPEECH_MODEL": ("speech", "speech_stream"),
}
# A System One server has no chat: it only decides.
SYSTEM_ONE_CHECKS = ("decisions",)


def checks_for(vendor: str, values: dict[str, str]) -> tuple[str, ...]:
    if vendor == "system_one":
        return SYSTEM_ONE_CHECKS
    if vendor not in EDGE_VENDORS:
        return (
            *CHECKS,
            *(check for var, checks in COMPAT_CHECKS.items() if var in values for check in checks),
        )
    left_out = {
        "prompt_cache": vendor in NO_PROMPT_CACHE,
        "web_fetch": vendor in NO_WEB_FETCH,
        "code_execution": vendor in NO_CODE_EXECUTION,
        "computer_use": vendor in NO_COMPUTER_USE,
        "mcp": vendor in NO_MCP,
        "tool_search": vendor in NO_TOOL_SEARCH,
        "embeddings": vendor in NO_EMBEDDINGS,
        "transcription": vendor in NO_TRANSCRIPTION,
        "image": vendor in NO_IMAGE,
        "speech": vendor in NO_SPEECH,
        "speech_stream": vendor in NO_SPEECH,
        "decisions": vendor not in DECISION_CALLS,
    }
    return tuple(c for c in EDGE_CHECKS if not left_out.get(c))


def paid_calls(vendor: str, values: dict[str, str]) -> int:
    """The most billed calls: list_models, refusals and the error checks are not billed.

    Every vendor: unary_text, stream_text, two tool turns, structured_output. anthropic, openai and
    gemini add prompt_cache (two), unicode, reasoning (five levels; gemini's none is refused before
    the network), max_tokens, sampling (three, not anthropic; openai's top_k is refused before
    the network),
    structured_reasoning, tool_choice_required, tool_choice_named, parallel_tools (two),
    stream_tool, tool_loop (up to six), media_input, tool_media (two), web_search (two),
    web_fetch (not openai), code_execution (two, not openrouter), computer_use (two, not
    openrouter), mcp (two, not openrouter), tool_search (two, not gemini or
    openrouter), thinking_replay (two), cancel_stream, embeddings (one, and one refused; not
    anthropic), transcription (not anthropic), image (two, not anthropic), speech and speech_stream
    (not anthropic or openai), decisions (two on openai, one on openrouter, and one refused; not
    anthropic or gemini). system_one sends one decision and nothing else. A vendor bills each web
    search on top, and may bill a container.
    """
    if vendor not in EDGE_VENDORS:
        return len(checks_for(vendor, values))
    return (
        52
        - 2 * (vendor in NO_PROMPT_CACHE)
        - 3 * (vendor in NO_SAMPLING)
        - (vendor in NO_WEB_FETCH)
        - 2 * (vendor in NO_CODE_EXECUTION)
        - 2 * (vendor in NO_COMPUTER_USE)
        - 2 * (vendor in NO_MCP)
        - 2 * (vendor in NO_TOOL_SEARCH)
        - (vendor in NO_EMBEDDINGS)
        - (vendor in NO_TRANSCRIPTION)
        - 2 * (vendor in NO_IMAGE)
        - 2 * (vendor in NO_SPEECH)
        + DECISION_CALLS.get(vendor, 0)
    )


class SecretFileError(Exception):
    pass


def read_value(directory: Path, name: str) -> str | None:
    path = directory / name
    if not path.is_file():
        return None
    if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SecretFileError(f"{path} is readable by others: chmod 600 it")
    value = path.read_text(encoding="utf-8").strip()
    return value or None


def resolve(vendor: Vendor, directory: Path) -> tuple[dict[str, str], list[str]]:
    """The vendor's variables from the environment, else from its files; and what is missing."""
    values: dict[str, str] = {}
    missing: list[str] = []
    for var, name in vendor.required.items():
        value = (
            os.environ.get(var, "").strip()
            or os.environ.get(ALIASES.get(var, ""), "").strip()
            or read_value(directory, name)
        )
        if value is None:
            missing.append(f"{var} or {name}")
        else:
            values[var] = value
    for var, name in vendor.optional.items():
        value = os.environ.get(var, "").strip() or read_value(directory, name)
        if value is not None:
            values[var] = value
    return values, missing


def child_env(chosen: dict[str, dict[str, str]], cassettes: Path) -> dict[str, str]:
    env = dict(os.environ)
    for vendor in VENDORS.values():
        for var in (*vendor.required, *vendor.optional):
            env.pop(var, None)
    for alias in ALIASES.values():
        env.pop(alias, None)
    for values in chosen.values():
        env.update(values)
    env["LLM_CLIENT_LIVE_SMOKE"] = "1"
    env["SMOKE_REQUIRE_ANY"] = "1"
    env["SMOKE_CASSETTE_DIR"] = str(cassettes)
    return env


@dataclass
class Outcome:
    expected: tuple[str, ...]
    checks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    refused: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    attempts: list[str] = field(default_factory=list)
    retries: list[str] = field(default_factory=list)
    retry_wait_ms: int = 0
    calls_ms: list[int] = field(default_factory=list)
    slowest: str = ""
    failed_at: str | None = None

    @property
    def complete(self) -> bool:
        return self.checks == len(self.expected)

    @property
    def state(self) -> str:
        if self.failed_at is not None:
            return f"FAIL at {self.failed_at}"
        if not self.complete:
            return f"incomplete ({self.checks} checks)"
        return "ok"

    def record_ok(self, m: re.Match[str], line: str) -> None:
        """A check passed: its tokens, and what the model refused or left out."""
        self.checks += 1
        self.input_tokens += int(m.group(3) or 0)
        self.output_tokens += int(m.group(4) or 0)
        self.cached_tokens += int(m.group(5) or 0)
        if m.group(6):
            self.refused.append(m.group(2))
        self.refused.extend(f"{m.group(2)}:{p}" for p in REFUSED_PARAM.findall(line))
        self.notes.extend(f"{m.group(2)}:{n}" for n in VENDOR_NOTE.findall(line))

    def record_attempt(self, m: re.Match[str], line: str) -> None:
        """One HTTP attempt: its status, and the wait when it was retried."""
        self.attempts.append(m.group(2))
        if m.group(4) is not None:
            self.retries.append(m.group(2))
            self.retry_wait_ms += int(m.group(4))

    def record_call(self, m: re.Match[str], line: str) -> None:
        """One whole call: its time, and the slowest call so far."""
        ms = int(m.group(4))
        if not self.calls_ms or ms > max(self.calls_ms):
            self.slowest = f"{m.group(2)} {m.group(3)}"
        self.calls_ms.append(ms)

    def record_failure(self, m: re.Match[str], line: str) -> None:
        """The first failure is at the first check not reported ok."""
        if self.failed_at is None:
            self.failed_at = self.expected[min(self.checks, len(self.expected) - 1)]


# Each line a runner prints that names a target, and what it records; a line counts once, for the
# first pattern it matches.
RECORDERS = (
    (OK, Outcome.record_ok),
    (ATTEMPT, Outcome.record_attempt),
    (CALL, Outcome.record_call),
    (FAIL, Outcome.record_failure),
)


def run_language(
    lang: str, chosen: dict[str, dict[str, str]], cassettes: Path
) -> tuple[dict[str, Outcome], int]:
    outcomes = {name: Outcome(checks_for(name, values)) for name, values in chosen.items()}
    print(f"\n=== {lang}: {', '.join(chosen)}", flush=True)
    proc = subprocess.Popen(
        LANGUAGES[lang],
        cwd=REPO,
        env=child_env(chosen, cassettes),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        for pattern, record in RECORDERS:
            if m := pattern.search(line):
                if (outcome := outcomes.get(m.group(1))) is not None:
                    record(outcome, m, line)
                break
    return outcomes, proc.wait()


def compare_cassettes(vendor: str, langs: list[str], cassettes: Path) -> str | None:
    digests: dict[str, list[str]] = {}
    for lang in langs:
        path = cassettes / f"{lang}-{vendor}.json"
        if not path.is_file():
            continue
        entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        digests[lang] = [e["request_digest"] for i, e in enumerate(entries) if i != TOOL_TURN_2]
    if len(digests) < 2:
        return None
    first_lang, first = next(iter(digests.items()))
    differ = [lang for lang, d in digests.items() if d != first]
    if differ:
        return f"{vendor}: request digests differ from {first_lang} in {', '.join(differ)}"
    return f"{vendor}: request digests agree across {', '.join(digests)}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live vendor smoke tests of all five clients, local only."
    )
    parser.add_argument(
        "vendors",
        nargs="*",
        metavar="VENDOR",
        help=f"vendors to run (default: every one configured): {', '.join(VENDORS)}",
    )
    parser.add_argument(
        "--lang",
        default=",".join(LANGUAGES),
        help="comma-separated languages, in order (default: all five)",
    )
    parser.add_argument(
        "--models",
        default="",
        help="comma-separated models of one vendor, run one after the other (default: its own)",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="run a vendor in later languages even after it failed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would run and how many paid calls, call nothing",
    )
    args = parser.parse_args()

    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        print("live smoke runs only on a developer machine, never in CI", file=sys.stderr)
        return 2

    if bad := [v for v in args.vendors if v not in VENDORS]:
        parser.error(f"unknown vendor: {', '.join(bad)} (choose from {', '.join(VENDORS)})")
    langs = [lang.strip() for lang in args.lang.split(",") if lang.strip()]
    unknown = [lang for lang in langs if lang not in LANGUAGES]
    if unknown:
        parser.error(f"unknown language: {', '.join(unknown)} (choose from {', '.join(LANGUAGES)})")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.models and not models:
        parser.error("--models names no model")
    if models and len(args.vendors) != 1:
        parser.error("--models needs exactly one vendor")

    directory = Path(os.environ.get("LLM_CLIENT_SECRETS_DIR", "~/.config/llm-client/secrets"))
    directory = directory.expanduser()
    chosen = choose_vendors(args.vendors or list(VENDORS), directory)
    if not chosen:
        print(f"nothing to run: no vendor has its credentials (secrets directory: {directory})")
        return 1

    calls = (
        sum(paid_calls(name, values) for name, values in chosen.items())
        * len(langs)
        * max(len(models), 1)
    )
    on = f"; models: {', '.join(models)}" if models else ""
    print(
        f"vendors: {', '.join(chosen)}; languages: {', '.join(langs)}{on}; "
        f"at most {calls} paid calls"
    )
    if args.dry_run:
        return 0

    if models:
        passed = run_models(chosen, models, langs, args.keep_going)
    else:
        passed = run_round(chosen, langs, args.keep_going, CASSETTES)
    return 0 if passed else 1


def choose_vendors(names: list[str], directory: Path) -> dict[str, dict[str, str]]:
    """The named vendors whose credentials are found, with their values; says why each other one
    is skipped."""
    chosen: dict[str, dict[str, str]] = {}
    for name in names:
        try:
            values, missing = resolve(VENDORS[name], directory)
        except SecretFileError as err:
            print(f"skip {name}: {err}")
            continue
        if missing:
            print(f"skip {name}: no {', no '.join(missing)}")
        else:
            chosen[name] = values
    return chosen


def run_models(
    chosen: dict[str, dict[str, str]], models: list[str], langs: list[str], keep_going: bool
) -> bool:
    """One round per model of the one chosen vendor, each with its own cassettes; every model runs
    whatever the others did. Prints a line per model and says whether all passed."""
    (name,) = chosen
    var = f"SMOKE_{name.upper()}_MODEL"
    passed: dict[str, bool] = {}
    for model in models:
        print(f"\n##### {name} model {model}", flush=True)
        round_chosen = {name: {**chosen[name], var: model}}
        passed[model] = run_round(round_chosen, langs, keep_going, CASSETTES / model)
    print(f"\n##### {name} models")
    for model, ok in passed.items():
        print(f"{model:<32} {'ok' if ok else 'FAIL'}")
    return all(passed.values())


def run_round(
    chosen: dict[str, dict[str, str]], langs: list[str], keep_going: bool, cassettes: Path
) -> bool:
    """Runs the chosen vendors in each language, prints the summary, and says whether all passed."""
    cassettes.mkdir(parents=True, exist_ok=True)
    for stale in cassettes.glob("*.json"):
        stale.unlink()

    results, exits = run_languages(chosen, langs, keep_going, cassettes)

    print("\n=== summary")
    ok = True
    for lang, outcomes in results.items():
        for name, o in outcomes.items():
            ok = ok and o.state == "ok"
            print_outcome(lang, name, o)
        if exits[lang] != 0 and all(o.failed_at is None for o in outcomes.values()):
            print(f"{lang:<7} exited {exits[lang]} without a smoke failure: see its output above")
            ok = False
    total_in = sum(o.input_tokens for outcomes in results.values() for o in outcomes.values())
    total_out = sum(o.output_tokens for outcomes in results.values() for o in outcomes.values())
    print(f"tokens: input {total_in}, output {total_out}")
    for name in chosen:
        passed = [
            lang for lang in results if (o := results[lang].get(name)) and o.failed_at is None
        ]
        if note := compare_cassettes(name, passed, cassettes):
            print(note)
            ok = ok and "differ" not in note
    print(f"cassettes: {cassettes.relative_to(REPO)}/")
    return ok


def run_languages(
    chosen: dict[str, dict[str, str]], langs: list[str], keep_going: bool, cassettes: Path
) -> tuple[dict[str, dict[str, Outcome]], dict[str, int]]:
    """Runs the chosen vendors in each language in turn; a vendor that failed in one language is
    skipped in the languages after it, unless `keep_going`. Returns the outcomes and exit codes."""
    results: dict[str, dict[str, Outcome]] = {}
    exits: dict[str, int] = {}
    failed: dict[str, str] = {}
    for lang in langs:
        run = {n: v for n, v in chosen.items() if keep_going or n not in failed}
        for name in chosen.keys() - run.keys():
            print(f"skip {name} in {lang}: it failed in {failed[name]}")
        if not run:
            continue
        outcomes, code = run_language(lang, run, cassettes)
        results[lang] = outcomes
        exits[lang] = code
        for name, outcome in outcomes.items():
            # A target with no check reported and no failure never ran (a build that failed, a
            # toolchain missing): the exit code tells, and the vendor still runs in other languages.
            if outcome.failed_at is not None or (outcome.checks and not outcome.complete):
                failed.setdefault(name, lang)
    return results, exits


def print_outcome(lang: str, name: str, o: Outcome) -> None:
    """The summary lines of one target: its state and tokens, what the model refused or left
    out, the times of its calls and its retries."""
    tokens = f"input {o.input_tokens:>6}  output {o.output_tokens:>6}"
    if o.cached_tokens:
        tokens += f"  cached {o.cached_tokens:>6}"

    print(f"{lang:<7} {name:<11} {o.state:<24} {tokens}")
    if o.refused:
        print(f"{'':<7} {'':<11} refused by the model: {', '.join(o.refused)}")
    if o.notes:
        print(f"{'':<7} {'':<11} left out by the model: {', '.join(o.notes)}")
    if o.calls_ms:
        ms = sorted(o.calls_ms)
        median = ms[len(ms) // 2] / 1000
        slowest = ms[-1] / 1000
        statuses = {s: o.attempts.count(s) for s in dict.fromkeys(o.attempts)}
        seen = ", ".join(f"{s} x{n}" for s, n in statuses.items())
        print(
            f"{'':<7} {'':<11} calls {len(ms)}: median {median:.1f} s,"
            f" slowest {slowest:.1f} s ({o.slowest}); attempts: {seen}"
        )
    if o.retries:
        counts = {s: o.retries.count(s) for s in dict.fromkeys(o.retries)}
        seen = ", ".join(f"{s} x{n}" for s, n in counts.items())
        waited = o.retry_wait_ms / 1000
        print(f"{'':<7} {'':<11} retried {len(o.retries)}: {seen}, waited {waited:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
