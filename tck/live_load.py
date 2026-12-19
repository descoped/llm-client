#!/usr/bin/env python3
"""Live load probe, local only: many callers share one provider and call a real vendor at once.

It measures what the vendor does to a burst (statuses, latency, failures) and what ResilientRetry
and AimdLimiter do about it, in Rust (rust/tests/live_load.rs). It checks no contract: the TCK does.
The key is read as tck/live_smoke.py reads it: from the environment, else from
~/.config/llm-client/secrets (or LLM_CLIENT_SECRETS_DIR).

    python3 tck/live_load.py gemini --model gemini-3.5-flash-lite --callers 10,20,50 --repeats 2
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_smoke import ALIASES, REPO, VENDORS, SecretFileError, resolve

LOAD_VENDORS = ("gemini", "openai", "anthropic")
COMMAND = [
    "cargo",
    "test",
    "--manifest-path",
    "rust/Cargo.toml",
    "--test",
    "live_load",
    "--",
    "--ignored",
    "--nocapture",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Live load probe of one vendor, local only.")
    parser.add_argument("vendor", choices=LOAD_VENDORS)
    parser.add_argument("--model", default="", help="the model (default: the smoke test's)")
    parser.add_argument("--callers", default="10,20,50", help="comma-separated pool sizes")
    parser.add_argument("--calls", type=int, default=3, help="calls per caller in each round")
    parser.add_argument("--limiter", choices=("none", "aimd", "both"), default="both")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="rounds of each pool size and limiter; with both, the two alternate and swap order",
    )
    parser.add_argument(
        "--stream", action="store_true", help="stream each call (bounded by stream_idle)"
    )
    parser.add_argument("--pause", type=int, default=20, help="seconds between rounds")
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.repeats < 1 or args.calls < 1:
        parser.error("--repeats and --calls must be at least 1")

    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        print("the live load probe runs only on a developer machine, never in CI", file=sys.stderr)
        return 2

    directory = Path(
        os.environ.get("LLM_CLIENT_SECRETS_DIR", "~/.config/llm-client/secrets")
    ).expanduser()
    try:
        values, missing = resolve(VENDORS[args.vendor], directory)
    except SecretFileError as e:
        print(e, file=sys.stderr)
        return 2
    if missing:
        print(f"{args.vendor}: missing {', '.join(missing)}", file=sys.stderr)
        return 2

    env = dict(os.environ)
    for vendor in VENDORS.values():
        for var in (*vendor.required, *vendor.optional):
            env.pop(var, None)
    for alias in ALIASES.values():
        env.pop(alias, None)
    env.update(values)
    if args.model:
        env[f"SMOKE_{args.vendor.upper()}_MODEL"] = args.model
    env.update(
        {
            "LLM_CLIENT_LIVE_LOAD": "1",
            "LOAD_VENDOR": args.vendor,
            "LOAD_CALLERS": args.callers,
            "LOAD_CALLS": str(args.calls),
            "LOAD_LIMITER": args.limiter,
            "LOAD_REPEATS": str(args.repeats),
            "LOAD_STREAM": "1" if args.stream else "0",
            "LOAD_PAUSE_S": str(args.pause),
            "LOAD_MAX_TOKENS": str(args.max_tokens),
        }
    )
    pools = [int(n) for n in args.callers.split(",")]
    modes = 2 if args.limiter == "both" else 1
    rounds = len(pools) * modes * args.repeats
    calls = sum(pools) * args.calls * modes * args.repeats
    # ResilientRetry may send each call up to 7 times (6 retries); a retried attempt is billed only
    # when the vendor answered it.
    print(
        f"{args.vendor}: {rounds} rounds, {calls} calls,"
        f" at most {calls * 7} HTTP attempts with retries",
        flush=True,
    )
    return subprocess.call(COMMAND, cwd=REPO, env=env)


if __name__ == "__main__":
    sys.exit(main())
