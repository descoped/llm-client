"""The load check's client in Python. README.md says what every client does."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

from descoped_llm_client import (
    Chat,
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    Message,
    NoRetry,
    collect_stream,
    openai_compatible,
)

REQUEST = LlmRequest(model="m", messages=[Message.user("a")], max_tokens=16)


async def call(chat: Chat, scenario: str) -> str:
    if scenario in ("unary", "sequential", "refused"):
        await chat.dispatch(REQUEST)
        return "ok"
    stream = await chat.dispatch_stream(REQUEST)
    if scenario == "stream":
        await collect_stream(stream)
        return "ok"
    async for chunk in stream:
        if chunk.kind != "text_delta":
            continue
        if scenario == "close":
            await stream.aclose()
            return "closed"
        if scenario == "cancel":
            read = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0.05)
            read.cancel()
            await read
    return "ok"


async def outcome(chat: Chat, scenario: str) -> str:
    try:
        return await call(chat, scenario)
    except LlmProviderError as error:
        return error.kind
    except asyncio.CancelledError:
        return "cancelled"
    except Exception as error:
        return repr(error)


async def main() -> None:
    url, authority, *plan = sys.argv[1:]
    providers = []
    for item in plan:
        scenario, calls = item.split(":")
        options = ClientOptions(
            trust_anchors_pem=Path(authority).read_text(), retry_policy=NoRetry()
        )
        provider = openai_compatible(f"{url}/python/{scenario}", options=options)
        providers.append(provider)
        chat = provider.chat()
        assert chat is not None
        results = [await outcome(chat, scenario)]
        rest = range(int(calls) - 1)
        if scenario == "sequential":
            results += [await outcome(chat, scenario) for _ in rest]
        else:
            results += await asyncio.gather(*(outcome(chat, scenario) for _ in rest))
        print(json.dumps({"scenario": scenario, "outcomes": Counter(results)}), flush=True)
    print("done", flush=True)
    await asyncio.to_thread(sys.stdin.read)
    for provider in providers:
        await provider.aclose()


asyncio.run(main())
