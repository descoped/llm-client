---
title: Limiters
description: >-
  Admit each attempt through a limiter: the Limiter contract, the shipped AimdLimiter and AimdCore, and your own.
order: 17
section: Reliability and security
---

# Limiters

A limiter is the optional `ClientOptions.limiter` that admits each HTTP attempt before it is sent and is told how the
attempt ended. It can hold attempts back while a vendor is answering `429` or is overloaded, and it sees every
attempt of every call, retries included, so one limiter can pace many calls and several providers at once. The
[retry policy](retries-and-timeouts.md#retry-policies) decides whether an attempt is tried again; the limiter decides
when an attempt may go.

## The limiter contract

```mermaid
sequenceDiagram
    participant Egress
    participant Limiter
    participant Vendor
    Egress->>Limiter: acquire(CallInfo, cancellation)
    Limiter-->>Egress: Permit (or wait, or refuse)
    Egress->>Vendor: HTTP attempt
    Vendor-->>Egress: Response or failure
    Egress->>Limiter: permit.release(AttemptOutcome)
```

A limiter's `acquire` receives a `CallInfo` (operation, profile id, provider kind, model) and returns a `Permit` or
an error. It may wait, must end at once as `cancelled` when the call is cancelled, and may refuse with `rate_limited`
reason `limiter`, which ends the call without asking the policy. The egress hands each permit an `AttemptOutcome`:
the HTTP status, the error, the delay hint, the [safe headers](secrets.md#safe-headers-transport-errors-and-redirects)
and the token usage. One limiter can be passed to several providers to share its state, so an implementation must be
safe for concurrent use. An `LlmProviderError` from `acquire` ends the call as it is; any other throw or panic ends it
as `internal`, and one from `release` is ignored. The time an attempt spent in `acquire` is reported as `queued_ms` on
its [observer](observer.md) event.

A permit is released exactly once on every path. A unary attempt releases it when its response is parsed or fails, a
stream when it ends or fails, and a stream closed early is released as `cancelled` with its `2xx` status.

## AimdLimiter

`AimdLimiter` keeps an additive-increase, multiplicative-decrease concurrency limit per key: the profile id and
the model (`provider_model`, the default; `list_models` uses the profile id), or the profile id alone (`provider`).

| Parameter | Default | Rule |
| --- | --- | --- |
| `initial_limit` | `64` | Between `min_limit` and `max_limit`. The default starts open, at the default `max_limit`, and does not follow the `max_limit` you set: below `64`, set both, or construction fails with `configuration` |
| `min_limit` | `2` | At least `1`. For one attempt at a time set it to `1`, and `initial_limit` too |
| `max_limit` | `64` | At least `min_limit` |
| `decrease_factor` | `0.7` | In `(0, 1)`; cuts the limit on a busy answer without a delay hint |
| `hinted_decrease_factor` | `0.5` | In `(0, 1)`; cuts the limit on a busy answer with a delay hint |
| `max_pause` | `60 s` | Caps the pause a delay hint sets |
| `max_queue_wait` | `60 s` | The longest an attempt waits for admission |

- **Admission.** An attempt goes ahead when its key is not paused and fewer than `floor(limit)` attempts are in
  flight; others wait in arrival order. An attempt that would wait past `max_queue_wait` is refused with
  `rate_limited` reason `limiter`, at once when the pause already outlasts it, with the remaining pause in
  `retry_after_seconds`.
- **Good answer** (a `2xx` head and no error): when the key has counted `floor(limit)` of them, the limit grows by one,
  up to `max_limit`.
- **Busy answer** (`rate_limited` reason `rate`): the limit is cut once per overload, so a burst of answers to one
  overload cuts it once, down to `min_limit`. A delay hint also pauses the key for the hint, capped at `max_pause`.
- **Any other outcome** (`transient`, reason `quota`, other errors, a stream closed early) only frees the place. A
  `5xx` or overload answer is not busy: it reports the vendor's shared capacity, which your concurrency does not
  change, and some vendors send them at a background rate while serving every call. Retrying them is the retry
  policy's job, and `ResilientRetry`'s retry budget bounds it; see [Retries and timeouts](retries-and-timeouts.md).

## AimdCore

`AimdCore` is the same rules as a pure state machine on a clock you pass in milliseconds: `try_acquire`
(admitted, queued or refused), `release`, `advance`, `withdraw` for a waiting attempt that gave up, and `snapshot` of
a key. `AimdLimiter` drives it with the runtime's clock and timers. Use `AimdCore` to drive the rules another way,
synchronously or shared across processes.

## Writing your own limiter

Implement `acquire` and a permit with `release`. `safe_headers` carry `retry-after`, `retry-after-ms`,
`x-ratelimit-*` and `anthropic-ratelimit-*` (remaining requests and tokens, reset times), and `usage` carries the
tokens an answer used, so a limiter can keep a budget of requests or tokens per key or per host. When the
limiter alone decides when to try again, pair it with `NoRetry`: every call then makes one attempt, and a `429`
returns `rate_limited` at once with its reason and `retry_after_seconds`.

## Example

This script wraps an `AimdLimiter` in a limiter of its own that prints what each attempt reports, then reads the key's
limit from the `AimdLimiter`.

```python
import asyncio
import os

from descoped_llm_client import (
    AimdLimiter, AttemptOutcome, CallInfo, CancellationToken, ClientOptions, Limiter, LlmRequest,
    Message, Operation, Permit, ProviderKind, openai,
)


class ReportingLimiter:
    """Admits through another limiter and prints what each attempt reports back."""

    def __init__(self, inner: Limiter) -> None:
        self._inner = inner

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        print(f"acquire operation={info.operation.value} model={info.model}")
        return ReportingPermit(await self._inner.acquire(info, cancel))


class ReportingPermit:
    def __init__(self, inner: Permit) -> None:
        self._inner = inner

    def release(self, outcome: AttemptOutcome) -> None:
        tokens = None if outcome.usage is None else outcome.usage.output_tokens
        error = None if outcome.error is None else outcome.error.kind
        print(
            f"release status={outcome.http_status} error={error} "
            f"retry_after_ms={outcome.retry_after_ms} output_tokens={tokens}"
        )
        self._inner.release(outcome)


async def main() -> None:
    aimd = AimdLimiter()
    options = ClientOptions(limiter=ReportingLimiter(aimd))
    request = LlmRequest(model="gpt-6.2-sol", messages=[Message.user("Ping")], max_tokens=32)
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
        options=options,
    ) as provider:
        response = await provider.dispatch(request)
    key = CallInfo(Operation.DISPATCH, "openai", ProviderKind.OPENAI, "gpt-6.2-sol")
    print(f"text={response.text} {aimd.snapshot(key)}")


asyncio.run(main())
```

Running it against the local loopback test server (`tck/server`) with scenario
`wire/openai-responses/retry-429-then-ok` (`429` with `Retry-After: 0`, then `200`) prints this output. The `429`
came with a delay hint, so the key's limit was cut from `64` by `hinted_decrease_factor` to `32`.

```text
acquire operation=dispatch model=gpt-6.2-sol
release status=429 error=rate_limited retry_after_ms=0 output_tokens=None
acquire operation=dispatch model=gpt-6.2-sol
release status=200 error=None retry_after_ms=None output_tokens=2
text=Pong AimdSnapshot(limit=32.0, in_flight=0, waiting=0, paused_until_ms=None)
```

## Next

- [Retries and timeouts](retries-and-timeouts.md) covers the attempt loop, the retry policies and the delay hint.
- [Observer](observer.md) reports each attempt's `queued_ms`, status and safe headers.
- [Errors](errors.md) describes `rate_limited` and its `limiter` reason.
- [Names across languages](names.md#retry-policy-and-limiter) lists every limiter name across all six languages.
