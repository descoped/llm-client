---
title: Limiters
description: Concurrency limiting with ClientOptions.limiter, the Limiter contract, AimdLimiter, and AimdCore.
order: 19
section: Reliability and security
---

# Limiters

The optional `ClientOptions.limiter` gates every HTTP attempt prior to dispatch and observes every attempt outcome. A
single limiter instance can be shared across calls and providers to coordinate concurrency and backoff across retries.
The [retry policy](retries-and-timeouts.md#retry-policies) decides whether to retry; the limiter decides when an
attempt may proceed.

## Limiter contract

```mermaid
sequenceDiagram
    participant Egress
    participant Limiter
    participant Vendor
    Egress->>Limiter: acquire(CallInfo, cancellation)
    Limiter-->>Egress: Permit (immediate or queued), or rejection
    Egress->>Vendor: HTTP attempt
    Vendor-->>Egress: Response or failure
    Egress->>Limiter: permit.release(AttemptOutcome)
```

`acquire` receives `CallInfo` (operation, profile ID, provider kind, model) and returns a `Permit` or an error. It may
block asynchronously, must abort immediately with `cancelled` when cancelled, and may reject with `rate_limited`
(`limiter`), terminating the call without invoking the retry policy. On completion, egress passes `AttemptOutcome`
(HTTP status, typed error, delay hint, [safe headers](secrets.md#safe-headers-transport-errors-and-redirects), and
token usage) to `permit.release`. Implementations must be concurrency-safe because one limiter can serve multiple
providers. An `LlmProviderError` from `acquire` propagates verbatim; any other exception or panic maps to `internal`,
and exceptions from `release` are ignored. Time spent in `acquire` is recorded as `queued_ms` on the
[observer](observer.md) event.

Every permit is released exactly once. Unary attempts release on parse completion or failure; streams release on
termination or failure, with early closure reported as `cancelled` alongside the `2xx` status.

`AttemptOutcome.usage` holds the token counts the provider reported in the attempt's `2xx` response, including when the
attempt failed or its stream was closed early. It is absent when the attempt received no `2xx` response. The counts of
an incomplete stream can be lower than the billed usage; see [Token usage of failed and abandoned
calls](observer.md#token-usage-of-failed-and-abandoned-calls).

## AimdLimiter

`AimdLimiter` maintains an additive-increase, multiplicative-decrease (AIMD) concurrency limit per key:
`(profile_id, model)` (`provider_model`, default; `list_models` keys on `profile_id`), or `profile_id` alone
(`provider`).

| Parameter | Default | Rule |
| --- | --- | --- |
| `initial_limit` | `64` | Must lie within `[min_limit, max_limit]`. Defaults to `64` independently of `max_limit`; when setting `max_limit < 64`, also set `initial_limit` or construction fails with `configuration` |
| `min_limit` | `2` | `>= 1`. For serial execution, set both `min_limit` and `initial_limit` to `1` |
| `max_limit` | `64` | `>= min_limit` |
| `decrease_factor` | `0.7` | `(0, 1)`; multiplier applied on `429` (`rate`) without a delay hint |
| `hinted_decrease_factor` | `0.5` | `(0, 1)`; multiplier applied on `429` (`rate`) with a delay hint |
| `max_pause` | `60 s` | Upper bound on pause duration derived from a delay hint |
| `max_queue_wait` | `60 s` | Maximum time an attempt may wait for admission |

- **Admission.** An attempt proceeds immediately when its key is unpaused and active in-flight attempts are below
  `floor(limit)`; additional attempts queue in FIFO order. An attempt queued for `max_queue_wait` is rejected with
  `rate_limited` (`limiter`). If the key's remaining pause exceeds `max_queue_wait`, the rejection is immediate.
  `retry_after_seconds` holds the remaining pause and is absent when the key is not paused.
- **Success (`2xx` response, no error).** After `floor(limit)` successes for a key since the last increase or decrease,
  `limit` increments by `1`, capped at `max_limit`. Intervening errors that do not decrease `limit` do not reset the
  success count.
- **Rate limit (`rate_limited` with reason `rate`).** Decreases `limit` once per overload epoch (preventing burst
  responses from compounding reductions), floored at `min_limit`. When a delay hint is present, the key pauses for the
  hint duration capped at `max_pause`.
- **Other outcomes (`transient`, `quota`, other errors, early stream closure).** Releases the concurrency slot without
  adjusting `limit`. `5xx` and overload responses reflect shared vendor capacity independent of caller concurrency and
  are handled by `ResilientRetry`'s retry budget; see [Retries and timeouts](retries-and-timeouts.md).

## AimdCore

`AimdCore` exposes the same AIMD state machine as a pure, caller-clocked structure driven by millisecond timestamps:
`try_acquire` (`admitted`, `queued`, or `refused`), `release`, `advance`, `withdraw` (for cancelled waiters), and
`snapshot`. `AimdLimiter` wraps `AimdCore` with runtime timers; use `AimdCore` directly for custom schedulers or
cross-process coordination.

## Custom limiters

Implement `acquire` and a `Permit` exposing `release`. `AttemptOutcome.safe_headers` provides `retry-after`,
`retry-after-ms`, `x-ratelimit-*`, and `anthropic-ratelimit-*` headers, while `AttemptOutcome.usage` reports token
counts, enabling request-rate or token-budget limiters per key or host. Pair a custom pacing limiter with `NoRetry`
when the limiter controls retry timing exclusively; each call then executes one attempt and surfaces `429` immediately
with its `reason` and `retry_after_seconds`.

## Example

This Python example wraps `AimdLimiter` in a delegating limiter that logs each attempt outcome, then inspects the key's
`AimdSnapshot`.

```python
import asyncio
import os

from descoped_llm_client import (
    AimdLimiter, AttemptOutcome, CallInfo, CancellationToken, ClientOptions, Limiter, LlmRequest,
    Message, Operation, Permit, ProviderKind, openai,
)


class ReportingLimiter:
    """Delegates admission to another limiter and prints each attempt's outcome."""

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
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)
    key = CallInfo(Operation.DISPATCH, "openai", ProviderKind.OPENAI, "gpt-6.2-sol")
    print(f"text={response.text} {aimd.snapshot(key)}")


asyncio.run(main())
```

Observed output against `tck/server` with scenario `wire/openai-responses/retry-429-then-ok` (`429` with
`Retry-After: 0`, then `200`). Because the `429` included a delay hint, the key's limit decreased from `64` to `32`
(`hinted_decrease_factor = 0.5`):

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
