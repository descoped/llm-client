---
title: Decisions
description: Evaluate typed questions about a state with a decision model that returns calibrated probabilities.
order: 16.5
section: Core
---

# Decisions

A decision model evaluates typed questions about a state and returns calibrated probabilities instead of generated text.
The state is text or a JSON value, and on `openai` also images. Supported providers expose a `Decider`, whose `decide`
method evaluates all questions of a request against one state in a single call.

| Provider kind | Endpoint | Other operations |
|---|---|---|
| `system_one` | `POST /v1/systemone`: TypeSafe's System One decision protocol, on TypeSafe or a local server | `list_models` only |
| `openrouter` | `POST /decisions`: OpenRouter's decision models, over the System One protocol | Chat and the kind's other operations |
| `openai` | `POST /v1/decisions`: OpenAI's Decisions API | Chat and the kind's other operations |

All other provider kinds return no decider.

## Example

This Python example triages a support ticket with three questions against a local Ollama server, which requires no
credential on a loopback address.

```python
import asyncio

from descoped_llm_client import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    RefusedAnswer,
    ScoreAnswer,
    ScoreQuestion,
    TextState,
    YesNoAnswer,
    YesNoQuestion,
    system_one,
)

REQUEST = DecisionRequest(
    model="hf.co/ggml-org/Laya-GGUF:latest",
    state=TextState("My parcel arrived with the screen cracked. I need a replacement before Friday."),
    questions=[
        YesNoQuestion(
            "complaint",
            "The customer is complaining.",
            true_means="The customer reports a fault or is unhappy.",
        ),
        ChoiceQuestion(
            "team",
            "Which team should handle this ticket?",
            [ChoiceOption("billing"), ChoiceOption("shipping"), ChoiceOption("returns")],
        ),
        ScoreQuestion("urgency", "How urgent is this ticket?", ["low", "medium", "high"]),
    ],
)


def show(value: float | None) -> str:
    return "absent" if value is None else f"{value:.2f}"


async def main() -> None:
    async with system_one(base_url="http://localhost:11434") as provider:
        decider = provider.decider()
        if decider is None:
            raise SystemExit("this provider has no decisions")
        response = await decider.decide(REQUEST)

    for answer in response.answers:
        match answer:
            case YesNoAnswer():
                print(f"{answer.id}: yes {show(answer.probability)}, confidence {show(answer.confidence)}")
            case ChoiceAnswer():
                spread = ", ".join(f"{p.name} {p.probability:.2f}" for p in answer.probabilities or ())
                print(f"{answer.id}: {answer.choice} ({spread}), confidence {show(answer.confidence)}")
            case ScoreAnswer():
                spread = ", ".join(f"{p:.2f}" for p in answer.probabilities or ())
                print(f"{answer.id}: {show(answer.score)} ({spread}), confidence {show(answer.confidence)}")
            case RefusedAnswer():
                print(f"{answer.id}: refused")


asyncio.run(main())
```

Output from Ollama with `hf.co/ggml-org/Laya-GGUF:latest`, which returns no `confidence` for `yes_no` questions:

```text
complaint: yes 0.63, confidence absent
team: shipping (billing 0.01, shipping 0.91, returns 0.08), confidence 0.86
urgency: 1.01 (0.12, 0.74, 0.13), confidence 0.62
```

## Questions and answers

Every question has an `id`, which identifies its answer, and `instructions`, the question or statement to evaluate
against the state. The response contains one answer per question in request order; `response.answer(id)` looks up an
answer by id.

| Question kind | Fields | Answer kind | Answer fields |
|---|---|---|---|
| `yes_no` | `true_means`, `false_means` (optional): definitions of a yes and a no | `yes_no` | `probability` of yes from `0` to `1`, `confidence` |
| `choice` | `options`: ordered `ChoiceOption` list, each with `name` and optional `description` | `choice` | `choice` (the selected option), `probabilities` as `{ name, probability }` in the order of `options`, `confidence` |
| `score` | `levels`: ordered scale, lowest first, indexed `0` to `n - 1` | `score` | `score` from `0` to `n - 1`, possibly fractional, `probabilities` in the order of `levels`, `confidence` |
| any | | `refused` | None: the provider declined this question; other questions may still be answered |

The wire request preserves the order of `options`, because the order can change the answer. Every answer field holds the
value the provider returned and is absent when it returned none: llm-client computes no probability, choice, score, or
confidence. Each provider defines `confidence` differently; interpret it according to the provider's documentation.

| `DecisionResponse` field | Meaning |
|---|---|
| `answers` | One answer per question, in request order |
| `model` | Model identifier, when reported by the provider |
| `usage` | `input_tokens`, `output_tokens` and `cached_input_tokens` when reported, and `vendor`; absent when the provider does not report `input_tokens` |
| `upstream_route` | `openrouter` only: settled cost and provider receipt; see [Routing metadata](responses.md#routing-metadata) |
| `vendor` | Response fields without a typed equivalent, verbatim |

Each answer and `usage` also carry `vendor`, with their own unmapped provider fields.

`DecisionRequest` has the fields `model`, `state`, `questions`, and optional `provider_options` (see [Provider
options](requests.md#provider-options)).

## State

| State kind | Fields | Meaning |
|---|---|---|
| `text` | `text` | Plain text |
| `json` | `value` | A JSON object or array, sent as JSON |
| `parts` | `parts`: a list of `text`, `json`, and `image` parts, in any order | Text, JSON values, and images combined; `openai` only |

An image part has a `MediaSource`, either base64 data or a URL, like [image input in chat](requests.md#images-and-pdfs).
To send only an image, use a `parts` state with one part. This request asks `openai` whether a photo matches its order:

```python
import base64
from pathlib import Path

from descoped_llm_client import (
    Base64Source,
    DecisionRequest,
    ImagePart,
    JsonPart,
    PartsState,
    YesNoQuestion,
)

photo = base64.b64encode(Path("parcel.png").read_bytes()).decode()
request = DecisionRequest(
    model="gpt-6-luna",
    state=PartsState([
        ImagePart(Base64Source("image/png", photo)),
        JsonPart({"ordered": "a red square"}),
    ]),
    questions=[YesNoQuestion("matches", "The picture shows what was ordered.")],
)
```

## Capabilities

`decider.capabilities()` returns `DecisionCapabilities`, which depends on the provider kind, never on the model name.
Every decider supports all three question kinds. Every flag is `true`, except `yes_no_definitions` on `openai` and
`state_parts` on `system_one` and `openrouter`.

| Field | Meaning |
|---|---|
| `question_types` | Question kinds the wire format supports |
| `yes_no_definitions` | Whether a `yes_no` question can carry `true_means` and `false_means`; `false` on `openai` |
| `state_json` | Whether a `json` state is sent as JSON; `false` means it is sent as serialized JSON text |
| `state_parts` | Whether the wire format supports a `parts` state; `true` on `openai` only |
| `refusal` | Whether the wire format can represent a refused question |

Individual models may not support every question kind. The provider then returns `refused` for that question or an error
for the call; on OpenRouter the error is HTTP `400` (`status`). OpenAI returns HTTP `404` (`status`) for a model without
decision support.

OpenAI has no wire field for yes/no definitions, so `decide` rejects a question that sets `true_means` or `false_means`.
Put the definitions in `instructions`, or use a `choice` question with two options and their descriptions.

## Preflight validation

`decide` rejects these requests with `configuration` before any network call, so a malformed request costs nothing:

- a blank `model`; a blank `text` state; a `json` state that is not an object or an array, contains a non-finite number,
  or exceeds the maximum nesting depth of 64 levels;
- no questions; an `id` that is not 1 to 64 characters from `A`–`Z`, `a`–`z`, `0`–`9`, `_`, and `-`; a duplicate `id`;
- blank `instructions`, `true_means`, `false_means`, option `name`, option `description`, or level;
- fewer than 2 or more than 255 options, or a duplicate option name; fewer than 2 or more than 10 levels;
- a question kind, or `yes_no` definitions, that `capabilities()` does not advertise;
- a `parts` state with no parts, or with an invalid part: blank text, a JSON value that is invalid as a `json` state, or
  base64 data whose media type is not an image type;
- a `parts` state on a decider without `state_parts`;
- on `openai`, a `json` state or part that is an array with any element that is not an object;
- `provider_options` that cannot be merged into the request (see [Provider options](requests.md#provider-options));
- an unknown key in the request, its state, a question, or an option.

Model limits, such as the context window or the supported number of options, are not validated locally; the provider
rejects requests that exceed them. The pure function `check_decision_request` applies every rule except the last three.
The adapter applies the `openai` array rule and the `provider_options` rule. Unknown keys are rejected when a request is
decoded from JSON.

## Errors

| Condition | Error |
|---|---|
| A `system_one` or `openrouter` response with `truncated: true` | `context_exceeded`: the model evaluated an incomplete state |
| An error message that reports a state larger than the model's limit (TypeSafe, llama.cpp, Ollama, OpenAI, or a provider behind OpenRouter) | `context_exceeded` |
| A missing answer, an answer to a question not in the request, or an answer of the wrong kind | `parse` |
| A probability or `confidence` outside `0` to `1`, a `choice` that matches no option, or a `score` outside the level range | `parse` |
| `probabilities` without exactly one entry per option or level, or with a sum that differs from `1` by more than `0.02` | `parse` |
| A response body that exceeds the maximum nesting depth of 64 levels | `parse` |
| An image OpenAI cannot read or fetch (HTTP `400`) | `status` |
| HTTP `429` | `rate_limited` (`rate`; `quota` when OpenAI's error code reports an exhausted credit, spend, or billing limit) |
| HTTP `402` | `rate_limited` (`quota`; `rate` when OpenRouter reports that in-flight requests exhaust the account's budget) |
| HTTP `403` moderation error from OpenRouter | `filtered` |
| HTTP `408`, and any other `5xx`, including `529` | `transient` |
| Any other HTTP error status | `status` |
| An `error` object in a `2xx` response | [Mapped as an HTTP error with that body](errors.md#provider-error-variants) |

A server may also truncate a long state without reporting it, which the client cannot detect. The full rules are in
[the specification](../../spec/v0.3.md#76-decider-contract).

## Servers and credentials

`system_one` defaults to `https://api.typesafe.ai` and sends an `api_key` or an `oauth_bearer` credential as
`Authorization: Bearer`. An exact loopback `base_url` requires no credential, so local servers that implement the
protocol, such as Ollama (`http://localhost:11434`) and llama.cpp's `llama-server`, need only a `base_url`. The
`system_one` direct factory accepts an optional API key and a `base_url`; an OAuth token requires `create_provider`.

An `openrouter` decider shares the chat's `api_key`, attribution headers, and [provider
preferences](retries-and-timeouts.md#clientoptions) from `ClientOptions`. An `openai` decider shares the chat's
`api_key`. To run the example above on either provider, change the factory and the model:

- **OpenRouter:** `openrouter(api_key)`, with one of OpenRouter's decision models as `model`.
- **OpenAI:** `openai(api_key)`, with a model such as `gpt-6-luna` and without `true_means`.

On `system_one`, `list_models` reads only the `name` of each entry in the `models` array of `GET /v1/models`. TypeSafe
and `llama-server` return that array; Ollama returns only OpenAI's `data` array, which fails with `parse`.

## Cassettes and observer

[Cassettes](cassettes.md) do not record `decide`: `RecordingProvider` returns the decider of the wrapped provider
unchanged, and `ReplayProvider` returns none. The [observer](observer.md) reports `decide` as a separate operation with
the response's token counts, and the [OpenTelemetry](observer.md#opentelemetry) observers name the operation `decision`.
`x-typesafe-request-id` is a [safe header](secrets.md#safe-headers-transport-errors-and-redirects).

## Next

- [Names across languages](names.md#decisions) lists the names in each language.
- [Errors](errors.md) lists every error kind.
- [Retries and timeouts](retries-and-timeouts.md) covers the attempt loop, which `decide` shares with `dispatch`.
