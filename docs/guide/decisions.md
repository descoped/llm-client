---
title: Decisions
description: Ask typed questions about a state and get calibrated probabilities back from a decision model.
order: 16.5
section: Core
---

# Decisions

A decision model reads a state and returns calibrated probabilities for questions about it. The state is a text or a
JSON value, and on `openai` also images. The model writes no text. A provider that offers decisions gives out a
`Decider`, and one `decide` call asks every question of a request about one state.

| Kind | Route | Other calls |
|---|---|---|
| `system_one` | `POST /v1/systemone`: TypeSafe's System One decision protocol, at TypeSafe or a local server | `list_models` only |
| `openrouter` | `POST /decisions`: OpenRouter's decision models, with the same questions and answers | Chat and the kind's other calls |
| `openai` | `POST /v1/decisions`: OpenAI's Decisions API | Chat and the kind's other calls |

Every other kind has no decider.

## Example

This Python example triages a support ticket with three questions against a local Ollama server, which needs no key on
a loopback address.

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

Output from Ollama with `hf.co/ggml-org/Laya-GGUF:latest`, which sends no confidence for a yes/no question:

```text
complaint: yes 0.63, confidence absent
team: shipping (billing 0.01, shipping 0.91, returns 0.08), confidence 0.86
urgency: 1.01 (0.12, 0.74, 0.13), confidence 0.62
```

## Questions and answers

Every question has an `id`, the name its answer comes back under, and `instructions`, the question or the statement it
asks about the state. Answers come back one per question in the order asked; `response.answer(id)` finds one by id.

| Question kind | Fields | Answer kind | Answer fields |
|---|---|---|---|
| `yes_no` | `true_means`, `false_means` (optional): what a yes and a no mean | `yes_no` | `probability` of yes from `0` to `1`, `confidence` |
| `choice` | `options`: `ChoiceOption` with `name` and optional `description`, in order | `choice` | `choice` (the option picked), `probabilities` as `{ name, probability }` in the order of `options`, `confidence` |
| `score` | `levels`: the scale, lowest first, known by index `0` to `n - 1` | `score` | `score` from `0` to `n - 1`, possibly between two levels, `probabilities` in the order of `levels`, `confidence` |
| any | | `refused` | None: the provider declined this question, and the others may still be answered |

The order of `options` is kept on the wire, because it can change the answer. Every answer field is what the provider
sent and is absent when it sent none: llm-client computes no probability, pick, score, or confidence. `confidence` is a
different figure at each provider, so read it as its provider defines it.

Each answer and the response carry `vendor`: the fields the provider sent that no field names, as received. The response
also has `model`, the model the provider names when it names one, and `usage`: `input_tokens`, `output_tokens` and
`cached_input_tokens` when reported, and its own `vendor` for the usage fields no field names. `usage` is absent when
the provider reports no `input_tokens`. `upstream_route` is set by `openrouter` only: the settled cost and the receipt,
read as in [a chat response](responses.md#routing-metadata).

`DecisionRequest` takes `model`, `state`, `questions`, and optional `provider_options` (see [Provider
options](requests.md#provider-options)).

## State

| State kind | Fields | Meaning |
|---|---|---|
| `text` | `text` | A text |
| `json` | `value` | A JSON object or array, sent as JSON |
| `parts` | `parts`: a list of `text`, `json`, and `image` parts, in any order | Texts, JSON values, and images together; `openai` only |

An image part has a `MediaSource`, base64 data or an address, as [an image in a chat](requests.md#images-and-pdfs) has.
An image alone is a `parts` state with one part. This request asks `openai` about a photo and the order it belongs to:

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

`decider.capabilities()` returns `DecisionCapabilities`, which the provider kind decides, never a model name. Every
decider has all three question types, and every flag is set, except `yes_no_definitions` on `openai` and `state_parts`
on `system_one` and `openrouter`. A model may still not take a kind of question. The provider then says so in its
answer: `refused` for that question, or an error for the call, which on OpenRouter is a `400` that reads as `status`. A
model without decisions is a `404` from OpenAI, also `status`.

| Field | Meaning |
|---|---|
| `question_types` | The question kinds the wire has a form for |
| `yes_no_definitions` | Whether a `yes_no` question can carry `true_means` and `false_means`; `false` on `openai` |
| `state_json` | Whether a `json` state is sent as JSON; `false` means as its JSON text |
| `state_parts` | Whether a `parts` state can be sent; `true` on `openai` only |
| `refusal` | Whether the wire can answer a question with a refusal |

OpenAI has no field for what a yes and a no mean, so `decide` refuses a question that carries them. Put the meaning in
`instructions`, or ask a `choice` of two options with their descriptions.

## Request checks

`decide` refuses these with `configuration` before any network call, so a malformed request costs nothing:

- a blank `model`; a blank `text` state; a `json` state that is not an object or an array, holds a non-finite number,
  or is nested more than 64 levels deep;
- no questions; an `id` that is not 1 to 64 of `A`–`Z`, `a`–`z`, `0`–`9`, `_`, and `-`, or that repeats;
- blank `instructions`, `true_means`, `false_means`, option `name`, option `description`, or level;
- fewer than 2 or more than 255 options, or a repeated option name; fewer than 2 or more than 10 levels;
- a question kind, or `yes_no` definitions, that the capabilities lack;
- a `parts` state with no parts, or with a part that breaks the rule for its kind: a blank text, a JSON value refused as
  a state, or base64 data whose media type is not an image type;
- a `parts` state, on a decider without `state_parts`;
- on `openai`, a `json` state or part that is an array holding anything but objects;
- `provider_options` that cannot be merged into the request (see [Provider options](requests.md#provider-options));
- an unknown key in the request, its state, a question, or an option.

The limits of a model, such as its context or the options it takes, are not checked: the provider refuses what it does
not take. The pure function `check_decision_request` applies every rule but the last three. The provider applies the
`openai` rule and the one of `provider_options`, and an unknown key is refused when a request is read from its JSON
form.

## Errors

| Condition | Error |
|---|---|
| The answer has `truncated: true` | `context_exceeded`: the model did not read the whole state |
| An error text that says the state does not fit the model (TypeSafe, llama.cpp, Ollama, OpenAI, or a provider behind OpenRouter) | `context_exceeded` |
| A question without an answer, an answer to a question not asked, or an answer of the wrong kind | `parse` |
| A probability or `confidence` outside `0` to `1`, a `choice` that is no option, or a `score` outside the levels | `parse` |
| `probabilities` without exactly one entry per option or level, or not adding up to `1` within `0.02` | `parse` |
| An answer body nested more than 64 levels deep | `parse` |
| An image OpenAI cannot read or fetch (`400`) | `status` |
| HTTP `429` | `rate_limited` (`rate`; `quota` when OpenAI's error code says the credit or limit is spent) |
| HTTP `402` | `rate_limited` (`quota`; `rate` when OpenRouter says the account's running calls fill its budget) |
| HTTP `403` from OpenRouter for moderation | `filtered` |
| `408`, and any other `5xx`, `529` included | `transient` |
| Any other status | `status` |
| An `error` object in a `2xx` answer | [As an HTTP error with that body](errors.md#provider-error-variants) |

A server may also shorten a long state to fit the model without saying so. That answer looks like any other, and the
client cannot detect it. The full rules are in [the specification](../../spec/v0.3.md#76-decider-contract).

## Servers and credentials

`system_one` defaults to `https://api.typesafe.ai` and sends an `api_key` or an `oauth_bearer` credential as
`Authorization: Bearer`. On an exact loopback `base_url` it runs without a credential, so local servers that speak the
protocol, such as Ollama (`http://localhost:11434`) and llama.cpp's `llama-server`, work as they are. The `system_one`
direct factory takes an optional API key and a `base_url`; an OAuth token goes through `create_provider`.

An `openrouter` decider uses what the provider's chat uses: the `api_key`, the attribution headers, and the [provider
preferences](retries-and-timeouts.md#clientoptions) of `ClientOptions`. To run the example above there, build the
provider with `openrouter(api_key)` and name one of OpenRouter's decision models in `model`. An `openai` decider uses
the provider's `api_key` in the same way; the example runs there with `openai(api_key)`, a model such as `gpt-6-luna`,
and no `true_means`.

On `system_one`, `list_models` reads the `models` list of `GET /v1/models`, for each `name` only. TypeSafe and
`llama-server` send that list; Ollama sends only OpenAI's `data` list, which fails with `parse`.

## Cassettes and observer

A [cassette](cassettes.md) does not record `decide`: `RecordingProvider` passes its decider through, and
`ReplayProvider` has none. The [observer](observer.md) reports `decide` as its own operation with the response's token
counts, and `x-typesafe-request-id` is a [safe header](secrets.md#safe-headers-transport-errors-and-redirects). The
[OpenTelemetry](observer.md#opentelemetry) observers name the operation `decision`.

## Next

- [Names across languages](names.md#decisions) has the names in each language.
- [Errors](errors.md) lists every error kind.
- [Retries and timeouts](retries-and-timeouts.md) covers the attempt loop, which `decide` shares with `dispatch`.
