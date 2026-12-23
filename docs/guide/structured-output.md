---
title: Structured output
description: Request JSON that conforms to a schema, check a schema for several providers, parse strictly, and use tool coercion.
order: 10
section: Core
---

# Structured output

llm-client requests schema-constrained JSON through `ResponseFormat`, sends the schema as the caller wrote it, and
parses JSON text without stripping Markdown fences. When a provider lacks native structured outputs, callers can opt
into tool coercion explicitly.

## Response format

`ResponseFormat` is a closed two-variant union on `LlmRequest` (see [Requests](requests.md)):

- `auto` leaves the response format unconstrained. It is the default on every new request.
- `json_schema` takes `name` and `schema` (a JSON Schema object) and requests JSON conforming to that schema.
  Its keys are sent in the order given, and models write the fields in that order, so put `reasoning` before `answer`.
  A Go `map` has no order; see [Go](go.md) for the forms that keep it.

The chat must advertise `structured_outputs`, or preflight fails with `capability_unsupported`. The schema itself is not
checked before the call. Each provider takes its own subset of JSON Schema: OpenAI and Gemini accept `minimum` and
`maximum`, and Claude does not. A provider that refuses a schema answers with a `400`, which is a `status` error with
the provider's message (see [Errors](errors.md)).

## One schema for several providers

`validate_dialect` checks a schema against the JSON Schema subset that OpenAI, Anthropic and Gemini all take (the
[dialect](../glossary.md#dialect)). A schema that passes does not have to change with the provider. The function never
changes the schema, and no call runs it. A schema passes when it is built from the following and nothing else:

- **Root:** `"type": "object"`. Only the root may have `$defs`, `definitions`, `$schema` and `$id`.
- **Every node:** a JSON object with a `type`, an `enum`, an `anyOf` or a `$ref`.
- **`type`:** one of `object`, `array`, `string`, `integer`, `number`, `boolean` and `null`, or a list of them without a
  repeat. A list does not hold both `object` and `array`.
- **Object:** `additionalProperties: false`, `properties`, and `required` with every property in it once. Write a value
  that may be missing as `"type": ["string", "null"]`. An object with no properties may leave `required` out.
- **Array:** `items`, and `minItems` of `0` or `1`.
- **String:** `minLength`, `maxLength`, `pattern`, and a `format` of `date-time`, `time`, `date`, `duration`, `email`,
  `hostname`, `ipv4`, `ipv6` or `uuid`.
- **`pattern`:** no word boundary (`\b`, `\B`), no backreference (`\1`, `\k`), no Unicode property (`\p`, `\P`), and no
  group that starts with `(?` other than `(?:`.
- **`enum`:** a list of strings, numbers, booleans and `null` that is not empty. A `type` beside it is one name, and
  every value is of that type.
- **`const`:** one such value, with its `type` beside it.
- **`anyOf`:** a list of nodes that is not empty, and no other keyword beside it than the annotations.
- **`$ref`:** `#/$defs/<name>` or `#/definitions/<name>`, with no other keyword beside it. The name has only ASCII
  letters, digits, `.`, `_` and `-`. A recursive `$ref` is refused.
- **Annotations:** `title`, `description`, `default` and `examples`, everywhere except beside a `$ref`.

Every other keyword is refused, such as `minimum`, `maxItems`, `oneOf`, `allOf` and `not`. So is a keyword of a type the
node does not have, such as `items` on a string.

An `enum` whose value may be missing is an `anyOf` with a `null` branch, because Claude refuses an `enum` beside a list
of types:

```json
{
  "anyOf": [
    { "type": "string", "enum": ["low", "high"] },
    { "type": "null" }
  ]
}
```

Some models limit how many properties may be a list of types or an `anyOf`. Claude 5.5 and earlier take 16 in one
request, strict tools included, and answer more with a `400`. When a schema has many values that may be missing, make
each an array and let an empty array mean that there is no value, as in
`{ "type": "array", "items": { "type": "string", "enum": ["low", "high"] } }`.

A schema that passes has only keywords that every vendor accepts, but not every vendor enforces each of them: Claude can
answer with a string shorter than `minLength` or longer than `maxLength`. Check lengths in your own code.

The function does not check the size of a schema, because the limit differs between the models of one vendor. It also
does not check whether a `pattern` is a valid regular expression, or whether any value can meet all the keywords of a
node. A vendor that refuses such a schema answers with a `status` error.

On failure, `validate_dialect` reports the first depth-first `DialectViolation` with `path` (an RFC 6901 JSON Pointer,
or `""` for the root) and `reason`. Properties and root `$defs` entries are walked in code-point order of their names,
so every language reports the same violation regardless of key insertion order. Function tool schemas follow separate
strictness rules via `is_strict_conformant`; see [Tool use](tool-use.md).

## Strict JSON parsing

`LlmResponse.parse_json()` parses the text of the final answer strictly as JSON. A model that uses
[provider tools](provider-tools.md) can write text before it gives the JSON, so the final answer leaves out
[commentary](responses.md#commentary-and-final-answer) and any text before the last `provider_tool` block that comes
ahead of the answer. `response.text` still has all of it.

`parse_json()` never strips Markdown code fences or surrounding prose. Empty text, fenced JSON, malformed JSON, or
numbers that overflow IEEE 754 double precision (such as `1e400`) fail closed with `LlmProviderError` kind `parse`. So
does a response that finished with [`malformed_output`](responses.md#malformed-output), whatever its text is.

In Go, `DecodeJSON(&dst)` decodes directly into a caller-supplied pointer; see [Names across languages](names.md) for
every language spelling.

## Example

The example checks a schema with `validate_dialect`, sends `ResponseFormatJsonSchema`, and parses the reply
with `response.parse_json()`.

```python
import asyncio
import os

from descoped_llm_client import (
    LlmRequest,
    Message,
    ResponseFormatJsonSchema,
    openai,
    validate_dialect,
)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["city", "temp_c", "observed_at"],
    "properties": {
        "city": {"type": "string"},
        "temp_c": {"type": "integer"},
        "observed_at": {"type": "string", "format": "date-time"},
    },
}


async def main() -> None:
    validate_dialect(SCHEMA)

    request = LlmRequest(
        model="gpt-6-luna",
        messages=[Message.user("Report Oslo temperature in JSON.")],
        max_tokens=128,
        response_format=ResponseFormatJsonSchema(name="weather", schema=SCHEMA),
    )
    async with openai(
        os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
    ) as provider:
        chat = provider.chat()
        assert chat is not None
        response = await chat.dispatch(request)
        data = response.parse_json()
        print(data)


asyncio.run(main())
```

Recorded against a local loopback test server (`tck/server`) with `OPENAI_API_KEY=test-key` and `OPENAI_BASE_URL`
pointing at the session URL:

```text
{'city': 'Oslo', 'temp_c': 12, 'observed_at': '2026-05-01T08:00:00Z'}
```

## Opt-in tool coercion

When a provider does not advertise `structured_outputs`, a model does not support it, or a provider refuses a keyword
of the schema, callers with no user tools can opt into [tool coercion](../glossary.md#tool-coercion).
llm-client never falls back to tool coercion automatically.

`coerce_via_tool_use(name, description, schema)` returns a `(ToolDefinition, ToolChoice)` pair with `ToolChoice` forced
to `name` (see [Tool use](tool-use.md)). It does not check the schema. Models that reject forced tool
selection fail with HTTP `400` (`status`); use `json_schema` for those models. After dispatch,
`extract_coerced_response(response, expected_name)` returns the JSON object `input` of the first `tool_use` block
matching `expected_name`.

Extraction fails closed with a closed three-variant `CoercionError` (see [Errors](errors.md) and
[Names across languages](names.md)):

| Variant | Fields | Meaning |
| --- | --- | --- |
| `no_tool_use_block` | *(none)* | The response contained no `tool_use` content block. |
| `tool_name_mismatch` | `expected`, `found` | The response contained `tool_use` blocks, none named `expected`; `found` is the first name seen. |
| `malformed_output` | *(none)* | The response finished with [`malformed_output`](responses.md#malformed-output); its blocks were not read. |
