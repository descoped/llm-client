---
title: Structured output
description: >-
  Request schema-constrained JSON, validate a schema for several providers, parse strictly, and use tool coercion.
order: 10
section: Core
---

# Structured output

llm-client requests schema-constrained JSON through `ResponseFormat`, sends the schema unmodified, and parses JSON text
without stripping Markdown fences. When a provider lacks native structured outputs, callers can opt into tool coercion
explicitly.

## Response format

`ResponseFormat` is a closed two-variant union on `LlmRequest` (see [Requests](requests.md)):

- `auto` leaves the response format unconstrained. It is the default on every new request.
- `json_schema` has a `name` and a `schema` (a JSON Schema object) and requests JSON conforming to that schema.
  llm-client preserves the key order of `schema`, and models generate fields in that order, so put `reasoning` before
  `answer`. A Go `map` is unordered; see [Go](go.md) for the order-preserving forms.

The chat must advertise `structured_outputs`, or preflight fails with `capability_unsupported`. Preflight does not
validate the schema itself. Each provider supports its own subset of JSON Schema: OpenAI and Gemini accept `minimum` and
`maximum`, and Claude does not. A provider that rejects a schema returns HTTP `400`, which surfaces as a `status` error
with the provider's message (see [Errors](errors.md)).

## One schema for several providers

`validate_dialect` checks a schema against the JSON Schema subset that OpenAI, Anthropic and Gemini all support (the
[dialect](../glossary.md#dialect)). A schema that passes is portable across the three. The function never modifies the
schema, and llm-client never runs it implicitly. A schema passes when it follows these rules:

- **Root:** `"type": "object"`. Only the root can have `$defs`, `definitions`, `$schema` and `$id`.
- **Every node:** a JSON object with a `type`, an `enum`, an `anyOf` or a `$ref`.
- **`type`:** one of `object`, `array`, `string`, `integer`, `number`, `boolean` and `null`, or a list of them without
  duplicates. A list cannot contain both `object` and `array`.
- **Object:** `additionalProperties: false`, `properties`, and `required` listing every property exactly once. Declare
  an optional value as nullable, such as `"type": ["string", "null"]`. An object with no properties can omit `required`.
- **Array:** `items`, and optionally `minItems` of `0` or `1`.
- **String:** optionally `minLength`, `maxLength`, `pattern`, and a `format` of `date-time`, `time`, `date`, `duration`,
  `email`, `hostname`, `ipv4`, `ipv6` or `uuid`.
- **`pattern`:** no word boundary (`\b`, `\B`), no backreference (`\1`, `\k`), no Unicode property (`\p`, `\P`), and no
  group that starts with `(?` other than `(?:`.
- **`enum`:** a non-empty list of strings, numbers, booleans and `null`. A sibling `type` must be a single type name
  that every value matches.
- **`const`:** a single string, number, boolean or `null`, with a sibling `type` that it matches.
- **`anyOf`:** a non-empty list of nodes. Only annotations are allowed as sibling keywords.
- **`$ref`:** `#/$defs/<name>` or `#/definitions/<name>`, with no sibling keywords. The name can contain only ASCII
  letters, digits, `.`, `_` and `-`. A recursive `$ref` is rejected.
- **Annotations:** `title`, `description`, `default` and `examples`, on every node except one with a `$ref`.

Every other keyword is rejected, such as `minimum`, `maxItems`, `oneOf`, `allOf` and `not`. So is a keyword that does
not apply to the node's type, such as `items` on a string.

Declare a nullable `enum` as an `anyOf` with a `null` branch, because Claude rejects an `enum` with a sibling list of
types:

```json
{
  "anyOf": [
    { "type": "string", "enum": ["low", "high"] },
    { "type": "null" }
  ]
}
```

Some models limit the number of properties that use a list of types or an `anyOf`. Claude 5.5 and earlier accept 16 in
one request, strict tools included, and return HTTP `400` above that limit. In a schema with many optional values,
declare each as an array and use an empty array for an absent value, as in
`{ "type": "array", "items": { "type": "string", "enum": ["low", "high"] } }`.

A schema that passes contains only keywords that every vendor accepts, but not every vendor enforces each keyword.
Claude can return a string shorter than `minLength` or longer than `maxLength`, so validate lengths in the application.

The function does not check the size of a schema, because the limit differs between the models of one vendor. It also
does not check whether a `pattern` is a valid regular expression, or whether a node's constraints are satisfiable. When
a vendor rejects such a schema, the call fails with `status`.

On failure, `validate_dialect` reports the first `DialectViolation` in depth-first order, with `path` (an RFC 6901 JSON
Pointer, or `""` for the root) and `reason`. Properties and root `$defs` entries are traversed in code-point order of
their names, so every language reports the same violation regardless of key insertion order. Function tool schemas
follow separate strictness rules via `is_strict_conformant`; see [Tool use](tool-use.md).

## Strict JSON parsing

`LlmResponse.parse_json()` parses the text of the final answer strictly as JSON. A model that uses
[provider tools](provider-tools.md) can emit text before the JSON. The final answer therefore excludes
[commentary](responses.md#commentary-and-final-answer) and any text before the last `provider_tool` block that precedes
it. `response.text` includes all text.

`parse_json()` never strips Markdown code fences or surrounding prose. Empty text, fenced JSON, malformed JSON, or
numbers that overflow IEEE 754 double precision (such as `1e400`) fail closed with `LlmProviderError` kind `parse`. A
response with the finish reason [`malformed_output`](responses.md#malformed-output) also fails with `parse`, even when
its text is valid JSON.

In Go, `DecodeJSON(&dst)` decodes directly into a caller-supplied pointer; see [Names across languages](names.md) for
the name in each language.

## Example

The example validates a schema with `validate_dialect`, sends `ResponseFormatJsonSchema`, and parses the response with
`response.parse_json()`.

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

When a provider does not advertise `structured_outputs`, a model does not support it, or a provider rejects a schema
keyword, a request without user tools can use [tool coercion](../glossary.md#tool-coercion). llm-client never falls back
to tool coercion automatically.

`coerce_via_tool_use(name, description, schema)` returns a `(ToolDefinition, ToolChoice)` pair with `ToolChoice` forced
to `name` (see [Tool use](tool-use.md)). It does not validate the schema. Models that reject forced tool selection
return HTTP `400` (`status`); use `json_schema` for those models. After dispatch,
`extract_coerced_response(response, expected_name)` returns the JSON object `input` of the first `tool_use` block
matching `expected_name`.

Extraction fails closed with a closed three-variant `CoercionError` (see [Errors](errors.md) and
[Names across languages](names.md)):

| Variant | Fields | Meaning |
| --- | --- | --- |
| `no_tool_use_block` | *(none)* | The response contained no `tool_use` content block. |
| `tool_name_mismatch` | `expected`, `found` | The response contained `tool_use` blocks, none named `expected`; `found` is the name of the first one. |
| `malformed_output` | *(none)* | The response has the finish reason [`malformed_output`](responses.md#malformed-output); its blocks are not inspected. |
