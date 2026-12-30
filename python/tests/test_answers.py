"""What a 2xx answer is read as (spec §7) where no provider documents the input.

The TCK has cases for the inputs that a provider documents.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from decimal import localcontext
from typing import Any

import pytest

from descoped_llm_client import (
    ApiKeyCredential,
    AttemptEndEvent,
    AttemptOutcome,
    CallEndEvent,
    CallInfo,
    CallOutcome,
    CancellationToken,
    ClientOptions,
    LlmProviderError,
    LlmRequest,
    LlmResponse,
    Message,
    MessageDeltaChunk,
    Permit,
    Provider,
    ProviderKind,
    ProviderProfile,
    ProviderProfileParams,
    SpeechChunk,
    StreamingChunk,
    ThinkingBlock,
    TokenUsage,
    ToolUseBlock,
    collect_stream,
    create_provider,
)
from descoped_llm_client.adapters._common import merge_counts
from descoped_llm_client.adapters.openai_chat import _format_decimal_cost
from descoped_llm_client.error import ParseErrorDetail, StatusErrorDetail, TransientErrorDetail

# Name, kind, whether it is a stream, the body or one event a line, and what the call gives.
CASES: list[tuple[str, str, bool, str, str]] = [
    ("a body that is null", "openai_compatible", False, "null", "parse"),
    (
        "an event that is null",
        "openai_compatible",
        True,
        'null\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body that is a list", "openai_compatible", False, "[]", "parse"),
    (
        "an event that is a list",
        "openai_compatible",
        True,
        '[]\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body that is a string", "openai_compatible", False, '"x"', "parse"),
    (
        "an event that is a string",
        "openai_compatible",
        True,
        '"x"\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body without an answer", "openai_compatible", False, '{"id":"x"}', "parse"),
    ("a body that is null", "openrouter", False, "null", "parse"),
    (
        "an event that is null",
        "openrouter",
        True,
        'null\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body that is a list", "openrouter", False, "[]", "parse"),
    (
        "an event that is a list",
        "openrouter",
        True,
        '[]\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body that is a string", "openrouter", False, '"x"', "parse"),
    (
        "an event that is a string",
        "openrouter",
        True,
        '"x"\n{"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    ("a body without an answer", "openrouter", False, '{"id":"x"}', "parse"),
    ("a body that is null", "openai", False, "null", "parse"),
    (
        "an event that is null",
        "openai",
        True,
        'null\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    ("a body that is a list", "openai", False, "[]", "parse"),
    (
        "an event that is a list",
        "openai",
        True,
        '[]\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    ("a body that is a string", "openai", False, '"x"', "parse"),
    (
        "an event that is a string",
        "openai",
        True,
        '"x"\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    ("a body without an answer", "openai", False, '{"id":"x"}', "parse"),
    ("a body that is null", "gemini", False, "null", "parse"),
    (
        "an event that is null",
        "gemini",
        True,
        'null\n{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":"STOP"}]}',
        "parse",
    ),
    ("a body that is a list", "gemini", False, "[]", "parse"),
    (
        "an event that is a list",
        "gemini",
        True,
        '[]\n{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":"STOP"}]}',
        "parse",
    ),
    ("a body that is a string", "gemini", False, '"x"', "parse"),
    (
        "an event that is a string",
        "gemini",
        True,
        '"x"\n{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":"STOP"}]}',
        "parse",
    ),
    ("a body without an answer", "gemini", False, '{"id":"x"}', "parse"),
    ("a body that is null", "anthropic", False, "null", "parse"),
    (
        "an event that is null",
        "anthropic",
        True,
        'null\n{"type":"message_start","message":{"model":"m"}}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n{"type":"message_stop"}',
        "parse",
    ),
    ("a body that is a list", "anthropic", False, "[]", "parse"),
    (
        "an event that is a list",
        "anthropic",
        True,
        '[]\n{"type":"message_start","message":{"model":"m"}}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n{"type":"message_stop"}',
        "parse",
    ),
    ("a body that is a string", "anthropic", False, '"x"', "parse"),
    (
        "an event that is a string",
        "anthropic",
        True,
        '"x"\n{"type":"message_start","message":{"model":"m"}}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n{"type":"message_stop"}',
        "parse",
    ),
    ("a body without an answer", "anthropic", False, '{"id":"x"}', "parse"),
    (
        "an error object without a message",
        "openai_compatible",
        False,
        '{"error":{"type":"server_error"}}',
        "transient - server_error: upstream stream error",
    ),
    (
        "an error event without a message",
        "openai_compatible",
        True,
        '{"error":{"type":"server_error"}}',
        "transient - server_error: upstream stream error",
    ),
    (
        "an error object without a message",
        "openrouter",
        False,
        '{"error":{"code":502}}',
        "transient 502 upstream stream error",
    ),
    (
        "an error event without a message",
        "openrouter",
        True,
        '{"error":{"code":502}}',
        "transient 502 upstream stream error",
    ),
    (
        "an error object without a message",
        "openai",
        False,
        '{"type":"error","error":{"type":"server_error"}}',
        "transient - server_error: upstream stream error",
    ),
    (
        "an error event without a message",
        "openai",
        True,
        '{"type":"error","error":{"type":"server_error"}}',
        "transient - server_error: upstream stream error",
    ),
    (
        "an error object without a message",
        "gemini",
        False,
        '{"error":{"code":503}}',
        "transient 503 upstream stream error",
    ),
    (
        "an error event without a message",
        "gemini",
        True,
        '{"error":{"code":503}}',
        "transient 503 upstream stream error",
    ),
    (
        "an error object without a message",
        "anthropic",
        False,
        '{"type":"error","error":{"type":"api_error"}}',
        "transient 500 api_error: upstream stream error",
    ),
    (
        "an error event without a message",
        "anthropic",
        True,
        '{"type":"error","error":{"type":"api_error"}}',
        "transient 500 api_error: upstream stream error",
    ),
    (
        "an error object without a type, in a stream",
        "openai",
        True,
        '{"error":{"type":"server_error","message":"busy"}}',
        "transient - server_error: busy",
    ),
    (
        "an error object without a type, in a stream",
        "anthropic",
        True,
        '{"error":{"type":"overloaded_error","message":"busy"}}',
        "transient 529 overloaded_error: busy",
    ),
    (
        "an error code that is no error status",
        "openai_compatible",
        False,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status, in a stream",
        "openai_compatible",
        True,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status",
        "openrouter",
        False,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status, in a stream",
        "openrouter",
        True,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status",
        "openai",
        False,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status, in a stream",
        "openai",
        True,
        '{"type":"error","error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status",
        "gemini",
        False,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status, in a stream",
        "gemini",
        True,
        '{"error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status",
        "anthropic",
        False,
        '{"type":"error","error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "an error code that is no error status, in a stream",
        "anthropic",
        True,
        '{"type":"error","error":{"code":1234,"message":"boom"}}',
        "status - boom",
    ),
    (
        "a finished response with an error that is null",
        "openai",
        False,
        '{"status":"completed","error":null,"output":[]}',
        "ok end_turn -/- []",
    ),
    (
        "context_length_exceeded without a code",
        "openrouter",
        False,
        '{"error":{"message":"too long","metadata":{"error_type":"context_length_exceeded"}}}',
        "context_exceeded",
    ),
    (
        "context_length_exceeded without a code, in a stream",
        "openrouter",
        True,
        '{"error":{"message":"too long","metadata":{"error_type":"context_length_exceeded"}}}',
        "context_exceeded",
    ),
    (
        "an error object in a body",
        "gemini",
        False,
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "an error object in a body",
        "anthropic",
        False,
        '{"type":"error","error":{"type":"overloaded_error","message":"busy"}}',
        "transient 529 overloaded_error: busy",
    ),
    (
        "an error object in a body",
        "openai",
        False,
        '{"error":{"code":"server_error","message":"busy"}}',
        "transient - server_error: busy",
    ),
    (
        "an empty list of choices",
        "openai_compatible",
        False,
        '{"choices":[]}',
        "parse",
    ),
    ("an empty output", "openai", False, '{"output":[]}', "ok end_turn -/- []"),
    (
        "an empty content",
        "anthropic",
        False,
        '{"content":[],"stop_reason":"end_turn"}',
        "ok end_turn -/- []",
    ),
    (
        "a cut-off answer whose text has an input",
        "anthropic",
        False,
        '{"content":[{"type":"text","text":"a","input":null}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [text]",
    ),
    (
        "a cut-off answer whose empty text has an input",
        "anthropic",
        False,
        '{"content":[{"type":"text","text":"a"},{"type":"text","text":"","input":{}}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [text]",
    ),
    (
        "a cut-off answer that is an empty text with an input",
        "anthropic",
        False,
        '{"content":[{"type":"text","text":"","input":{}}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- []",
    ),
    (
        "a choice that is null",
        "openai_compatible",
        False,
        '{"choices":[null]}',
        "parse",
    ),
    (
        "a choice without a message",
        "openai_compatible",
        False,
        '{"choices":[{"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a choice whose message is null",
        "openai_compatible",
        False,
        '{"choices":[{"message":null,"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a choice that is null",
        "openrouter",
        False,
        '{"choices":[null]}',
        "parse",
    ),
    (
        "a choice without a message",
        "openrouter",
        False,
        '{"choices":[{"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a choice whose message is null",
        "openrouter",
        False,
        '{"choices":[{"message":null,"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a text part without a text",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"message","content":[{"type":"output_text"}]}]}',
        "parse",
    ),
    (
        "a text part whose text is an object",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":{"value":"a"}}]}]}',
        "parse",
    ),
    (
        "a text block without a text",
        "anthropic",
        False,
        '{"content":[{"type":"text"}],"stop_reason":"end_turn"}',
        "parse",
    ),
    (
        "a text block whose text is an object",
        "anthropic",
        False,
        '{"content":[{"type":"text","text":{"value":"a"}}],"stop_reason":"end_turn"}',
        "parse",
    ),
    ("a prompt feedback without candidates", "gemini", False, '{"promptFeedback":{}}', "parse"),
    (
        "a null usageMetadata after a count",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}\n{"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":null}',
        "ok end_turn 5/2 [text]",
    ),
    (
        "a message_delta with null usage",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":null}\n{"type":"message_stop"}',
        "ok end_turn 7/1 []",
    ),
    (
        "a message_delta with no usage",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n{"type":"message_stop"}',
        "ok end_turn 7/1 []",
    ),
    (
        "a call without any id",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"function_call","name":"f","arguments":"{}","status":"completed"}]}',
        "ok tool_use -/- [tool_use openai-call:*]",
    ),
    (
        "a call without any id, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use openai-call:*]",
    ),
    (
        "a call with only an item id",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"function_call","name":"f","arguments":"{}","status":"completed","id":"fc_1"}]}',
        "ok tool_use -/- [tool_use fc_1]",
    ),
    (
        "a call with only an item id, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed","id":"fc_1"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed","id":"fc_1"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use fc_1]",
    ),
    (
        "a call of the computer with only an item id",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"computer_call","id":"cu_1","status":"completed","actions":[]}]}',
        "ok tool_use -/- [tool_use cu_1]",
    ),
    (
        "a call of the computer with only an item id, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"computer_call","id":"cu_1","status":"completed","actions":[]}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"computer_call","id":"cu_1","status":"completed","actions":[]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use cu_1]",
    ),
    (
        "a call of the computer without any id",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"computer_call","status":"completed","actions":[]}]}',
        "ok tool_use -/- [tool_use openai-call:*]",
    ),
    (
        "a call of the computer without any id, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"computer_call","status":"completed","actions":[]}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"computer_call","status":"completed","actions":[]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use openai-call:*]",
    ),
    (
        "a call that ends after its response, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"in_progress","call_id":"c"}}\n{"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}\n{"type":"response.completed","response":{"status":"completed"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed","call_id":"c"}}',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "a text whose item ends twice, in a stream",
        "openai",
        True,
        '{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"a"}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"message","status":"completed","content":[{"type":"output_text","text":"a"}]}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"message","status":"completed","content":[{"type":"output_text","text":"a"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [text]",
    ),
    (
        "an index that is negative, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{"}}]}}]}\n{"choices":[{"delta":{"tool_calls":[{"index":-1,"function":{"arguments":"}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok tool_use -/- [tool_use a]",
    ),
    (
        "an index that is negative, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"a","name":"f","input":{}}}\n{"type":"content_block_delta","index":-1,"delta":{"type":"input_json_delta","partial_json":"{}"}}\n{"type":"content_block_stop","index":-1}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}\n{"type":"message_stop"}',
        "ok tool_use -/- [tool_use a]",
    ),
    (
        "a provider tool item that was never added",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"web_search_call","id":"ws_1","status":"completed"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "an id before the name is not another call's",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"}]}}]}\n{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"g","arguments":"{}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok tool_use -/- [tool_use chat-call:*]",
    ),
    (
        "an id and no name is no call",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"}]}}]}\n{"choices":[{"delta":{},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- []",
    ),
    (
        "adjacent thinking blocks without signatures",
        "anthropic",
        False,
        '{"content":[{"type":"thinking","thinking":"a","signature":""},{"type":"thinking","thinking":"b","signature":""}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}',
        "ok end_turn 7/2 [thinking, thinking]",
    ),
    (
        "adjacent thinking blocks without signatures, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"a"}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":"","signature":""}}\n{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"b"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok end_turn 7/2 [thinking, thinking]",
    ),
    (
        "adjacent thinking blocks with only signatures",
        "anthropic",
        False,
        '{"content":[{"type":"thinking","thinking":"","signature":"s"},{"type":"thinking","thinking":"","signature":"t"}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}',
        "ok end_turn 7/2 [thinking, thinking]",
    ),
    (
        "adjacent thinking blocks with only signatures, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"s"}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":"","signature":""}}\n{"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"t"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok end_turn 7/2 [thinking, thinking]",
    ),
    (
        "a thinking block with nothing in it",
        "anthropic",
        False,
        '{"content":[{"type":"thinking","thinking":"","signature":""}],"stop_reason":"end_turn"}',
        "ok end_turn -/- []",
    ),
    (
        "a thinking block with nothing in it, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok end_turn 7/2 []",
    ),
    (
        "arguments that are an object (tool_calls)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":{"x":1}}}]},"finish_reason":"tool_calls"}]}',
        "parse",
    ),
    (
        "arguments that are an object, in a stream (tool_calls)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":{"x":1}}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are an object (length)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":{"x":1}}}]},"finish_reason":"length"}]}',
        "parse",
    ),
    (
        "arguments that are an object, in a stream (length)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":{"x":1}}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"length"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are an object (completed)",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"function_call","name":"f","arguments":{"x":1},"status":"completed","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are an object, in a stream (completed)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":{"x":1},"status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that are an object (incomplete)",
        "openai",
        False,
        '{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":{"x":1},"status":"incomplete","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are an object, in a stream (incomplete)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"incomplete","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":{"x":1},"status":"incomplete","call_id":"c"}}\n{"type":"response.incomplete","response":{"status":"incomplete"}}',
        "parse",
    ),
    (
        "an arguments delta that is an object",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed"}}\n{"type":"response.function_call_arguments.delta","output_index":0,"delta":{"x":1}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that are a number (tool_calls)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":1}}]},"finish_reason":"tool_calls"}]}',
        "parse",
    ),
    (
        "arguments that are a number, in a stream (tool_calls)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":1}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are a number (length)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":1}}]},"finish_reason":"length"}]}',
        "parse",
    ),
    (
        "arguments that are a number, in a stream (length)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":1}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"length"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are a number (completed)",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"function_call","name":"f","arguments":1,"status":"completed","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are a number, in a stream (completed)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":1,"status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that are a number (incomplete)",
        "openai",
        False,
        '{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":1,"status":"incomplete","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are a number, in a stream (incomplete)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"incomplete","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":1,"status":"incomplete","call_id":"c"}}\n{"type":"response.incomplete","response":{"status":"incomplete"}}',
        "parse",
    ),
    (
        "an arguments delta that is a number",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed"}}\n{"type":"response.function_call_arguments.delta","output_index":0,"delta":1}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that are a list (tool_calls)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":[]}}]},"finish_reason":"tool_calls"}]}',
        "parse",
    ),
    (
        "arguments that are a list, in a stream (tool_calls)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":[]}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are a list (length)",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":[]}}]},"finish_reason":"length"}]}',
        "parse",
    ),
    (
        "arguments that are a list, in a stream (length)",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":[]}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"length"}]}\n[DONE]',
        "parse",
    ),
    (
        "arguments that are a list (completed)",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"function_call","name":"f","arguments":[],"status":"completed","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are a list, in a stream (completed)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":[],"status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that are a list (incomplete)",
        "openai",
        False,
        '{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":[],"status":"incomplete","call_id":"c"}]}',
        "parse",
    ),
    (
        "arguments that are a list, in a stream (incomplete)",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"incomplete","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":[],"status":"incomplete","call_id":"c"}}\n{"type":"response.incomplete","response":{"status":"incomplete"}}',
        "parse",
    ),
    (
        "an arguments delta that is a list",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed"}}\n{"type":"response.function_call_arguments.delta","output_index":0,"delta":[]}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "a partial_json that is an object",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "a partial_json that is a number",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":1}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "an input that is a list, at the start of its block",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":[]}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "a null partial_json and a null input",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":null}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":null}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok tool_use 7/2 [tool_use t]",
    ),
    (
        "null arguments",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":null}}]},"finish_reason":"tool_calls"}]}',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "null arguments, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":null}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "a piece for a call that has ended",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":"{}"}}]}}]}\n{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"d","function":{"name":"f","arguments":"{}"}}]}}]}\n{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "parse",
    ),
    (
        "a piece after the finish",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":"{}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}\n[DONE]',
        "parse",
    ),
    (
        "a piece for a call that never started",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "parse",
    ),
    (
        "an empty piece for a call that has ended",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"f","arguments":"{}"}}]}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":""}}]}}]}\n[DONE]',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "a call without a name that has arguments",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
        "parse",
    ),
    (
        "a content that is a number",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":7},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a content that is a number, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":7},"finish_reason":null}]}\n[DONE]',
        "parse",
    ),
    (
        "a content that is an object",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":{"text":"a"}},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a content that is an object, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":{"text":"a"}},"finish_reason":null}]}\n[DONE]',
        "parse",
    ),
    (
        "a content that is a boolean",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":true},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a content that is a boolean, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":true},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    (
        "a content that is an empty list",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[]},"finish_reason":"stop"}]}',
        "ok end_turn -/- []",
    ),
    (
        "a content that is an empty list, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- []",
    ),
    (
        "a part whose type is empty",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":""}]},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a part whose type is empty, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":""}]},"finish_reason":"stop"}]}\n[DONE]',
        "parse",
    ),
    (
        "reasoning beside a thinking part",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"reasoning_content":"a","content":[{"type":"thinking","thinking":[{"type":"text","text":"b"}]},{"type":"text","text":"c"}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [thinking, text]",
    ),
    (
        "reasoning beside a thinking part, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"reasoning_content":"a","content":[{"type":"thinking","thinking":[{"type":"text","text":"b"}]},{"type":"text","text":"c"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [thinking, text]",
    ),
    (
        "a refusal beside a text part",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"refusal":"No.","content":[{"type":"text","text":"a"}]},"finish_reason":"stop"}]}',
        "ok filtered -/- [text, text]",
    ),
    (
        "a refusal beside a text part, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"refusal":"No.","content":[{"type":"text","text":"a"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok filtered -/- [text, text]",
    ),
    (
        "a thinking part with neither text nor signature",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":"thinking","thinking":[]},{"type":"text","text":"a"}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [text]",
    ),
    (
        "a thinking part with neither text nor signature, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[]},{"type":"text","text":"a"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [text]",
    ),
    (
        "two thinking parts with only a signature",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":"thinking","thinking":[],"signature":"s"},{"type":"thinking","thinking":[],"signature":"t"}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [thinking, thinking]",
    ),
    (
        "two thinking parts with only a signature, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[],"signature":"s"},{"type":"thinking","thinking":[],"signature":"t"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [thinking, thinking]",
    ),
    (
        "a thinking part whose thinking is a string",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":"thinking","thinking":"a"}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thinking part whose thinking is a string, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":"thinking","thinking":"a"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thinking part without thinking",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":"thinking"}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thinking part without thinking, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":"thinking"}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thinking part with a text entry without text",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":[{"type":"thinking","thinking":[{"type":"text"}]}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thinking part with a text entry without text, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":[{"type":"thinking","thinking":[{"type":"text"}]}]},"finish_reason":"stop"}]}\n[DONE]',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a tool call that is no JSON object",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"tool_calls":["x"]},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a tool call that is no JSON object, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":["x"]},"finish_reason":null}]}\n[DONE]',
        "parse",
    ),
    (
        "a tool call that is null",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"tool_calls":[null]},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a tool call that is null, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[null]},"finish_reason":null}]}\n[DONE]',
        "parse",
    ),
    (
        "a function that is no JSON object",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"tool_calls":[{"id":"c","function":"f"}]},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a function that is no JSON object, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"tool_calls":[{"id":"c","function":"f"}]},"finish_reason":null}]}\n[DONE]',
        "parse",
    ),
    (
        "a tool call without a function",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"tool_calls":[{"id":"c"}]},"finish_reason":"stop"}]}',
        "parse",
    ),
    (
        "a tool call whose type is empty",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"tool_calls":[{"id":"c","type":"","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "a call without a name and arguments",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{}}]},"finish_reason":"stop"}]}',
        "ok end_turn -/- []",
    ),
    (
        "a delta for a call that has ended",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{}","status":"completed"}}\n{"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "a delta for a call that never started",
        "openai",
        True,
        '{"type":"response.function_call_arguments.delta","output_index":0,"delta":"{}"}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "arguments that come only in the item",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{\\"x\\":1}","status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "arguments cut off that come only in the item",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","name":"f","arguments":"","status":"completed","call_id":"c"}}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{\\"x","status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "parse",
    ),
    (
        "a call that was never added",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","name":"f","arguments":"{\\"x\\":1}","status":"completed","call_id":"c"}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use c]",
    ),
    (
        "a computer call that was never added",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"computer_call","id":"cu_1","status":"completed","actions":[]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok tool_use -/- [tool_use cu_1]",
    ),
    (
        "a refusal that comes only in the item",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"refusal","refusal":"No."}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok filtered -/- [text]",
    ),
    (
        "a refusal item",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"refusal","refusal":"No."}]}',
        "ok filtered -/- [text]",
    ),
    (
        "a refusal item, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"refusal","refusal":"No."}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok filtered -/- [text]",
    ),
    (
        "reasoning and text that come only in their items",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","summary":[{"type":"summary_text","text":"T"}],"encrypted_content":"e"}}\n{"type":"response.output_item.done","output_index":1,"item":{"type":"message","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [thinking, text, text]",
    ),
    (
        "text that came in deltas is not sent again",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]}}\n{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"a"}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"a"},{"type":"output_text","text":"b"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [text]",
    ),
    (
        "text and thinking at the start of their blocks",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"t","signature":"s"}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"a"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok end_turn 7/2 [thinking, text]",
    ),
    (
        "no finishReason",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]}}]}',
        "parse",
    ),
    (
        "no finishReason, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]}}]}',
        "parse",
    ),
    ("no stop_reason", "anthropic", False, '{"content":[]}', "parse"),
    (
        "no stop_reason, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"message_delta","delta":{},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "no finish_reason",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":"a"}}]}',
        "ok end_turn -/- [text]",
    ),
    (
        "no finish_reason, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":"a"}}]}\n[DONE]',
        "ok end_turn -/- [text]",
    ),
    (
        "a null finishReason",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}]}',
        "parse",
    ),
    (
        "a null finishReason, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}]}',
        "parse",
    ),
    ("a null stop_reason", "anthropic", False, '{"content":[],"stop_reason":null}', "parse"),
    (
        "a null stop_reason, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"message_delta","delta":{"stop_reason":null},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "a null finish_reason",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":"a"},"finish_reason":null}]}',
        "ok end_turn -/- [text]",
    ),
    (
        "a null finish_reason, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":"a"},"finish_reason":null}]}\n[DONE]',
        "ok end_turn -/- [text]",
    ),
    (
        "an empty finishReason",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":""}]}',
        "parse",
    ),
    (
        "an empty finishReason, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":""}]}',
        "parse",
    ),
    ("an empty stop_reason", "anthropic", False, '{"content":[],"stop_reason":""}', "parse"),
    (
        "an empty stop_reason, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"message_delta","delta":{"stop_reason":""},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "parse",
    ),
    (
        "an empty finish_reason",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"content":"a"},"finish_reason":""}]}',
        "ok end_turn -/- [text]",
    ),
    (
        "an empty finish_reason, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":"a"},"finish_reason":""}]}\n[DONE]',
        "ok end_turn -/- [text]",
    ),
    (
        "no candidate and no blockReason",
        "gemini",
        False,
        '{"promptFeedback":{},"candidates":[],"usageMetadata":{"promptTokenCount":3}}',
        "parse",
    ),
    (
        "no candidate and no blockReason, in a stream",
        "gemini",
        True,
        '{"promptFeedback":{},"candidates":[],"usageMetadata":{"promptTokenCount":3}}',
        "parse",
    ),
    (
        "no candidate and an empty blockReason",
        "gemini",
        False,
        '{"promptFeedback":{"blockReason":""},"candidates":[],"usageMetadata":{"promptTokenCount":3}}',
        "parse",
    ),
    (
        "no candidate and an empty blockReason, in a stream",
        "gemini",
        True,
        '{"promptFeedback":{"blockReason":""},"candidates":[],"usageMetadata":{"promptTokenCount":3}}',
        "parse",
    ),
    (
        "a response whose status is None",
        "openai",
        False,
        '{"status":null,"output":[]}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is None, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":null,"output":[]}}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is ",
        "openai",
        False,
        '{"status":"","output":[]}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is , in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"","output":[]}}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is completed",
        "openai",
        False,
        '{"status":"completed","output":[]}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is completed, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"completed","output":[]}}',
        "ok end_turn -/- []",
    ),
    (
        "a response whose status is incomplete",
        "openai",
        False,
        '{"status":"incomplete","output":[]}',
        "ok max_tokens -/- []",
    ),
    (
        "a response whose status is incomplete, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"incomplete","output":[]}}',
        "ok max_tokens -/- []",
    ),
    (
        "a response whose status is queued",
        "openai",
        False,
        '{"status":"queued","output":[]}',
        "parse",
    ),
    (
        "a response whose status is queued, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"queued","output":[]}}',
        "parse",
    ),
    (
        "a response whose status is in_progress",
        "openai",
        False,
        '{"status":"in_progress","output":[]}',
        "parse",
    ),
    (
        "a response whose status is in_progress, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"in_progress","output":[]}}',
        "parse",
    ),
    (
        "a response whose status is cancelled",
        "openai",
        False,
        '{"status":"cancelled","output":[]}',
        "parse",
    ),
    (
        "a response whose status is cancelled, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"cancelled","output":[]}}',
        "parse",
    ),
    (
        "a response whose status is other",
        "openai",
        False,
        '{"status":"other","output":[]}',
        "parse",
    ),
    (
        "a response whose status is other, in a stream",
        "openai",
        True,
        '{"type":"response.completed","response":{"status":"other","output":[]}}',
        "parse",
    ),
    (
        "a refusal beside content and a call",
        "openai_compatible",
        False,
        '{"choices":[{"message":{"refusal":"No.","content":"a","tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"},"index":0}]},"finish_reason":"stop"}]}',
        "ok filtered -/- [text, text, tool_use c]",
    ),
    (
        "a refusal beside content and a call, in a stream",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"refusal":"No.","content":"a","tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"},"index":0}]}}]}\n{"choices":[{"delta":{},"finish_reason":"stop"}]}\n[DONE]',
        "ok filtered -/- [text, text, tool_use c]",
    ),
    (
        "a count that a later usage leaves out",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n[DONE]',
        "ok end_turn 5/2 []",
    ),
    (
        "a count that a later usage gives as no count",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":-1,"completion_tokens":2.5}}\n[DONE]',
        "ok end_turn 5/1 []",
    ),
    (
        "a usage that is no object",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":"x"}\n[DONE]',
        "ok end_turn 5/1 []",
    ),
    (
        "a count that a later usageMetadata leaves out",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"text":"a"}]}}],"usageMetadata":{"promptTokenCount":5,"thoughtsTokenCount":3}}\n{"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"candidatesTokenCount":2}}',
        "ok end_turn 5/5 [text]",
    ),
    (
        "a cost of '0.01'",
        "openrouter",
        False,
        '{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":"0.01"}}',
        "ok end_turn 5/1 [] cost 0.01",
    ),
    (
        "a cost of '0.01', in a stream",
        "openrouter",
        True,
        '{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":"0.01"}}\n[DONE]',
        "ok end_turn 5/1 [] cost 0.01",
    ),
    (
        "a cost of 0.5",
        "openrouter",
        False,
        '{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.5}}',
        "ok end_turn 5/1 [] cost 0.5",
    ),
    (
        "a cost of 0.5, in a stream",
        "openrouter",
        True,
        '{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.5}}\n[DONE]',
        "ok end_turn 5/1 [] cost 0.5",
    ),
    (
        "a cost of ''",
        "openrouter",
        False,
        '{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":""}}',
        "ok end_turn 5/1 []",
    ),
    (
        "a cost of '', in a stream",
        "openrouter",
        True,
        '{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":""}}\n[DONE]',
        "ok end_turn 5/1 []",
    ),
    (
        "a cost of None",
        "openrouter",
        False,
        '{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":null}}',
        "ok end_turn 5/1 []",
    ),
    (
        "a cost of None, in a stream",
        "openrouter",
        True,
        '{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":null}}\n[DONE]',
        "ok end_turn 5/1 []",
    ),
    (
        "a call in an answer that ends as end_turn",
        "anthropic",
        False,
        '{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}}],"stop_reason":"end_turn"}',
        "ok tool_use -/- [tool_use t]",
    ),
    (
        "a call in an answer that ends as end_turn, in a stream",
        "anthropic",
        True,
        '{"type":"message_start","message":{"model":"m","usage":{"input_tokens":7,"output_tokens":1}}}\n{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n{"type":"message_stop"}',
        "ok tool_use 7/2 [tool_use t]",
    ),
    (
        "reasoning and content in one chunk, then a refusal",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"reasoning_content":"t","content":"a"}}]}\n{"choices":[{"delta":{"refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [thinking, text, text]",
    ),
    (
        "content, then reasoning and a refusal in one chunk",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":"a"}}]}\n{"choices":[{"delta":{"reasoning_content":"t","refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [text, thinking, text]",
    ),
    (
        "content, then reasoning, then a refusal",
        "openai_compatible",
        True,
        '{"choices":[{"delta":{"content":"a"}}]}\n{"choices":[{"delta":{"reasoning_content":"t"}}]}\n{"choices":[{"delta":{"refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [text, thinking, text]",
    ),
    (
        "reasoning and content in one chunk, then a refusal",
        "openrouter",
        True,
        '{"choices":[{"delta":{"reasoning":"t","content":"a"}}]}\n{"choices":[{"delta":{"refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [thinking, text, text]",
    ),
    (
        "content, then reasoning and a refusal in one chunk",
        "openrouter",
        True,
        '{"choices":[{"delta":{"content":"a"}}]}\n{"choices":[{"delta":{"reasoning":"t","refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [text, thinking, text]",
    ),
    (
        "content, then reasoning, then a refusal",
        "openrouter",
        True,
        '{"choices":[{"delta":{"content":"a"}}]}\n{"choices":[{"delta":{"reasoning":"t"}}]}\n{"choices":[{"delta":{"refusal":"No."}}]}\n{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n[DONE]',
        "ok filtered -/- [text, thinking, text]",
    ),
    (
        "a summary of two parts",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}]}',
        "ok end_turn -/- [thinking a|b]",
    ),
    (
        "a summary of two parts, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[]}}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0}\n{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"a"}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1}\n{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"b"}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [thinking a|b]",
    ),
    (
        "a summary of two parts without deltas",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}]}',
        "ok end_turn -/- [thinking a|b]",
    ),
    (
        "a summary of two parts without deltas, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[]}}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [thinking a|b]",
    ),
    (
        "a summary whose first part is empty",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":""},{"type":"summary_text","text":"b"}]}]}',
        "ok end_turn -/- [thinking |b]",
    ),
    (
        "a summary whose first part is empty, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[]}}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1}\n{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":1,"delta":"b"}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","summary":[{"type":"summary_text","text":""},{"type":"summary_text","text":"b"}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [thinking |b]",
    ),
    (
        "a summary whose last part is empty",
        "openai",
        False,
        '{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":""}]}]}',
        "ok end_turn -/- [thinking a|]",
    ),
    (
        "a summary whose last part is empty, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[]}}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":0}\n{"type":"response.reasoning_summary_text.delta","output_index":0,"summary_index":0,"delta":"a"}\n{"type":"response.reasoning_summary_part.added","output_index":0,"summary_index":1}\n{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":""}]}}\n{"type":"response.completed","response":{"status":"completed"}}',
        "ok end_turn -/- [thinking a|]",
    ),
    (
        "a piece for a call that has ended, while another is open",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"u","name":"f","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "parse",
    ),
    (
        "a piece for a call that never started, while one is open",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "parse",
    ),
    (
        "a piece for a call that has ended, while a server tool's is open",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "parse",
    ),
    (
        "a piece for a call that never started, while a server tool's is open",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}\n{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "parse",
    ),
    (
        "a piece when no call is open",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "parse",
    ),
    (
        "an empty piece for a call that has ended",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":""}}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "ok tool_use -/- [tool_use t]",
    ),
    (
        "a server tool's call and a call, open at once",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}\n{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":1}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "ok tool_use -/- [tool_use t, provider_tool]",
    ),
    (
        "two server tools' calls, open at once",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}\n{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"u","name":"web_search","input":{}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "ok end_turn -/- [provider_tool, provider_tool]",
    ),
    (
        "a call before an empty text, cut off after it",
        "anthropic",
        False,
        '{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}},{"type":"text","text":""}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [tool_use t]",
    ),
    (
        "a call before an empty text, cut off after it, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        "ok max_tokens -/- [tool_use t]",
    ),
    (
        "a call before a block of an unknown kind, cut off after it",
        "anthropic",
        False,
        '{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}},{"type":"other"}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [tool_use t, provider_tool]",
    ),
    (
        "a call before a block of an unknown kind, cut off after it, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"other"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        "ok max_tokens -/- [tool_use t, provider_tool]",
    ),
    (
        "a server tool's call before an empty text, cut off after it",
        "anthropic",
        False,
        '{"content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}},{"type":"text","text":""}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [provider_tool]",
    ),
    (
        "a server tool's call before an empty text, cut off after it, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        "ok max_tokens -/- [provider_tool]",
    ),
    (
        "a server tool's call before a block of an unknown kind, cut off after it",
        "anthropic",
        False,
        '{"content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}},{"type":"other"}],"stop_reason":"max_tokens"}',
        "ok max_tokens -/- [provider_tool, provider_tool]",
    ),
    (
        "a server tool's call before a block of an unknown kind, cut off after it, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_start","index":1,"content_block":{"type":"other"}}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        "ok max_tokens -/- [provider_tool, provider_tool]",
    ),
    (
        "a block without a type",
        "anthropic",
        False,
        '{"content":[{"text":"a"}],"stop_reason":"end_turn"}',
        "parse",
    ),
    (
        "a block without a type, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"text":"a"}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "parse",
    ),
    (
        "a block that is null",
        "anthropic",
        False,
        '{"content":[null],"stop_reason":"end_turn"}',
        "parse",
    ),
    (
        "a block that is null, in a stream",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":null}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "parse",
    ),
    (
        "a text delta for a block of an unknown kind",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"other"}}\n{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}\n{"type":"content_block_stop","index":0}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "parse",
    ),
    (
        "a block of an unknown kind that never ends, cut off",
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"other"}}\n{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
        "ok max_tokens -/- []",
    ),
    (
        "an output item without a type",
        "openai",
        False,
        '{"output":[{"id":"x"}]}',
        "parse",
    ),
    (
        "an output item without a type, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"id":"x"}}\n{"type":"response.completed","response":{"status":"completed","output":[]}}',
        "parse",
    ),
    (
        "an output item that is null",
        "openai",
        False,
        '{"output":[null]}',
        "parse",
    ),
    (
        "an output item that is null, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":null}\n{"type":"response.completed","response":{"status":"completed","output":[]}}',
        "parse",
    ),
    (
        "a message part without a type",
        "openai",
        False,
        '{"output":[{"type":"message","content":[{"text":"a"}]}]}',
        "parse",
    ),
    (
        "a message part without a type, in a stream",
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"text":"a"}]}}\n{"type":"response.completed","response":{"status":"completed","output":[]}}',
        "parse",
    ),
    (
        "a part that is null",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[null]},"finishReason":"STOP"}]}',
        "parse",
    ),
    (
        "a part that is null, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[null]},"finishReason":"STOP"}]}',
        "parse",
    ),
    (
        "a part with only a signature",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[{"thoughtSignature":"s"}]},"finishReason":"STOP"}]}',
        "ok end_turn -/- []",
    ),
    (
        "a part with only a signature, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"thoughtSignature":"s"}]},"finishReason":"STOP"}]}',
        "ok end_turn -/- []",
    ),
    (
        "a thought that is a call",
        "gemini",
        False,
        '{"candidates":[{"content":{"parts":[{"thought":true,"functionCall":{"name":"f"}}]},"finishReason":"STOP"}]}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a thought that is a call, in a stream",
        "gemini",
        True,
        '{"candidates":[{"content":{"parts":[{"thought":true,"functionCall":{"name":"f"}}]},"finishReason":"STOP"}]}',
        "ok end_turn -/- [provider_tool]",
    ),
    (
        "a response.incomplete without a status, in a stream",
        "openai",
        True,
        '{"type":"response.incomplete","response":{"output":[],"incomplete_details":{"reason":"max_output_tokens"}}}',
        "ok max_tokens -/- []",
    ),
]

_UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _or_dash(number: int | None) -> str:
    """A number the provider stated, or ``-``."""
    return "-" if number is None else str(number)


def _describe_error(error: LlmProviderError) -> str:
    match error.detail:
        case StatusErrorDetail(status=status, message=text):
            return f"status {_or_dash(status)} {text}"
        case TransientErrorDetail(status=status, detail=text):
            return f"transient {_or_dash(status)} {text}"
        case detail:
            return detail.kind


_LF = chr(10)


def _describe(response: LlmResponse) -> str:
    """The answer in short; a thinking text of several lines is shown, with ``|`` for each break."""
    usage = response.usage or TokenUsage()
    blocks = [
        f"tool_use {_UUID.sub('*', block.id)}"
        if isinstance(block, ToolUseBlock)
        else f"thinking {block.text.replace(_LF, '|')}"
        if isinstance(block, ThinkingBlock) and _LF in block.text
        else block.kind
        for block in response.content
    ]
    finish = response.finish_reason.kind
    route = response.upstream_route
    cost = f" cost {route.settled_cost_usd}" if route and route.settled_cost_usd is not None else ""
    tokens = f"{_or_dash(usage.input_tokens)}/{_or_dash(usage.output_tokens)}"
    return f"ok {finish} {tokens} [{', '.join(blocks)}]{cost}"


async def _answered(
    kind: str,
    stream: bool,
    body: str,
    call: Callable[[Provider], Awaitable[str]],
    options: ClientOptions | None = None,
) -> str:
    """Runs ``call`` on a provider whose server answers with the body, or with the events, one a
    line."""
    if stream:
        body = "".join(f"data: {event}\n\n" for event in body.split("\n"))
    content_type = "text/event-stream" if stream else "application/json"

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        length = re.search(rb"content-length: (\d+)", head.lower())
        await reader.readexactly(int(length[1]) if length else 0)
        writer.write(
            f"HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\nconnection: close\r\n"
            f"content-length: {len(body)}\r\n\r\n{body}".encode()
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(answer, "127.0.0.1", 0)
    try:
        base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        params = ProviderProfileParams(id="loopback", kind=ProviderKind(kind), base_url=base_url)
        async with create_provider(
            ProviderProfile.create(params), ApiKeyCredential("k"), options
        ) as provider:
            return await call(provider)
    finally:
        server.close()


_REQUEST = LlmRequest(model="m", messages=(Message.user("hi"),), max_tokens=16)


@pytest.mark.parametrize(
    ("kind", "stream", "body", "expected"),
    [pytest.param(*case[1:], id=f"{case[1]}: {case[0]}") for case in CASES],
)
async def test_answer(kind: str, stream: bool, body: str, expected: str) -> None:
    async def call(provider: Provider) -> str:
        chat = provider.chat()
        assert chat is not None
        try:
            if stream:
                return _describe(await collect_stream(await chat.dispatch_stream(_REQUEST)))
            return _describe(await chat.dispatch(_REQUEST))
        except LlmProviderError as error:
            return _describe_error(error)

    assert await _answered(kind, stream, body, call) == expected


# Kind, whether it is a stream, the body or one event a line, and the types the error names.
UNKNOWN_TYPES: list[tuple[str, bool, str, tuple[str, ...]]] = [
    (
        "anthropic",
        True,
        '{"type":"content_block_start","index":0,"content_block":{"type":"invented_type","body":"quoted"}}\n{"type":"content_block_delta","index":0,"delta":{"type":"invented_delta","body":"quoted"}}',
        ("invented_type", "invented_delta"),
    ),
    (
        "openai",
        False,
        '{"output":[{"type":"message","content":[{"type":"invented_part","body":"quoted"}]}]}',
        ("invented_part",),
    ),
    (
        "openai",
        True,
        '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"invented_part","body":"quoted"}]}}',
        ("invented_part",),
    ),
]


async def test_an_error_names_the_unknown_type_and_quotes_nothing_else() -> None:
    for kind, stream, body, types in UNKNOWN_TYPES:

        async def call(provider: Provider, stream: bool = stream) -> str:
            chat = provider.chat()
            assert chat is not None

            async def ask() -> None:
                if stream:
                    await collect_stream(await chat.dispatch_stream(_REQUEST))
                else:
                    await chat.dispatch(_REQUEST)

            with pytest.raises(LlmProviderError) as caught:
                await ask()
            assert isinstance(caught.value.detail, ParseErrorDetail)
            return caught.value.detail.detail

        detail = await _answered(kind, stream, body, call)
        assert all(name in detail for name in types), detail
        assert "quoted" not in detail


# Such inputs too: what the reader of a chat stream or of a speech stream gets, chunk by chunk, and
# what the other operations give.
CALLS: list[tuple[str, str, str, str, str]] = [
    (
        "a call whose args are no object, after a text in its event",
        "gemini",
        "chunks",
        '{"candidates":[{"content":{"parts":[{"text":"a"}]}}]}\n{"candidates":[{"content":{"parts":[{"text":"b"},{"functionCall":{"name":"f","args":[1]}}]},"finishReason":"STOP"}]}',
        "model_id text_delta parse",
    ),
    (
        "a piece when no call is open",
        "anthropic",
        "chunks",
        '{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "model_id tool_use_start tool_use_stop parse",
    ),
    (
        "the citations of a text, when a server tool's call ends beside it",
        "anthropic",
        "chunks",
        '{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}\n{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n{"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com","title":"t","cited_text":"c","encrypted_index":"e"}}}\n{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"a"}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
        "model_id text_delta citation provider_tool message_delta",
    ),
    (
        "the citations of a text, when a call starts beside it",
        "anthropic",
        "chunks",
        '{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n{"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://example.com","title":"t","cited_text":"c","encrypted_index":"e"}}}\n{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a"}}\n{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t","name":"f","input":{}}}\n{"type":"content_block_stop","index":0}\n{"type":"content_block_stop","index":1}\n{"type":"message_delta","delta":{"stop_reason":"tool_use"}}',
        "model_id text_delta citation tool_use_start tool_use_stop message_delta",
    ),
    (
        "a usage of []",
        "openai",
        "chunks",
        '{"type":"response.completed","response":{"status":"completed","usage":[]}}',
        "model_id message_delta",
    ),
    (
        'a usage of "x"',
        "openai",
        "chunks",
        '{"type":"response.completed","response":{"status":"completed","usage":"x"}}',
        "model_id message_delta",
    ),
    (
        "a usage of 3",
        "openai",
        "chunks",
        '{"type":"response.completed","response":{"status":"completed","usage":3}}',
        "model_id message_delta",
    ),
    (
        "a usage of {}",
        "openai",
        "chunks",
        '{"type":"response.completed","response":{"status":"completed","usage":{}}}',
        "model_id message_delta",
    ),
    (
        "a usage of []",
        "openai_compatible",
        "chunks",
        '{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":[]}\n[DONE]',
        "model_id message_delta",
    ),
    (
        "a usage of []",
        "anthropic",
        "chunks",
        '{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":[]}',
        "model_id message_delta",
    ),
    (
        "a usageMetadata of []",
        "gemini",
        "chunks",
        '{"candidates":[{"finishReason":"STOP"}],"usageMetadata":[]}',
        "model_id message_delta",
    ),
    (
        "an error object in a body",
        "gemini",
        "embed",
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "an error object in a body",
        "gemini",
        "transcribe",
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "an error object in a body",
        "gemini",
        "generate_image",
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "an error object in a body",
        "gemini",
        "generate_speech",
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "an error object beside a vector that is null",
        "openai_compatible",
        "embed",
        '{"error":{"code":503,"message":"busy"},"data":[{"index":0,"embedding":null}]}',
        "transient 503 busy",
    ),
    (
        "an error object beside a list that is an object",
        "openai_compatible",
        "embed",
        '{"error":{"code":503,"message":"busy"},"data":{}}',
        "transient 503 busy",
    ),
    (
        "an error object beside a vector that is null",
        "gemini",
        "embed",
        '{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"},"embeddings":[{"values":null}]}',
        "transient 503 UNAVAILABLE: busy",
    ),
    (
        "a file that is no JSON object",
        "gemini",
        "generate_image",
        '{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "ok",
    ),
    (
        "a file that is no JSON object",
        "gemini",
        "generate_speech",
        '{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "ok",
    ),
    (
        "a file that is no JSON object",
        "gemini",
        "generate_speech_stream",
        '{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "audio end",
    ),
    (
        "a transcription that is no JSON object",
        "gemini",
        "transcribe",
        '{"candidates":[{"content":{"parts":[{"text":"a","audioTranscription":"x"}]},"finishReason":"STOP"}]}',
        "parse",
    ),
    (
        "an empty finishReason",
        "gemini",
        "transcribe",
        '{"candidates":[{"content":{"parts":[{"audioTranscription":{"text":"a"}}]},"finishReason":""}]}',
        "parse",
    ),
    (
        "a finishReason of STOP",
        "gemini",
        "transcribe",
        '{"candidates":[{"content":{"parts":[{"audioTranscription":{"text":"a"}}]},"finishReason":"STOP"}]}',
        "ok",
    ),
    (
        "an empty finishReason",
        "gemini",
        "generate_image",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":""}]}',
        "parse",
    ),
    (
        "a finishReason of STOP",
        "gemini",
        "generate_image",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "ok",
    ),
    (
        "an empty finishReason",
        "gemini",
        "generate_speech",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":""}]}',
        "parse",
    ),
    (
        "a finishReason of STOP",
        "gemini",
        "generate_speech",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "ok",
    ),
    (
        "an empty finishReason",
        "gemini",
        "generate_speech_stream",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":""}]}',
        "audio parse",
    ),
    (
        "a finishReason of STOP",
        "gemini",
        "generate_speech_stream",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}',
        "audio end",
    ),
    (
        "two parts with audio in one event, the second not base64",
        "gemini",
        "generate_speech_stream",
        '{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]}}]}\n{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}},{"inlineData":{"mimeType":"audio/mpeg","data":"A!"}}]},"finishReason":"STOP"}]}',
        "audio parse",
    ),
    (
        "an error object in a body that is not JSON",
        "openai_compatible",
        "generate_speech",
        '{"error":{"type":"server_error","message":"m"},"x":NaN}',
        "parse",
    ),
    (
        "an error object in a body",
        "openai_compatible",
        "generate_speech",
        '{"error":{"type":"server_error","message":"m"}}',
        "transient - server_error: m",
    ),
    (
        "more vectors than inputs",
        "openai",
        "embed",
        '{"model":"m","data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[1]}]}',
        "parse",
    ),
    (
        "a number over the range of a vector's type",
        "openai",
        "embed",
        '{"model":"m","data":[{"index":0,"embedding":[1e39]}]}',
        "parse",
    ),
    (
        "a base64 vector that holds no number",
        "openai",
        "embed",
        '{"model":"m","data":[{"index":0,"embedding":"AADAfw=="}]}',
        "parse",
    ),
    (
        "a word that starts before the recording",
        "openai_compatible",
        "transcribe",
        '{"text":"a","words":[{"word":"a","start":-1,"end":1}]}',
        "parse",
    ),
    (
        "a word whose time is a string",
        "openai_compatible",
        "transcribe",
        '{"text":"a","words":[{"word":"a","start":"0","end":1}]}',
        "parse",
    ),
    (
        "an entry without an id",
        "openai",
        "list_models",
        '{"data":[{"id":"a"},{"object":"model"}]}',
        "parse",
    ),
    (
        "an entry without an id",
        "openai_compatible",
        "list_models",
        '{"data":[{"id":"a"},{"object":"model"}]}',
        "parse",
    ),
    (
        "an entry without an id",
        "openrouter",
        "list_models",
        '{"data":[{"id":"a"},{"name":"b"}]}',
        "parse",
    ),
    (
        "an entry without an id",
        "anthropic",
        "list_models",
        '{"data":[{"id":"a"},{"display_name":"b"}],"has_more":false}',
        "parse",
    ),
    (
        "an entry without an id",
        "gemini",
        "list_models",
        '{"models":[{"name":"models/a"},{"displayName":"b"}]}',
        "parse",
    ),
    (
        "an entry without an id",
        "system_one",
        "list_models",
        '{"models":[{"name":"a"},{"description":"b"}]}',
        "parse",
    ),
    ("an entry whose id is empty", "openai", "list_models", '{"data":[{"id":""}]}', "parse"),
    (
        "a fact of another type",
        "anthropic",
        "list_models",
        '{"data":[{"id":"a","display_name":3,"max_input_tokens":"many"}],"has_more":false}',
        "ok a:-",
    ),
    (
        "one of the two booleans of the input",
        "anthropic",
        "list_models",
        '{"data":[{"id":"a","capabilities":{"image_input":{"supported":true}}}],"has_more":false}',
        "ok a:-",
    ),
    (
        "a further page without a place to start",
        "anthropic",
        "list_models",
        '{"data":[{"id":"a"}],"has_more":true,"last_id":""}',
        "parse",
    ),
    (
        "a kind of data with a name of its own",
        "openrouter",
        "list_models",
        '{"data":[{"id":"a","architecture":{"input_modalities":["text","file","smell"]}}]}',
        "ok a:text+document+smell",
    ),
]


async def _describe_chunks(stream: Awaitable[AsyncIterator[StreamingChunk | SpeechChunk]]) -> str:
    """The kinds of a stream's chunks, then its error; a message_delta with counts says so."""
    kinds: list[str] = []
    try:
        async for chunk in await stream:
            counted = isinstance(chunk, MessageDeltaChunk) and chunk.usage is not None
            kinds.append(f"{chunk.kind}+usage" if counted else chunk.kind)
    except LlmProviderError as error:
        kinds.append(_describe_error(error))
    return " ".join(kinds)


async def _run(provider: Provider, call: str) -> str:
    chat, embedder = provider.chat(), provider.embedder()
    transcriber, images = provider.transcriber(), provider.image_generator()
    speaker, decider = provider.speech_generator(), provider.decider()
    speech = {"model": "m", "input": "a", "format": "mp3"}
    audio = {"kind": "base64", "media_type": "audio/wav", "data": "AAAA"}
    try:
        match call:
            case "chunks":
                assert chat
                return await _describe_chunks(chat.dispatch_stream(_REQUEST))
            case "dispatch":
                assert chat
                await chat.dispatch(_REQUEST)
            case "decide":
                assert decider
                question = {"kind": "yes_no", "id": "q", "instructions": "Q?"}
                state = {"kind": "text", "text": "s"}
                await decider.decide({"model": "m", "state": state, "questions": [question]})
            case "generate_speech_stream":
                assert speaker
                return await _describe_chunks(speaker.generate_speech_stream(speech))
            case "list_models":
                models = await provider.list_models()
                return " ".join(
                    ["ok", *(f"{m.id}:{'+'.join(m.input_modalities or '-')}" for m in models)]
                )
            case "embed":
                assert embedder
                await embedder.embed({"model": "m", "inputs": ["a"]})
            case "transcribe":
                assert transcriber
                await transcriber.transcribe({"model": "m", "audio": audio})
            case "generate_image":
                assert images
                await images.generate_image({"model": "m", "prompt": "a"})
            case "generate_speech":
                assert speaker
                await speaker.generate_speech(speech)
            case _:
                raise AssertionError(call)
    except LlmProviderError as error:
        return _describe_error(error)
    return "ok"


@pytest.mark.parametrize(
    ("kind", "call", "body", "expected"),
    [pytest.param(*case[1:], id=f"{case[1]} {case[2]}: {case[0]}") for case in CALLS],
)
async def test_call(kind: str, call: str, body: str, expected: str) -> None:
    stream = call in ("chunks", "generate_speech_stream")
    outcome = await _answered(kind, stream, body, lambda provider: _run(provider, call))
    assert outcome == expected


#: Name, kind, call, the body or one event a line, and the input and output tokens stated in it. The
#: body fails the call.
FAILED: list[tuple[str, str, str, str, str]] = [
    (
        "a block without a type",
        "anthropic",
        "dispatch",
        '{"content":[{"text":"a"}],"stop_reason":"end_turn","usage":{"input_tokens":7,'
        '"output_tokens":2}}',
        "7/2",
    ),
    (
        "no answer to a question",
        "openai",
        "decide",
        '{"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no answer to a question",
        "openrouter",
        "decide",
        '{"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "a repeated key",
        "openrouter",
        "decide",
        '{"answers":{},"answers":{},"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no text",
        "openai",
        "transcribe",
        '{"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no text",
        "openai_compatible",
        "transcribe",
        '{"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no image",
        "openai",
        "generate_image",
        '{"data":[],"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no image",
        "openai_compatible",
        "generate_image",
        '{"data":[],"usage":{"input_tokens":7,"output_tokens":2}}',
        "7/2",
    ),
    (
        "no vector",
        "openai_compatible",
        "embed",
        '{"data":[],"usage":{"prompt_tokens":7}}',
        "7/-",
    ),
    (
        "no vector",
        "gemini",
        "embed",
        '{"embeddings":[],"usageMetadata":{"promptTokenCount":7}}',
        "7/-",
    ),
    (
        "a call whose args are no object",
        "gemini",
        "chunks",
        '{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":[1]}}]}}],'
        '"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":2}}',
        "7/2",
    ),
    (
        "an error object beside the usage",
        "openai_compatible",
        "chunks",
        '{"error":{"message":"m"},"usage":{"prompt_tokens":7,"completion_tokens":2}}',
        "7/2",
    ),
    (
        "a failed response",
        "openai",
        "chunks",
        '{"type":"response.failed","response":{"status":"failed",'
        '"error":{"code":"server_error","message":"m"},"usage":{"input_tokens":7,"output_tokens":2}}}',
        "7/2",
    ),
    (
        "an error after an event without a chunk",
        "anthropic",
        "chunks",
        "\n".join(
            (
                '{"type":"message_start","message":{"usage":{"input_tokens":7,"output_tokens":1}}}',
                '{"type":"error","error":{"type":"overloaded_error","message":"m"}}',
            )
        ),
        "7/1",
    ),
]


class _Ended:
    def __init__(self) -> None:
        self.event: CallEndEvent | None = None

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        pass

    def on_call_end(self, event: CallEndEvent) -> None:
        self.event = event


async def test_a_failed_answer_reports_the_usage_in_it() -> None:
    def text(count: int | None) -> str:
        return "-" if count is None else str(count)

    wrong: list[str] = []
    for name, kind, call, body, expected in FAILED:
        ended = _Ended()
        options = ClientOptions(observer=ended)
        await _answered(
            kind, call == "chunks", body, lambda provider, call=call: _run(provider, call), options
        )
        assert ended.event is not None
        usage = ended.event.usage or TokenUsage()
        got = f"{text(usage.input_tokens)}/{text(usage.output_tokens)}"
        if ended.event.outcome is not CallOutcome.ERROR or got != expected:
            wrong.append(f"{kind} {call}, {name}: {ended.event.outcome} {got}, not {expected}")
    assert not wrong, "\n".join(wrong)


def test_usage_nested_too_deeply_is_a_parse_error() -> None:
    usage: dict[str, object] = {}
    for _ in range(100_000):
        usage = {"a": usage}
    with pytest.raises(LlmProviderError) as raised:
        merge_counts({}, usage)
    assert isinstance(raised.value.detail, ParseErrorDetail)


def test_a_cost_is_not_rounded_by_the_decimal_context_of_the_caller() -> None:
    with localcontext(prec=6):
        assert _format_decimal_cost(0.0123456789) == "0.0123456789"


class _Order:
    """Notes, in order, when a call's permit is released and when the call is reported."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def acquire(self, info: CallInfo, cancel: CancellationToken | None) -> Permit:
        return self

    def release(self, outcome: AttemptOutcome) -> None:
        self.seen.append("released")

    def on_attempt_end(self, event: AttemptEndEvent) -> None:
        pass

    def on_call_end(self, event: CallEndEvent) -> None:
        self.seen.append("reported")


@pytest.mark.parametrize("end", ["done", "failed", "cancelled", "closed"])
async def test_a_stream_is_torn_down_before_its_call_is_reported(end: str) -> None:
    order, cancel = _Order(), CancellationToken()

    async def call(provider: Provider) -> str:
        chat = provider.chat()
        assert chat is not None
        stream: Any = await chat.dispatch_stream(_REQUEST, cancel)
        if end == "closed":
            await stream.aclose()
            return ""
        if end == "cancelled":
            cancel.cancel()
        with contextlib.suppress(LlmProviderError):
            async for _ in stream:
                pass
        return ""

    chunk = '{"choices":[{"delta":{"content":"a"}}]}'
    body = f"{chunk}\n" + ("{" if end == "failed" else "[DONE]")
    options = ClientOptions(limiter=order, observer=order)
    await _answered("openai_compatible", True, body, call, options)
    assert order.seen == ["released", "reported"]
