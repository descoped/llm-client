package llmclient

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
)

// answerCases are inputs no provider's documentation has, so the TCK has no case for them: a body, or a stream's
// events, one a line, and what the call gives (spec §7).
var answerCases = []struct {
	name   string
	kind   ProviderKind
	stream bool
	body   string
	want   string
}{
	{"a body that is null", "openai_compatible", false, `null`, "parse"},
	{"an event that is null", "openai_compatible", true, "null\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body that is a list", "openai_compatible", false, `[]`, "parse"},
	{"an event that is a list", "openai_compatible", true, "[]\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body that is a string", "openai_compatible", false, `"x"`, "parse"},
	{"an event that is a string", "openai_compatible", true, "\"x\"\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body without an answer", "openai_compatible", false, `{"id":"x"}`, "parse"},
	{"a body that is null", "openrouter", false, `null`, "parse"},
	{"an event that is null", "openrouter", true, "null\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body that is a list", "openrouter", false, `[]`, "parse"},
	{"an event that is a list", "openrouter", true, "[]\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body that is a string", "openrouter", false, `"x"`, "parse"},
	{"an event that is a string", "openrouter", true, "\"x\"\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a body without an answer", "openrouter", false, `{"id":"x"}`, "parse"},
	{"a body that is null", "openai", false, `null`, "parse"},
	{"an event that is null", "openai", true, "null\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a body that is a list", "openai", false, `[]`, "parse"},
	{"an event that is a list", "openai", true, "[]\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a body that is a string", "openai", false, `"x"`, "parse"},
	{"an event that is a string", "openai", true, "\"x\"\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a body without an answer", "openai", false, `{"id":"x"}`, "parse"},
	{"a body that is null", "gemini", false, `null`, "parse"},
	{"an event that is null", "gemini", true, "null\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"},
	{"a body that is a list", "gemini", false, `[]`, "parse"},
	{"an event that is a list", "gemini", true, "[]\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"},
	{"a body that is a string", "gemini", false, `"x"`, "parse"},
	{"an event that is a string", "gemini", true, "\"x\"\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"},
	{"a body without an answer", "gemini", false, `{"id":"x"}`, "parse"},
	{"a body that is null", "anthropic", false, `null`, "parse"},
	{"an event that is null", "anthropic", true, "null\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a body that is a list", "anthropic", false, `[]`, "parse"},
	{"an event that is a list", "anthropic", true, "[]\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a body that is a string", "anthropic", false, `"x"`, "parse"},
	{"an event that is a string", "anthropic", true, "\"x\"\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a body without an answer", "anthropic", false, `{"id":"x"}`, "parse"},
	{"an error object without a message", "openai_compatible", false, `{"error":{"type":"server_error"}}`, "transient - server_error: upstream stream error"},
	{"an error event without a message", "openai_compatible", true, `{"error":{"type":"server_error"}}`, "transient - server_error: upstream stream error"},
	{"an error object without a message", "openrouter", false, `{"error":{"code":502}}`, "transient 502 upstream stream error"},
	{"an error event without a message", "openrouter", true, `{"error":{"code":502}}`, "transient 502 upstream stream error"},
	{"an error object without a message", "openai", false, `{"type":"error","error":{"type":"server_error"}}`, "transient - server_error: upstream stream error"},
	{"an error event without a message", "openai", true, `{"type":"error","error":{"type":"server_error"}}`, "transient - server_error: upstream stream error"},
	{"an error object without a message", "gemini", false, `{"error":{"code":503}}`, "transient 503 upstream stream error"},
	{"an error event without a message", "gemini", true, `{"error":{"code":503}}`, "transient 503 upstream stream error"},
	{"an error object without a message", "anthropic", false, `{"type":"error","error":{"type":"api_error"}}`, "transient 500 api_error: upstream stream error"},
	{"an error event without a message", "anthropic", true, `{"type":"error","error":{"type":"api_error"}}`, "transient 500 api_error: upstream stream error"},
	{"an error object without a type, in a stream", "openai", true, `{"error":{"type":"server_error","message":"busy"}}`, "transient - server_error: busy"},
	{"an error object without a type, in a stream", "anthropic", true, `{"error":{"type":"overloaded_error","message":"busy"}}`, "transient 529 overloaded_error: busy"},
	{"an error code that is no error status", "openai_compatible", false, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status, in a stream", "openai_compatible", true, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status", "openrouter", false, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status, in a stream", "openrouter", true, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status", "openai", false, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status, in a stream", "openai", true, `{"type":"error","error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status", "gemini", false, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status, in a stream", "gemini", true, `{"error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status", "anthropic", false, `{"type":"error","error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"an error code that is no error status, in a stream", "anthropic", true, `{"type":"error","error":{"code":1234,"message":"boom"}}`, "status - boom"},
	{"a finished response with an error that is null", "openai", false, `{"status":"completed","error":null,"output":[]}`, "ok end_turn -/- []"},
	{"context_length_exceeded without a code", "openrouter", false, `{"error":{"message":"too long","metadata":{"error_type":"context_length_exceeded"}}}`, "context_exceeded"},
	{"context_length_exceeded without a code, in a stream", "openrouter", true, `{"error":{"message":"too long","metadata":{"error_type":"context_length_exceeded"}}}`, "context_exceeded"},
	{"an error object in a body", "gemini", false, `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}`, "transient 503 UNAVAILABLE: busy"},
	{"an error object in a body", "anthropic", false, `{"type":"error","error":{"type":"overloaded_error","message":"busy"}}`, "transient 529 overloaded_error: busy"},
	{"an error object in a body", "openai", false, `{"error":{"code":"server_error","message":"busy"}}`, "transient - server_error: busy"},
	{"an empty list of choices", "openai_compatible", false, `{"choices":[]}`, "parse"},
	{"an empty output", "openai", false, `{"output":[]}`, "ok end_turn -/- []"},
	{"an empty content", "anthropic", false, `{"content":[],"stop_reason":"end_turn"}`, "ok end_turn -/- []"},
	{"a cut-off answer whose text has an input", "anthropic", false, `{"content":[{"type":"text","text":"a","input":null}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [text]"},
	{"a cut-off answer whose empty text has an input", "anthropic", false, `{"content":[{"type":"text","text":"a"},{"type":"text","text":"","input":{}}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [text]"},
	{"a cut-off answer that is an empty text with an input", "anthropic", false, `{"content":[{"type":"text","text":"","input":{}}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- []"},
	{"a choice that is null", "openai_compatible", false, `{"choices":[null]}`, "parse"},
	{"a choice without a message", "openai_compatible", false, `{"choices":[{"finish_reason":"stop"}]}`, "parse"},
	{"a choice whose message is null", "openai_compatible", false, `{"choices":[{"message":null,"finish_reason":"stop"}]}`, "parse"},
	{"a choice that is null", "openrouter", false, `{"choices":[null]}`, "parse"},
	{"a choice without a message", "openrouter", false, `{"choices":[{"finish_reason":"stop"}]}`, "parse"},
	{"a choice whose message is null", "openrouter", false, `{"choices":[{"message":null,"finish_reason":"stop"}]}`, "parse"},
	{"a text part without a text", "openai", false, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text"}]}]}`, "parse"},
	{"a text part whose text is an object", "openai", false, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":{"value":"a"}}]}]}`, "parse"},
	{"a text block without a text", "anthropic", false, `{"content":[{"type":"text"}],"stop_reason":"end_turn"}`, "parse"},
	{"a text block whose text is an object", "anthropic", false, `{"content":[{"type":"text","text":{"value":"a"}}],"stop_reason":"end_turn"}`, "parse"},
	{"a prompt feedback without candidates", "gemini", false, `{"promptFeedback":{}}`, "parse"},
	{"a null usageMetadata after a count", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2}}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":null}", "ok end_turn 5/2 [text]"},
	{"a message_delta with null usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":null}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"},
	{"a message_delta with no usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"},
	{"a call without any id", "openai", false, `{"status":"completed","output":[{"type":"function_call","name":"f","arguments":"{}","status":"completed"}]}`, "ok tool_use -/- [tool_use openai-call:*]"},
	{"a call without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use openai-call:*]"},
	{"a call with only an item id", "openai", false, `{"status":"completed","output":[{"type":"function_call","name":"f","arguments":"{}","status":"completed","id":"fc_1"}]}`, "ok tool_use -/- [tool_use fc_1]"},
	{"a call with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use fc_1]"},
	{"a call of the computer with only an item id", "openai", false, `{"status":"completed","output":[{"type":"computer_call","id":"cu_1","status":"completed","actions":[]}]}`, "ok tool_use -/- [tool_use cu_1]"},
	{"a call of the computer with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use cu_1]"},
	{"a call of the computer without any id", "openai", false, `{"status":"completed","output":[{"type":"computer_call","status":"completed","actions":[]}]}`, "ok tool_use -/- [tool_use openai-call:*]"},
	{"a call of the computer without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use openai-call:*]"},
	{"a call that ends after its response, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"in_progress\",\"call_id\":\"c\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"call_id\":\"c\"}}", "ok tool_use -/- [tool_use c]"},
	{"a text whose item ends twice, in a stream", "openai", true, "{\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [text]"},
	{"an index that is negative, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":-1,\"function\":{\"arguments\":\"}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use a]"},
	{"an index that is negative, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"a\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":-1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n{\"type\":\"content_block_stop\",\"index\":-1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n{\"type\":\"message_stop\"}", "ok tool_use -/- [tool_use a]"},
	{"a provider tool item that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"web_search_call\",\"id\":\"ws_1\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [provider_tool]"},
	{"an id before the name is not another call's", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use chat-call:*]"},
	{"an id and no name is no call", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- []"},
	{"adjacent thinking blocks without signatures", "anthropic", false, `{"content":[{"type":"thinking","thinking":"a","signature":""},{"type":"thinking","thinking":"b","signature":""}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}`, "ok end_turn 7/2 [thinking, thinking]"},
	{"adjacent thinking blocks without signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"b\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"},
	{"adjacent thinking blocks with only signatures", "anthropic", false, `{"content":[{"type":"thinking","thinking":"","signature":"s"},{"type":"thinking","thinking":"","signature":"t"}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}`, "ok end_turn 7/2 [thinking, thinking]"},
	{"adjacent thinking blocks with only signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"s\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"t\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"},
	{"a thinking block with nothing in it", "anthropic", false, `{"content":[{"type":"thinking","thinking":"","signature":""}],"stop_reason":"end_turn"}`, "ok end_turn -/- []"},
	{"a thinking block with nothing in it, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 []"},
	{"arguments that are an object (tool_calls)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":{"x":1}}}]},"finish_reason":"tool_calls"}]}`, "parse"},
	{"arguments that are an object, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"},
	{"arguments that are an object (length)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":{"x":1}}}]},"finish_reason":"length"}]}`, "parse"},
	{"arguments that are an object, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"},
	{"arguments that are an object (completed)", "openai", false, `{"status":"completed","output":[{"type":"function_call","name":"f","arguments":{"x":1},"status":"completed","call_id":"c"}]}`, "parse"},
	{"arguments that are an object, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that are an object (incomplete)", "openai", false, `{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":{"x":1},"status":"incomplete","call_id":"c"}]}`, "parse"},
	{"arguments that are an object, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"},
	{"an arguments delta that is an object", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":{\"x\":1}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that are a number (tool_calls)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":1}}]},"finish_reason":"tool_calls"}]}`, "parse"},
	{"arguments that are a number, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"},
	{"arguments that are a number (length)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":1}}]},"finish_reason":"length"}]}`, "parse"},
	{"arguments that are a number, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"},
	{"arguments that are a number (completed)", "openai", false, `{"status":"completed","output":[{"type":"function_call","name":"f","arguments":1,"status":"completed","call_id":"c"}]}`, "parse"},
	{"arguments that are a number, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that are a number (incomplete)", "openai", false, `{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":1,"status":"incomplete","call_id":"c"}]}`, "parse"},
	{"arguments that are a number, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"},
	{"an arguments delta that is a number", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that are a list (tool_calls)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":[]}}]},"finish_reason":"tool_calls"}]}`, "parse"},
	{"arguments that are a list, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"},
	{"arguments that are a list (length)", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":[]}}]},"finish_reason":"length"}]}`, "parse"},
	{"arguments that are a list, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"},
	{"arguments that are a list (completed)", "openai", false, `{"status":"completed","output":[{"type":"function_call","name":"f","arguments":[],"status":"completed","call_id":"c"}]}`, "parse"},
	{"arguments that are a list, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that are a list (incomplete)", "openai", false, `{"status":"incomplete","output":[{"type":"function_call","name":"f","arguments":[],"status":"incomplete","call_id":"c"}]}`, "parse"},
	{"arguments that are a list, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"},
	{"an arguments delta that is a list", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":[]}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a partial_json that is an object", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a partial_json that is a number", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":1}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"an input that is a list, at the start of its block", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":[]}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a null partial_json and a null input", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":null}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":null}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok tool_use 7/2 [tool_use t]"},
	{"null arguments", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":null}}]},"finish_reason":"tool_calls"}]}`, "ok tool_use -/- [tool_use c]"},
	{"null arguments, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":null}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use c]"},
	{"a piece for a call that has ended", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"d\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"},
	{"a piece after the finish", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n[DONE]", "parse"},
	{"a piece for a call that never started", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"},
	{"an empty piece for a call that has ended", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\"}}]}}]}\n[DONE]", "ok tool_use -/- [tool_use c]"},
	{"a call without a name that has arguments", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`, "parse"},
	{"a content that is a number", "openai_compatible", false, `{"choices":[{"message":{"content":7},"finish_reason":"stop"}]}`, "parse"},
	{"a content that is a number, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":7},\"finish_reason\":null}]}\n[DONE]", "parse"},
	{"a content that is an object", "openai_compatible", false, `{"choices":[{"message":{"content":{"text":"a"}},"finish_reason":"stop"}]}`, "parse"},
	{"a content that is an object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":{\"text\":\"a\"}},\"finish_reason\":null}]}\n[DONE]", "parse"},
	{"a content that is a boolean", "openai_compatible", false, `{"choices":[{"message":{"content":true},"finish_reason":"stop"}]}`, "parse"},
	{"a content that is a boolean, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":true},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"a content that is an empty list", "openai_compatible", false, `{"choices":[{"message":{"content":[]},"finish_reason":"stop"}]}`, "ok end_turn -/- []"},
	{"a content that is an empty list, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- []"},
	{"a part whose type is empty", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":""}]},"finish_reason":"stop"}]}`, "parse"},
	{"a part whose type is empty, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"},
	{"reasoning beside a thinking part", "openai_compatible", false, `{"choices":[{"message":{"reasoning_content":"a","content":[{"type":"thinking","thinking":[{"type":"text","text":"b"}]},{"type":"text","text":"c"}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [thinking, text]"},
	{"reasoning beside a thinking part, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"reasoning_content\":\"a\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"b\"}]},{\"type\":\"text\",\"text\":\"c\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [thinking, text]"},
	{"a refusal beside a text part", "openai_compatible", false, `{"choices":[{"message":{"refusal":"No.","content":[{"type":"text","text":"a"}]},"finish_reason":"stop"}]}`, "ok filtered -/- [text, text]"},
	{"a refusal beside a text part, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"refusal\":\"No.\",\"content\":[{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok filtered -/- [text, text]"},
	{"a thinking part with neither text nor signature", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":"thinking","thinking":[]},{"type":"text","text":"a"}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [text]"},
	{"a thinking part with neither text nor signature, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[]},{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [text]"},
	{"two thinking parts with only a signature", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":"thinking","thinking":[],"signature":"s"},{"type":"thinking","thinking":[],"signature":"t"}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [thinking, thinking]"},
	{"two thinking parts with only a signature, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"s\"},{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"t\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [thinking, thinking]"},
	{"a thinking part whose thinking is a string", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":"thinking","thinking":"a"}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [provider_tool]"},
	{"a thinking part whose thinking is a string, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"},
	{"a thinking part without thinking", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":"thinking"}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [provider_tool]"},
	{"a thinking part without thinking, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"},
	{"a thinking part with a text entry without text", "openai_compatible", false, `{"choices":[{"message":{"content":[{"type":"thinking","thinking":[{"type":"text"}]}]},"finish_reason":"stop"}]}`, "ok end_turn -/- [provider_tool]"},
	{"a thinking part with a text entry without text, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\"}]}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"},
	{"a tool call that is no JSON object", "openai_compatible", false, `{"choices":[{"message":{"tool_calls":["x"]},"finish_reason":"stop"}]}`, "parse"},
	{"a tool call that is no JSON object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[\"x\"]},\"finish_reason\":null}]}\n[DONE]", "parse"},
	{"a tool call that is null", "openai_compatible", false, `{"choices":[{"message":{"tool_calls":[null]},"finish_reason":"stop"}]}`, "parse"},
	{"a tool call that is null, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[null]},\"finish_reason\":null}]}\n[DONE]", "parse"},
	{"a function that is no JSON object", "openai_compatible", false, `{"choices":[{"message":{"tool_calls":[{"id":"c","function":"f"}]},"finish_reason":"stop"}]}`, "parse"},
	{"a function that is no JSON object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c\",\"function\":\"f\"}]},\"finish_reason\":null}]}\n[DONE]", "parse"},
	{"a tool call without a function", "openai_compatible", false, `{"choices":[{"message":{"tool_calls":[{"id":"c"}]},"finish_reason":"stop"}]}`, "parse"},
	{"a tool call whose type is empty", "openai_compatible", false, `{"choices":[{"message":{"tool_calls":[{"id":"c","type":"","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"stop"}]}`, "ok tool_use -/- [tool_use c]"},
	{"a call without a name and arguments", "openai_compatible", false, `{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c","function":{}}]},"finish_reason":"stop"}]}`, "ok end_turn -/- []"},
	{"a delta for a call that has ended", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a delta for a call that never started", "openai", true, "{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"arguments that come only in the item", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use c]"},
	{"arguments cut off that come only in the item", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"},
	{"a call that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use c]"},
	{"a computer call that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use cu_1]"},
	{"a refusal that comes only in the item", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"No.\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok filtered -/- [text]"},
	{"a refusal item", "openai", false, `{"status":"completed","output":[{"type":"refusal","refusal":"No."}]}`, "ok filtered -/- [text]"},
	{"a refusal item, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"refusal\",\"refusal\":\"No.\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok filtered -/- [text]"},
	{"reasoning and text that come only in their items", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"T\"}],\"encrypted_content\":\"e\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking, text, text]"},
	{"text that came in deltas is not sent again", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [text]"},
	{"text and thinking at the start of their blocks", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"t\",\"signature\":\"s\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, text]"},
	{"no finishReason", "gemini", false, `{"candidates":[{"content":{"parts":[{"text":"a"}]}}]}`, "parse"},
	{"no finishReason, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[{"text":"a"}]}}]}`, "parse"},
	{"no stop_reason", "anthropic", false, `{"content":[]}`, "parse"},
	{"no stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"no finish_reason", "openai_compatible", false, `{"choices":[{"message":{"content":"a"}}]}`, "ok end_turn -/- [text]"},
	{"no finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n[DONE]", "ok end_turn -/- [text]"},
	{"a null finishReason", "gemini", false, `{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}]}`, "parse"},
	{"a null finishReason, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}]}`, "parse"},
	{"a null stop_reason", "anthropic", false, `{"content":[],"stop_reason":null}`, "parse"},
	{"a null stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":null},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"a null finish_reason", "openai_compatible", false, `{"choices":[{"message":{"content":"a"},"finish_reason":null}]}`, "ok end_turn -/- [text]"},
	{"a null finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n[DONE]", "ok end_turn -/- [text]"},
	{"an empty finishReason", "gemini", false, `{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":""}]}`, "parse"},
	{"an empty finishReason, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":""}]}`, "parse"},
	{"an empty stop_reason", "anthropic", false, `{"content":[],"stop_reason":""}`, "parse"},
	{"an empty stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"},
	{"an empty finish_reason", "openai_compatible", false, `{"choices":[{"message":{"content":"a"},"finish_reason":""}]}`, "ok end_turn -/- [text]"},
	{"an empty finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"\"}]}\n[DONE]", "ok end_turn -/- [text]"},
	{"no candidate and no blockReason", "gemini", false, `{"promptFeedback":{},"candidates":[],"usageMetadata":{"promptTokenCount":3}}`, "parse"},
	{"no candidate and no blockReason, in a stream", "gemini", true, `{"promptFeedback":{},"candidates":[],"usageMetadata":{"promptTokenCount":3}}`, "parse"},
	{"no candidate and an empty blockReason", "gemini", false, `{"promptFeedback":{"blockReason":""},"candidates":[],"usageMetadata":{"promptTokenCount":3}}`, "parse"},
	{"no candidate and an empty blockReason, in a stream", "gemini", true, `{"promptFeedback":{"blockReason":""},"candidates":[],"usageMetadata":{"promptTokenCount":3}}`, "parse"},
	{"a response whose status is None", "openai", false, `{"status":null,"output":[]}`, "ok end_turn -/- []"},
	{"a response whose status is None, in a stream", "openai", true, `{"type":"response.completed","response":{"status":null,"output":[]}}`, "ok end_turn -/- []"},
	{"a response whose status is ", "openai", false, `{"status":"","output":[]}`, "ok end_turn -/- []"},
	{"a response whose status is , in a stream", "openai", true, `{"type":"response.completed","response":{"status":"","output":[]}}`, "ok end_turn -/- []"},
	{"a response whose status is completed", "openai", false, `{"status":"completed","output":[]}`, "ok end_turn -/- []"},
	{"a response whose status is completed, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"completed","output":[]}}`, "ok end_turn -/- []"},
	{"a response whose status is incomplete", "openai", false, `{"status":"incomplete","output":[]}`, "ok max_tokens -/- []"},
	{"a response whose status is incomplete, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"incomplete","output":[]}}`, "ok max_tokens -/- []"},
	{"a response whose status is queued", "openai", false, `{"status":"queued","output":[]}`, "parse"},
	{"a response whose status is queued, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"queued","output":[]}}`, "parse"},
	{"a response whose status is in_progress", "openai", false, `{"status":"in_progress","output":[]}`, "parse"},
	{"a response whose status is in_progress, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"in_progress","output":[]}}`, "parse"},
	{"a response whose status is cancelled", "openai", false, `{"status":"cancelled","output":[]}`, "parse"},
	{"a response whose status is cancelled, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"cancelled","output":[]}}`, "parse"},
	{"a response whose status is other", "openai", false, `{"status":"other","output":[]}`, "parse"},
	{"a response whose status is other, in a stream", "openai", true, `{"type":"response.completed","response":{"status":"other","output":[]}}`, "parse"},
	{"a refusal beside content and a call", "openai_compatible", false, `{"choices":[{"message":{"refusal":"No.","content":"a","tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"},"index":0}]},"finish_reason":"stop"}]}`, "ok filtered -/- [text, text, tool_use c]"},
	{"a refusal beside content and a call, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"refusal\":\"No.\",\"content\":\"a\",\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"},\"index\":0}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok filtered -/- [text, text, tool_use c]"},
	{"a count that a later usage leaves out", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":2}}\n[DONE]", "ok end_turn 5/2 []"},
	{"a count that a later usage gives as no count", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":-1,\"completion_tokens\":2.5}}\n[DONE]", "ok end_turn 5/1 []"},
	{"a usage that is no object", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":\"x\"}\n[DONE]", "ok end_turn 5/1 []"},
	{"a count that a later usageMetadata leaves out", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}],\"usageMetadata\":{\"promptTokenCount\":5,\"thoughtsTokenCount\":3}}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"candidatesTokenCount\":2}}", "ok end_turn 5/5 [text]"},
	{"a cost of '0.01'", "openrouter", false, `{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":"0.01"}}`, "ok end_turn 5/1 [] cost 0.01"},
	{"a cost of '0.01', in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"0.01\"}}\n[DONE]", "ok end_turn 5/1 [] cost 0.01"},
	{"a cost of 0.5", "openrouter", false, `{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.5}}`, "ok end_turn 5/1 [] cost 0.5"},
	{"a cost of 0.5, in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":0.5}}\n[DONE]", "ok end_turn 5/1 [] cost 0.5"},
	{"a cost of ''", "openrouter", false, `{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":""}}`, "ok end_turn 5/1 []"},
	{"a cost of '', in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"\"}}\n[DONE]", "ok end_turn 5/1 []"},
	{"a cost of None", "openrouter", false, `{"choices":[{"message":{}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":null}}`, "ok end_turn 5/1 []"},
	{"a cost of None, in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":null}}\n[DONE]", "ok end_turn 5/1 []"},
	{"a call in an answer that ends as end_turn", "anthropic", false, `{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}}],"stop_reason":"end_turn"}`, "ok tool_use -/- [tool_use t]"},
	{"a call in an answer that ends as end_turn, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok tool_use 7/2 [tool_use t]"},
	{"reasoning and content in one chunk, then a refusal", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\",\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [thinking, text, text]"},
	{"content, then reasoning and a refusal in one chunk", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\",\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"},
	{"content, then reasoning, then a refusal", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"},
	{"reasoning and content in one chunk, then a refusal", "openrouter", true, "{\"choices\":[{\"delta\":{\"reasoning\":\"t\",\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [thinking, text, text]"},
	{"content, then reasoning and a refusal in one chunk", "openrouter", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning\":\"t\",\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"},
	{"content, then reasoning, then a refusal", "openrouter", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning\":\"t\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"},
	{"a summary of two parts", "openai", false, `{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}]}`, "ok end_turn -/- [thinking a|b]"},
	{"a summary of two parts, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":1,\"delta\":\"b\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|b]"},
	{"a summary of two parts without deltas", "openai", false, `{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":"b"}]}]}`, "ok end_turn -/- [thinking a|b]"},
	{"a summary of two parts without deltas, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|b]"},
	{"a summary whose first part is empty", "openai", false, `{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":""},{"type":"summary_text","text":"b"}]}]}`, "ok end_turn -/- [thinking |b]"},
	{"a summary whose first part is empty, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":1,\"delta\":\"b\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking |b]"},
	{"a summary whose last part is empty", "openai", false, `{"status":"completed","output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"a"},{"type":"summary_text","text":""}]}]}`, "ok end_turn -/- [thinking a|]"},
	{"a summary whose last part is empty, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|]"},
	{"a piece for a call that has ended, while another is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"u\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"},
	{"a piece for a call that never started, while one is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"},
	{"a piece for a call that has ended, while a server tool's is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"},
	{"a piece for a call that never started, while a server tool's is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"},
	{"a piece when no call is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"},
	{"an empty piece for a call that has ended", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "ok tool_use -/- [tool_use t]"},
	{"a server tool's call and a call, open at once", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "ok tool_use -/- [tool_use t, provider_tool]"},
	{"two server tools' calls, open at once", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"u\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "ok end_turn -/- [provider_tool, provider_tool]"},
	{"a call before an empty text, cut off after it", "anthropic", false, `{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}},{"type":"text","text":""}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [tool_use t]"},
	{"a call before an empty text, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [tool_use t]"},
	{"a call before a block of an unknown kind, cut off after it", "anthropic", false, `{"content":[{"type":"tool_use","id":"t","name":"f","input":{"x":1}},{"type":"other"}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [tool_use t, provider_tool]"},
	{"a call before a block of an unknown kind, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [tool_use t, provider_tool]"},
	{"a server tool's call before an empty text, cut off after it", "anthropic", false, `{"content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}},{"type":"text","text":""}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [provider_tool]"},
	{"a server tool's call before an empty text, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [provider_tool]"},
	{"a server tool's call before a block of an unknown kind, cut off after it", "anthropic", false, `{"content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{"x":1}},{"type":"other"}],"stop_reason":"max_tokens"}`, "ok max_tokens -/- [provider_tool, provider_tool]"},
	{"a server tool's call before a block of an unknown kind, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [provider_tool, provider_tool]"},
	{"a block without a type", "anthropic", false, `{"content":[{"text":"a"}],"stop_reason":"end_turn"}`, "parse"},
	{"a block without a type, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"},
	{"a block that is null", "anthropic", false, `{"content":[null],"stop_reason":"end_turn"}`, "parse"},
	{"a block that is null, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":null}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"},
	{"a text delta for a block of an unknown kind", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"},
	{"a block of an unknown kind that never ends, cut off", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- []"},
	{"an output item without a type", "openai", false, `{"output":[{"id":"x"}]}`, "parse"},
	{"an output item without a type, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"x\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"},
	{"an output item that is null", "openai", false, `{"output":[null]}`, "parse"},
	{"an output item that is null, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":null}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"},
	{"a message part without a type", "openai", false, `{"output":[{"type":"message","content":[{"text":"a"}]}]}`, "parse"},
	{"a message part without a type, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"text\":\"a\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"},
	{"a part that is null", "gemini", false, `{"candidates":[{"content":{"parts":[null]},"finishReason":"STOP"}]}`, "parse"},
	{"a part that is null, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[null]},"finishReason":"STOP"}]}`, "parse"},
	{"a part with only a signature", "gemini", false, `{"candidates":[{"content":{"parts":[{"thoughtSignature":"s"}]},"finishReason":"STOP"}]}`, "ok end_turn -/- []"},
	{"a part with only a signature, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[{"thoughtSignature":"s"}]},"finishReason":"STOP"}]}`, "ok end_turn -/- []"},
	{"a thought that is a call", "gemini", false, `{"candidates":[{"content":{"parts":[{"thought":true,"functionCall":{"name":"f"}}]},"finishReason":"STOP"}]}`, "ok end_turn -/- [provider_tool]"},
	{"a thought that is a call, in a stream", "gemini", true, `{"candidates":[{"content":{"parts":[{"thought":true,"functionCall":{"name":"f"}}]},"finishReason":"STOP"}]}`, "ok end_turn -/- [provider_tool]"},
	{"a response.incomplete without a status, in a stream", "openai", true, `{"type":"response.incomplete","response":{"output":[],"incomplete_details":{"reason":"max_output_tokens"}}}`, "ok max_tokens -/- []"},
}

var answerUUID = regexp.MustCompile(`[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$`)

// describeCount is a count, - for one that is not reported.
func describeCount(count *uint64) string {
	if count == nil {
		return "-"
	}
	return fmt.Sprint(*count)
}

// describeFailure is the kind of a provider error, with the status and the message where they tell more.
func describeFailure(err error) string {
	var pe *LlmProviderError
	if !errors.As(err, &pe) {
		return err.Error()
	}
	if pe.Kind != ErrKindStatus && pe.Kind != ErrKindTransient {
		return string(pe.Kind)
	}
	status := "-"
	if pe.Status != 0 {
		status = fmt.Sprint(pe.Status)
	}
	return fmt.Sprintf("%s %s %s", pe.Kind, status, pe.Message)
}

func describeAnswer(resp *LlmResponse, err error) string {
	if err != nil {
		return describeFailure(err)
	}
	value, err := asJSONValue(resp)
	if err != nil {
		return err.Error()
	}
	answer, _ := value.(map[string]any)
	content, _ := jsonSlice(answer, "content")
	blocks := make([]string, len(content))
	for i, raw := range content {
		block, _ := raw.(map[string]any)
		blocks[i], _ = jsonString(block, "kind")
		if id, ok := jsonString(block, "id"); ok {
			blocks[i] += " " + answerUUID.ReplaceAllString(id, "*")
		}
		if text, _ := jsonString(block, "text"); blocks[i] == "thinking" && strings.Contains(text, "\n") {
			blocks[i] += " " + strings.ReplaceAll(text, "\n", "|")
		}
	}
	finish, _ := jsonMap(answer, "finish_reason")
	cost := ""
	if route := resp.UpstreamRoute; route != nil && route.SettledCostUSD != nil {
		cost = " cost " + *route.SettledCostUSD
	}
	usage := resp.Usage
	if usage == nil {
		usage = &TokenUsage{}
	}
	return fmt.Sprintf("ok %v %s/%s [%s]%s",
		finish["kind"], describeCount(usage.InputTokens), describeCount(usage.OutputTokens), strings.Join(blocks, ", "), cost)
}

// answeringProvider is a provider whose server answers every request with the body, or with the events, one a line.
func answeringProvider(t *testing.T, kind ProviderKind, stream bool, body string) Provider {
	t.Helper()
	return answeringProviderWith(t, kind, stream, body, DefaultClientOptions())
}

func answeringProviderWith(t *testing.T, kind ProviderKind, stream bool, body string, options ClientOptions) Provider {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if !stream {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, body)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for event := range strings.SplitSeq(body, "\n") {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", event)
		}
	}))
	t.Cleanup(srv.Close)
	cred, err := NewAPIKeyCredential("k")
	if err != nil {
		t.Fatal(err)
	}
	defer cred.Close()
	profile, err := NewProviderProfile(ProviderProfileParams{ID: "loopback", Kind: kind, BaseURL: &srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	provider, err := CreateProvider(profile, cred, options)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = provider.Close() })
	return provider
}

// answerTo is what a chat gives for the body or the events.
func answerTo(t *testing.T, kind ProviderKind, stream bool, body string) (*LlmResponse, error) {
	t.Helper()
	chat := chatOf(t, answeringProvider(t, kind, stream, body))
	req := LlmRequest{Model: "m", Messages: []Message{UserMessage("hi")}, MaxTokens: 16}
	if !stream {
		return chat.Dispatch(t.Context(), req)
	}
	chunks, err := chat.DispatchStream(t.Context(), req)
	if err != nil {
		return nil, err
	}
	return CollectStream(chunks, nil)
}

func TestAnswers(t *testing.T) {
	for _, tc := range answerCases {
		t.Run(fmt.Sprintf("%s: %s", tc.kind, tc.name), func(t *testing.T) {
			resp, err := answerTo(t, tc.kind, tc.stream, tc.body)
			if got := describeAnswer(resp, err); got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

// unknownTypes are answers with a type the client does not know, and the types the error names.
var unknownTypes = []struct {
	kind   ProviderKind
	stream bool
	body   string
	types  []string
}{
	{"anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"invented_type\",\"body\":\"quoted\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"invented_delta\",\"body\":\"quoted\"}}", []string{"invented_type", "invented_delta"}},
	{"openai", false, `{"output":[{"type":"message","content":[{"type":"invented_part","body":"quoted"}]}]}`, []string{"invented_part"}},
	{"openai", true, `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"invented_part","body":"quoted"}]}}`, []string{"invented_part"}},
}

func TestAnErrorNamesTheUnknownTypeAndQuotesNothingElse(t *testing.T) {
	for _, tc := range unknownTypes {
		_, err := answerTo(t, tc.kind, tc.stream, tc.body)
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.Kind != ErrKindParse {
			t.Fatalf("%s: got %v, want a parse error", tc.kind, err)
		}
		for _, name := range tc.types {
			if !strings.Contains(pe.Message, name) {
				t.Errorf("%s: %q does not name %s", tc.kind, pe.Message, name)
			}
		}
		if strings.Contains(pe.Message, "quoted") {
			t.Errorf("%s: %q quotes the answer", tc.kind, pe.Message)
		}
	}
}

// callCases are such inputs too: what the reader of a chat stream or of a speech stream gets, chunk by chunk, and
// what the other operations give.
var callCases = []struct {
	name string
	kind ProviderKind
	call string
	body string
	want string
}{
	{"a call whose args are no object, after a text in its event", "gemini", "chunks", "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"},{\"functionCall\":{\"name\":\"f\",\"args\":[1]}}]},\"finishReason\":\"STOP\"}]}", "model_id text_delta parse"},
	{"a piece when no call is open", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "model_id tool_use_start tool_use_stop parse"},
	{"the citations of a text, when a server tool's call ends beside it", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"web_search_result_location\",\"url\":\"https://example.com\",\"title\":\"t\",\"cited_text\":\"c\",\"encrypted_index\":\"e\"}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "model_id text_delta citation provider_tool message_delta"},
	{"the citations of a text, when a call starts beside it", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"web_search_result_location\",\"url\":\"https://example.com\",\"title\":\"t\",\"cited_text\":\"c\",\"encrypted_index\":\"e\"}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "model_id text_delta citation tool_use_start tool_use_stop message_delta"},
	{"a usage of []", "openai", "chunks", `{"type":"response.completed","response":{"status":"completed","usage":[]}}`, "model_id message_delta"},
	{"a usage of \"x\"", "openai", "chunks", `{"type":"response.completed","response":{"status":"completed","usage":"x"}}`, "model_id message_delta"},
	{"a usage of 3", "openai", "chunks", `{"type":"response.completed","response":{"status":"completed","usage":3}}`, "model_id message_delta"},
	{"a usage of {}", "openai", "chunks", `{"type":"response.completed","response":{"status":"completed","usage":{}}}`, "model_id message_delta"},
	{"a usage of []", "openai_compatible", "chunks", "{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":[]}\n[DONE]", "model_id message_delta"},
	{"a usage of []", "anthropic", "chunks", `{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":[]}`, "model_id message_delta"},
	{"a usageMetadata of []", "gemini", "chunks", `{"candidates":[{"finishReason":"STOP"}],"usageMetadata":[]}`, "model_id message_delta"},
	{"an error object in a body", "gemini", "embed", `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}`, "transient 503 UNAVAILABLE: busy"},
	{"an error object in a body", "gemini", "transcribe", `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}`, "transient 503 UNAVAILABLE: busy"},
	{"an error object in a body", "gemini", "generate_image", `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}`, "transient 503 UNAVAILABLE: busy"},
	{"an error object in a body", "gemini", "generate_speech", `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"}}`, "transient 503 UNAVAILABLE: busy"},
	{"an error object beside a vector that is null", "openai_compatible", "embed", `{"error":{"code":503,"message":"busy"},"data":[{"index":0,"embedding":null}]}`, "transient 503 busy"},
	{"an error object beside a list that is an object", "openai_compatible", "embed", `{"error":{"code":503,"message":"busy"},"data":{}}`, "transient 503 busy"},
	{"an error object beside a vector that is null", "gemini", "embed", `{"error":{"code":503,"status":"UNAVAILABLE","message":"busy"},"embeddings":[{"values":null}]}`, "transient 503 UNAVAILABLE: busy"},
	{"a file that is no JSON object", "gemini", "generate_image", `{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "ok"},
	{"a file that is no JSON object", "gemini", "generate_speech", `{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "ok"},
	{"a file that is no JSON object", "gemini", "generate_speech_stream", `{"candidates":[{"content":{"parts":[{"inlineData":"x"},{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "audio end"},
	{"a transcription that is no JSON object", "gemini", "transcribe", `{"candidates":[{"content":{"parts":[{"text":"a","audioTranscription":"x"}]},"finishReason":"STOP"}]}`, "parse"},
	{"an empty finishReason", "gemini", "transcribe", `{"candidates":[{"content":{"parts":[{"audioTranscription":{"text":"a"}}]},"finishReason":""}]}`, "parse"},
	{"a finishReason of STOP", "gemini", "transcribe", `{"candidates":[{"content":{"parts":[{"audioTranscription":{"text":"a"}}]},"finishReason":"STOP"}]}`, "ok"},
	{"an empty finishReason", "gemini", "generate_image", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":""}]}`, "parse"},
	{"a finishReason of STOP", "gemini", "generate_image", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "ok"},
	{"an empty finishReason", "gemini", "generate_speech", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":""}]}`, "parse"},
	{"a finishReason of STOP", "gemini", "generate_speech", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "ok"},
	{"an empty finishReason", "gemini", "generate_speech_stream", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":""}]}`, "audio parse"},
	{"a finishReason of STOP", "gemini", "generate_speech_stream", `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"audio/mpeg","data":"AAAA"}}]},"finishReason":"STOP"}]}`, "audio end"},
	{"two parts with audio in one event, the second not base64", "gemini", "generate_speech_stream", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]}}]}\n{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}},{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"A!\"}}]},\"finishReason\":\"STOP\"}]}", "audio parse"},
	{"an error object in a body that is not JSON", "openai_compatible", "generate_speech", `{"error":{"type":"server_error","message":"m"},"x":NaN}`, "parse"},
	{"an error object in a body", "openai_compatible", "generate_speech", `{"error":{"type":"server_error","message":"m"}}`, "transient - server_error: m"},
	{"more vectors than inputs", "openai", "embed", `{"model":"m","data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[1]}]}`, "parse"},
	{"a number over the range of a vector's type", "openai", "embed", `{"model":"m","data":[{"index":0,"embedding":[1e39]}]}`, "parse"},
	{"a base64 vector that holds no number", "openai", "embed", `{"model":"m","data":[{"index":0,"embedding":"AADAfw=="}]}`, "parse"},
	{"a word that starts before the recording", "openai_compatible", "transcribe", `{"text":"a","words":[{"word":"a","start":-1,"end":1}]}`, "parse"},
	{"a word whose time is a string", "openai_compatible", "transcribe", `{"text":"a","words":[{"word":"a","start":"0","end":1}]}`, "parse"},
	{"an entry without an id", "openai", "list_models", `{"data":[{"id":"a"},{"object":"model"}]}`, "parse"},
	{"an entry without an id", "openai_compatible", "list_models", `{"data":[{"id":"a"},{"object":"model"}]}`, "parse"},
	{"an entry without an id", "openrouter", "list_models", `{"data":[{"id":"a"},{"name":"b"}]}`, "parse"},
	{"an entry without an id", "anthropic", "list_models", `{"data":[{"id":"a"},{"display_name":"b"}],"has_more":false}`, "parse"},
	{"an entry without an id", "gemini", "list_models", `{"models":[{"name":"models/a"},{"displayName":"b"}]}`, "parse"},
	{"an entry without an id", "system_one", "list_models", `{"models":[{"name":"a"},{"description":"b"}]}`, "parse"},
	{"an entry whose id is empty", "openai", "list_models", `{"data":[{"id":""}]}`, "parse"},
	{"a fact of another type", "anthropic", "list_models", `{"data":[{"id":"a","display_name":3,"max_input_tokens":"many"}],"has_more":false}`, "ok a:-"},
	{"one of the two booleans of the input", "anthropic", "list_models", `{"data":[{"id":"a","capabilities":{"image_input":{"supported":true}}}],"has_more":false}`, "ok a:-"},
	{"a further page without a place to start", "anthropic", "list_models", `{"data":[{"id":"a"}],"has_more":true,"last_id":""}`, "parse"},
	{"a kind of data with a name of its own", "openrouter", "list_models", `{"data":[{"id":"a","architecture":{"input_modalities":["text","file","smell"]}}]}`, "ok a:text+document+smell"},
}

// describeChunks is the kinds of a stream's chunks, then its error; a message_delta that carries counts says so.
func describeChunks[C any](t *testing.T, chunks iter.Seq2[C, error], err error) string {
	t.Helper()
	if err != nil {
		return describeAnswer(nil, err)
	}
	var kinds []string
	for chunk, err := range chunks {
		if err != nil {
			kinds = append(kinds, describeAnswer(nil, err))
			break
		}
		value, err := asJSONValue(chunk)
		if err != nil {
			t.Fatal(err)
		}
		fields, _ := value.(map[string]any)
		kind, ok := jsonString(fields, "kind")
		if !ok {
			kind, _ = jsonString(fields, "type")
		}
		if _, counted := jsonMap(fields, "usage"); counted && kind == "message_delta" {
			kind += "+usage"
		}
		kinds = append(kinds, kind)
	}
	return strings.Join(kinds, " ")
}

func TestCalls(t *testing.T) {
	for _, tc := range callCases {
		t.Run(fmt.Sprintf("%s %s: %s", tc.kind, tc.call, tc.name), func(t *testing.T) {
			stream := tc.call == "chunks" || tc.call == "generate_speech_stream"
			provider := answeringProvider(t, tc.kind, stream, tc.body)
			if got := runCall(t, provider, tc.call); got != tc.want {
				t.Errorf("got %q, want %q", got, tc.want)
			}
		})
	}
}

// failedAnswers are answers that fail their call: the body, or a stream's events, one a line, and the input and output
// tokens stated in it.
var failedAnswers = []struct {
	name string
	kind ProviderKind
	call string
	body string
	want string
}{
	{"a block without a type", "anthropic", "dispatch", `{"content":[{"text":"a"}],"stop_reason":"end_turn","usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no answer to a question", "openai", "decide", `{"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no answer to a question", "openrouter", "decide", `{"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"a repeated key", "openrouter", "decide", `{"answers":{},"answers":{},"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no text", "openai", "transcribe", `{"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no text", "openai_compatible", "transcribe", `{"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no image", "openai", "generate_image", `{"data":[],"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no image", "openai_compatible", "generate_image", `{"data":[],"usage":{"input_tokens":7,"output_tokens":2}}`, "7/2"},
	{"no vector", "openai_compatible", "embed", `{"data":[],"usage":{"prompt_tokens":7}}`, "7/-"},
	{"no vector", "gemini", "embed", `{"embeddings":[],"usageMetadata":{"promptTokenCount":7}}`, "7/-"},
	{"a call whose args are no object", "gemini", "chunks", `{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":[1]}}]}}],"usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":2}}`, "7/2"},
	{"an error object beside the usage", "openai_compatible", "chunks", `{"error":{"message":"m"},"usage":{"prompt_tokens":7,"completion_tokens":2}}`, "7/2"},
	{"a failed response", "openai", "chunks", `{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"m"},"usage":{"input_tokens":7,"output_tokens":2}}}`, "7/2"},
	{"an error after an event without a chunk", "anthropic", "chunks", "{\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"m\"}}", "7/1"},
}

// endedCall keeps the event of the one call it observes.
type endedCall struct{ event CallEndEvent }

func (*endedCall) OnAttemptEnd(context.Context, AttemptEndEvent)     {}
func (o *endedCall) OnCallEnd(_ context.Context, event CallEndEvent) { o.event = event }

func TestAFailedAnswerReportsTheUsageInIt(t *testing.T) {
	for _, tc := range failedAnswers {
		t.Run(fmt.Sprintf("%s %s: %s", tc.kind, tc.call, tc.name), func(t *testing.T) {
			ended := &endedCall{}
			options := DefaultClientOptions()
			options.Observer = ended
			runCall(t, answeringProviderWith(t, tc.kind, tc.call == "chunks", tc.body, options), tc.call)
			usage := ended.event.Usage
			if usage == nil {
				usage = &TokenUsage{}
			}
			got := describeCount(usage.InputTokens) + "/" + describeCount(usage.OutputTokens)
			if ended.event.Outcome != CallOutcomeError || got != tc.want {
				t.Errorf("%s with %s, want error with %s", ended.event.Outcome, got, tc.want)
			}
		})
	}
}

// runCall makes one call of provider and tells what it gave.
func runCall(t *testing.T, provider Provider, call string) string {
	t.Helper()
	outcome := func(err error) string {
		if err != nil {
			return describeAnswer(nil, err)
		}
		return "ok"
	}
	var got string
	switch call {
	case "chunks":
		req := LlmRequest{Model: "m", Messages: []Message{UserMessage("hi")}, MaxTokens: 16}
		chunks, err := chatOf(t, provider).DispatchStream(t.Context(), req)
		got = describeChunks(t, chunks.All(), err)
	case "list_models":
		models, err := provider.ListModels(t.Context())
		got = outcome(err)
		for _, model := range models {
			kinds := "-"
			if model.InputModalities != nil {
				kinds = strings.Join(model.InputModalities, "+")
			}
			got += " " + model.ID + ":" + kinds
		}
	case "embed":
		embedder, _ := provider.Embedder()
		_, err := embedder.Embed(t.Context(), EmbeddingRequest{Model: "m", Inputs: []string{"a"}})
		got = outcome(err)
	case "transcribe":
		transcriber, _ := provider.Transcriber()
		_, err := transcriber.Transcribe(t.Context(), TranscriptionRequest{
			Model: "m", Audio: Base64Source{MediaType: "audio/wav", Data: "AAAA"},
		})
		got = outcome(err)
	case "generate_image":
		generator, _ := provider.ImageGenerator()
		_, err := generator.GenerateImage(t.Context(), ImageRequest{Model: "m", Prompt: "a"})
		got = outcome(err)
	case "generate_speech":
		generator, _ := provider.SpeechGenerator()
		_, err := generator.GenerateSpeech(t.Context(), SpeechRequest{Model: "m", Input: "a", Format: SpeechFormatMP3})
		got = outcome(err)
	case "generate_speech_stream":
		generator, _ := provider.SpeechGenerator()
		chunks, err := generator.GenerateSpeechStream(
			t.Context(), SpeechRequest{Model: "m", Input: "a", Format: SpeechFormatMP3},
		)
		got = describeChunks(t, chunks.All(), err)
	case "dispatch":
		_, err := chatOf(t, provider).Dispatch(t.Context(), LlmRequest{Model: "m", Messages: []Message{UserMessage("hi")}, MaxTokens: 16})
		got = outcome(err)
	case "decide":
		decider, _ := provider.Decider()
		_, err := decider.Decide(t.Context(), DecisionRequest{
			Model: "m", State: TextState{Text: "s"}, Questions: []Question{YesNoQuestion{ID: "q", Instructions: "Q?"}},
		})
		got = outcome(err)
	default:
		t.Fatalf("unknown call %q", call)
	}
	return got
}
