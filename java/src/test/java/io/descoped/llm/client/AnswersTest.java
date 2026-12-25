package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.observer.CallOutcome;
import io.descoped.llm.client.observer.LlmObserver;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.StringJoiner;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * What a {@code 2xx} answer is read as (spec §7) where no provider's documentation has the input, so
 * the TCK has no case.
 */
class AnswersTest {
    /** A body, or a stream's events, one a line, and what the call gives. */
    record Case(String name, String kind, boolean stream, String body, String expected) {}

    static Stream<Case> cases() {
        return Stream.of(
                new Case("a body that is null", "openai_compatible", false, "null", "parse"),
                new Case("an event that is null", "openai_compatible", true, "null\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body that is a list", "openai_compatible", false, "[]", "parse"),
                new Case("an event that is a list", "openai_compatible", true, "[]\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body that is a string", "openai_compatible", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openai_compatible", true, "\"x\"\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body without an answer", "openai_compatible", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "openrouter", false, "null", "parse"),
                new Case("an event that is null", "openrouter", true, "null\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body that is a list", "openrouter", false, "[]", "parse"),
                new Case("an event that is a list", "openrouter", true, "[]\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body that is a string", "openrouter", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openrouter", true, "\"x\"\n{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a body without an answer", "openrouter", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "openai", false, "null", "parse"),
                new Case("an event that is null", "openai", true, "null\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a body that is a list", "openai", false, "[]", "parse"),
                new Case("an event that is a list", "openai", true, "[]\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a body that is a string", "openai", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openai", true, "\"x\"\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a body without an answer", "openai", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "gemini", false, "null", "parse"),
                new Case("an event that is null", "gemini", true, "null\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Case("a body that is a list", "gemini", false, "[]", "parse"),
                new Case("an event that is a list", "gemini", true, "[]\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Case("a body that is a string", "gemini", false, "\"x\"", "parse"),
                new Case("an event that is a string", "gemini", true, "\"x\"\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Case("a body without an answer", "gemini", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "anthropic", false, "null", "parse"),
                new Case("an event that is null", "anthropic", true, "null\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a body that is a list", "anthropic", false, "[]", "parse"),
                new Case("an event that is a list", "anthropic", true, "[]\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a body that is a string", "anthropic", false, "\"x\"", "parse"),
                new Case("an event that is a string", "anthropic", true, "\"x\"\n{\"type\":\"message_start\",\"message\":{\"model\":\"m\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a body without an answer", "anthropic", false, "{\"id\":\"x\"}", "parse"),
                new Case("an error object without a message", "openai_compatible", false, "{\"error\":{\"type\":\"server_error\"}}", "transient - server_error: upstream stream error"),
                new Case("an error event without a message", "openai_compatible", true, "{\"error\":{\"type\":\"server_error\"}}", "transient - server_error: upstream stream error"),
                new Case("an error object without a message", "openrouter", false, "{\"error\":{\"code\":502}}", "transient 502 upstream stream error"),
                new Case("an error event without a message", "openrouter", true, "{\"error\":{\"code\":502}}", "transient 502 upstream stream error"),
                new Case("an error object without a message", "openai", false, "{\"type\":\"error\",\"error\":{\"type\":\"server_error\"}}", "transient - server_error: upstream stream error"),
                new Case("an error event without a message", "openai", true, "{\"type\":\"error\",\"error\":{\"type\":\"server_error\"}}", "transient - server_error: upstream stream error"),
                new Case("an error object without a message", "gemini", false, "{\"error\":{\"code\":503}}", "transient 503 upstream stream error"),
                new Case("an error event without a message", "gemini", true, "{\"error\":{\"code\":503}}", "transient 503 upstream stream error"),
                new Case("an error object without a message", "anthropic", false, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\"}}", "transient 500 api_error: upstream stream error"),
                new Case("an error event without a message", "anthropic", true, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\"}}", "transient 500 api_error: upstream stream error"),
                new Case("an error object without a type, in a stream", "openai", true, "{\"error\":{\"type\":\"server_error\",\"message\":\"busy\"}}", "transient - server_error: busy"),
                new Case("an error object without a type, in a stream", "anthropic", true, "{\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}", "transient 529 overloaded_error: busy"),
                new Case("an error code that is no error status", "openai_compatible", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status, in a stream", "openai_compatible", true, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status", "openrouter", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status, in a stream", "openrouter", true, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status", "openai", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status, in a stream", "openai", true, "{\"type\":\"error\",\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status", "gemini", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status, in a stream", "gemini", true, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status", "anthropic", false, "{\"type\":\"error\",\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("an error code that is no error status, in a stream", "anthropic", true, "{\"type\":\"error\",\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status - boom"),
                new Case("a finished response with an error that is null", "openai", false, "{\"status\":\"completed\",\"error\":null,\"output\":[]}", "ok end_turn -/- []"),
                new Case("context_length_exceeded without a code", "openrouter", false, "{\"error\":{\"message\":\"too long\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}", "context_exceeded"),
                new Case("context_length_exceeded without a code, in a stream", "openrouter", true, "{\"error\":{\"message\":\"too long\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}", "context_exceeded"),
                new Case("an error object in a body", "gemini", false, "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Case("an error object in a body", "anthropic", false, "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}", "transient 529 overloaded_error: busy"),
                new Case("an error object in a body", "openai", false, "{\"error\":{\"code\":\"server_error\",\"message\":\"busy\"}}", "transient - server_error: busy"),
                new Case("an empty list of choices", "openai_compatible", false, "{\"choices\":[]}", "parse"),
                new Case("an empty output", "openai", false, "{\"output\":[]}", "ok end_turn -/- []"),
                new Case("an empty content", "anthropic", false, "{\"content\":[],\"stop_reason\":\"end_turn\"}", "ok end_turn -/- []"),
                new Case("a cut-off answer whose text has an input", "anthropic", false, "{\"content\":[{\"type\":\"text\",\"text\":\"a\",\"input\":null}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [text]"),
                new Case("a cut-off answer whose empty text has an input", "anthropic", false, "{\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"text\",\"text\":\"\",\"input\":{}}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [text]"),
                new Case("a cut-off answer that is an empty text with an input", "anthropic", false, "{\"content\":[{\"type\":\"text\",\"text\":\"\",\"input\":{}}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- []"),
                new Case("a choice that is null", "openai_compatible", false, "{\"choices\":[null]}", "parse"),
                new Case("a choice without a message", "openai_compatible", false, "{\"choices\":[{\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a choice whose message is null", "openai_compatible", false, "{\"choices\":[{\"message\":null,\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a choice that is null", "openrouter", false, "{\"choices\":[null]}", "parse"),
                new Case("a choice without a message", "openrouter", false, "{\"choices\":[{\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a choice whose message is null", "openrouter", false, "{\"choices\":[{\"message\":null,\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a text part without a text", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\"}]}]}", "parse"),
                new Case("a text part whose text is an object", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":{\"value\":\"a\"}}]}]}", "parse"),
                new Case("a text block without a text", "anthropic", false, "{\"content\":[{\"type\":\"text\"}],\"stop_reason\":\"end_turn\"}", "parse"),
                new Case("a text block whose text is an object", "anthropic", false, "{\"content\":[{\"type\":\"text\",\"text\":{\"value\":\"a\"}}],\"stop_reason\":\"end_turn\"}", "parse"),
                new Case("a prompt feedback without candidates", "gemini", false, "{\"promptFeedback\":{}}", "parse"),
                new Case("a null usageMetadata after a count", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2}}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":null}", "ok end_turn 5/2 [text]"),
                new Case("a message_delta with null usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":null}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"),
                new Case("a message_delta with no usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"),
                new Case("a call without any id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}]}", "ok tool_use -/- [tool_use openai-call:*]"),
                new Case("a call without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use openai-call:*]"),
                new Case("a call with only an item id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}]}", "ok tool_use -/- [tool_use fc_1]"),
                new Case("a call with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use fc_1]"),
                new Case("a call of the computer with only an item id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}]}", "ok tool_use -/- [tool_use cu_1]"),
                new Case("a call of the computer with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use cu_1]"),
                new Case("a call of the computer without any id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}]}", "ok tool_use -/- [tool_use openai-call:*]"),
                new Case("a call of the computer without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use openai-call:*]"),
                new Case("a call that ends after its response, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"in_progress\",\"call_id\":\"c\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"call_id\":\"c\"}}", "ok tool_use -/- [tool_use c]"),
                new Case("a text whose item ends twice, in a stream", "openai", true, "{\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [text]"),
                new Case("an index that is negative, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"f\",\"arguments\":\"{\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":-1,\"function\":{\"arguments\":\"}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use a]"),
                new Case("an index that is negative, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"a\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":-1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}\n{\"type\":\"content_block_stop\",\"index\":-1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n{\"type\":\"message_stop\"}", "ok tool_use -/- [tool_use a]"),
                new Case("a provider tool item that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"web_search_call\",\"id\":\"ws_1\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [provider_tool]"),
                new Case("an id before the name is not another call's", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use chat-call:*]"),
                new Case("an id and no name is no call", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- []"),
                new Case("adjacent thinking blocks without signatures", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"a\",\"signature\":\"\"},{\"type\":\"thinking\",\"thinking\":\"b\",\"signature\":\"\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks without signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"b\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks with only signatures", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"s\"},{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"t\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks with only signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"s\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"t\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("a thinking block with nothing in it", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}],\"stop_reason\":\"end_turn\"}", "ok end_turn -/- []"),
                new Case("a thinking block with nothing in it, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 []"),
                new Case("arguments that are an object (tool_calls)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]},\"finish_reason\":\"tool_calls\"}]}", "parse"),
                new Case("arguments that are an object, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"),
                new Case("arguments that are an object (length)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]},\"finish_reason\":\"length\"}]}", "parse"),
                new Case("arguments that are an object, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":{\"x\":1}}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"),
                new Case("arguments that are an object (completed)", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"completed\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are an object, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that are an object (incomplete)", "openai", false, "{\"status\":\"incomplete\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"incomplete\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are an object, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":{\"x\":1},\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"),
                new Case("an arguments delta that is an object", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":{\"x\":1}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that are a number (tool_calls)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]},\"finish_reason\":\"tool_calls\"}]}", "parse"),
                new Case("arguments that are a number, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"),
                new Case("arguments that are a number (length)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]},\"finish_reason\":\"length\"}]}", "parse"),
                new Case("arguments that are a number, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":1}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"),
                new Case("arguments that are a number (completed)", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"completed\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are a number, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that are a number (incomplete)", "openai", false, "{\"status\":\"incomplete\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"incomplete\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are a number, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":1,\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"),
                new Case("an arguments delta that is a number", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that are a list (tool_calls)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]},\"finish_reason\":\"tool_calls\"}]}", "parse"),
                new Case("arguments that are a list, in a stream (tool_calls)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"),
                new Case("arguments that are a list (length)", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]},\"finish_reason\":\"length\"}]}", "parse"),
                new Case("arguments that are a list, in a stream (length)", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":[]}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n[DONE]", "parse"),
                new Case("arguments that are a list (completed)", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"completed\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are a list, in a stream (completed)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that are a list (incomplete)", "openai", false, "{\"status\":\"incomplete\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"incomplete\",\"call_id\":\"c\"}]}", "parse"),
                new Case("arguments that are a list, in a stream (incomplete)", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":[],\"status\":\"incomplete\",\"call_id\":\"c\"}}\n{\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\"}}", "parse"),
                new Case("an arguments delta that is a list", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":[]}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a partial_json that is an object", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a partial_json that is a number", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":1}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("an input that is a list, at the start of its block", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":[]}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a null partial_json and a null input", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":null}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":null}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok tool_use 7/2 [tool_use t]"),
                new Case("null arguments", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":null}}]},\"finish_reason\":\"tool_calls\"}]}", "ok tool_use -/- [tool_use c]"),
                new Case("null arguments, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":null}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use -/- [tool_use c]"),
                new Case("a piece for a call that has ended", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"d\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"),
                new Case("a piece after the finish", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n[DONE]", "parse"),
                new Case("a piece for a call that never started", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "parse"),
                new Case("an empty piece for a call that has ended", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\"}}]}}]}\n[DONE]", "ok tool_use -/- [tool_use c]"),
                new Case("a call without a name that has arguments", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}", "parse"),
                new Case("a content that is a number", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":7},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a content that is a number, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":7},\"finish_reason\":null}]}\n[DONE]", "parse"),
                new Case("a content that is an object", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":{\"text\":\"a\"}},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a content that is an object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":{\"text\":\"a\"}},\"finish_reason\":null}]}\n[DONE]", "parse"),
                new Case("a content that is a boolean", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":true},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a content that is a boolean, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":true},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("a content that is an empty list", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- []"),
                new Case("a content that is an empty list, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- []"),
                new Case("a part whose type is empty", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"\"}]},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a part whose type is empty, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "parse"),
                new Case("reasoning beside a thinking part", "openai_compatible", false, "{\"choices\":[{\"message\":{\"reasoning_content\":\"a\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"b\"}]},{\"type\":\"text\",\"text\":\"c\"}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [thinking, text]"),
                new Case("reasoning beside a thinking part, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"reasoning_content\":\"a\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"b\"}]},{\"type\":\"text\",\"text\":\"c\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [thinking, text]"),
                new Case("a refusal beside a text part", "openai_compatible", false, "{\"choices\":[{\"message\":{\"refusal\":\"No.\",\"content\":[{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}", "ok filtered -/- [text, text]"),
                new Case("a refusal beside a text part, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"refusal\":\"No.\",\"content\":[{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok filtered -/- [text, text]"),
                new Case("a thinking part with neither text nor signature", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[]},{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [text]"),
                new Case("a thinking part with neither text nor signature, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[]},{\"type\":\"text\",\"text\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [text]"),
                new Case("two thinking parts with only a signature", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"s\"},{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"t\"}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [thinking, thinking]"),
                new Case("two thinking parts with only a signature, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"s\"},{\"type\":\"thinking\",\"thinking\":[],\"signature\":\"t\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [thinking, thinking]"),
                new Case("a thinking part whose thinking is a string", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"thinking\",\"thinking\":\"a\"}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [provider_tool]"),
                new Case("a thinking part whose thinking is a string, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":\"a\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"),
                new Case("a thinking part without thinking", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"thinking\"}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [provider_tool]"),
                new Case("a thinking part without thinking, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\"}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"),
                new Case("a thinking part with a text entry without text", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\"}]}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- [provider_tool]"),
                new Case("a thinking part with a text entry without text, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\"}]}]},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn -/- [provider_tool]"),
                new Case("a tool call that is no JSON object", "openai_compatible", false, "{\"choices\":[{\"message\":{\"tool_calls\":[\"x\"]},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a tool call that is no JSON object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[\"x\"]},\"finish_reason\":null}]}\n[DONE]", "parse"),
                new Case("a tool call that is null", "openai_compatible", false, "{\"choices\":[{\"message\":{\"tool_calls\":[null]},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a tool call that is null, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[null]},\"finish_reason\":null}]}\n[DONE]", "parse"),
                new Case("a function that is no JSON object", "openai_compatible", false, "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c\",\"function\":\"f\"}]},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a function that is no JSON object, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"c\",\"function\":\"f\"}]},\"finish_reason\":null}]}\n[DONE]", "parse"),
                new Case("a tool call without a function", "openai_compatible", false, "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c\"}]},\"finish_reason\":\"stop\"}]}", "parse"),
                new Case("a tool call whose type is empty", "openai_compatible", false, "{\"choices\":[{\"message\":{\"tool_calls\":[{\"id\":\"c\",\"type\":\"\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"stop\"}]}", "ok tool_use -/- [tool_use c]"),
                new Case("a call without a name and arguments", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"function\":{}}]},\"finish_reason\":\"stop\"}]}", "ok end_turn -/- []"),
                new Case("a delta for a call that has ended", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a delta for a call that never started", "openai", true, "{\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{}\"}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("arguments that come only in the item", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use c]"),
                new Case("arguments cut off that come only in the item", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "parse"),
                new Case("a call that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\",\"status\":\"completed\",\"call_id\":\"c\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use c]"),
                new Case("a computer call that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use -/- [tool_use cu_1]"),
                new Case("a refusal that comes only in the item", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"refusal\",\"refusal\":\"No.\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok filtered -/- [text]"),
                new Case("a refusal item", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"refusal\",\"refusal\":\"No.\"}]}", "ok filtered -/- [text]"),
                new Case("a refusal item, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"refusal\",\"refusal\":\"No.\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok filtered -/- [text]"),
                new Case("reasoning and text that come only in their items", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"T\"}],\"encrypted_content\":\"e\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking, text, text]"),
                new Case("text that came in deltas is not sent again", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"a\"},{\"type\":\"output_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [text]"),
                new Case("text and thinking at the start of their blocks", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"t\",\"signature\":\"s\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, text]"),
                new Case("no finishReason", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}", "parse"),
                new Case("no finishReason, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}", "parse"),
                new Case("no stop_reason", "anthropic", false, "{\"content\":[]}", "parse"),
                new Case("no stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("no finish_reason", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":\"a\"}}]}", "ok end_turn -/- [text]"),
                new Case("no finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n[DONE]", "ok end_turn -/- [text]"),
                new Case("a null finishReason", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":null}]}", "parse"),
                new Case("a null finishReason, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":null}]}", "parse"),
                new Case("a null stop_reason", "anthropic", false, "{\"content\":[],\"stop_reason\":null}", "parse"),
                new Case("a null stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":null},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("a null finish_reason", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":\"a\"},\"finish_reason\":null}]}", "ok end_turn -/- [text]"),
                new Case("a null finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n[DONE]", "ok end_turn -/- [text]"),
                new Case("an empty finishReason", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"\"}]}", "parse"),
                new Case("an empty finishReason, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]},\"finishReason\":\"\"}]}", "parse"),
                new Case("an empty stop_reason", "anthropic", false, "{\"content\":[],\"stop_reason\":\"\"}", "parse"),
                new Case("an empty stop_reason, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "parse"),
                new Case("an empty finish_reason", "openai_compatible", false, "{\"choices\":[{\"message\":{\"content\":\"a\"},\"finish_reason\":\"\"}]}", "ok end_turn -/- [text]"),
                new Case("an empty finish_reason, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"\"}]}\n[DONE]", "ok end_turn -/- [text]"),
                new Case("no candidate and no blockReason", "gemini", false, "{\"promptFeedback\":{},\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":3}}", "parse"),
                new Case("no candidate and no blockReason, in a stream", "gemini", true, "{\"promptFeedback\":{},\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":3}}", "parse"),
                new Case("no candidate and an empty blockReason", "gemini", false, "{\"promptFeedback\":{\"blockReason\":\"\"},\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":3}}", "parse"),
                new Case("no candidate and an empty blockReason, in a stream", "gemini", true, "{\"promptFeedback\":{\"blockReason\":\"\"},\"candidates\":[],\"usageMetadata\":{\"promptTokenCount\":3}}", "parse"),
                new Case("a response whose status is None", "openai", false, "{\"status\":null,\"output\":[]}", "ok end_turn -/- []"),
                new Case("a response whose status is None, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":null,\"output\":[]}}", "ok end_turn -/- []"),
                new Case("a response whose status is ", "openai", false, "{\"status\":\"\",\"output\":[]}", "ok end_turn -/- []"),
                new Case("a response whose status is , in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"\",\"output\":[]}}", "ok end_turn -/- []"),
                new Case("a response whose status is completed", "openai", false, "{\"status\":\"completed\",\"output\":[]}", "ok end_turn -/- []"),
                new Case("a response whose status is completed, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "ok end_turn -/- []"),
                new Case("a response whose status is incomplete", "openai", false, "{\"status\":\"incomplete\",\"output\":[]}", "ok max_tokens -/- []"),
                new Case("a response whose status is incomplete, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"incomplete\",\"output\":[]}}", "ok max_tokens -/- []"),
                new Case("a response whose status is queued", "openai", false, "{\"status\":\"queued\",\"output\":[]}", "parse"),
                new Case("a response whose status is queued, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"queued\",\"output\":[]}}", "parse"),
                new Case("a response whose status is in_progress", "openai", false, "{\"status\":\"in_progress\",\"output\":[]}", "parse"),
                new Case("a response whose status is in_progress, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"in_progress\",\"output\":[]}}", "parse"),
                new Case("a response whose status is cancelled", "openai", false, "{\"status\":\"cancelled\",\"output\":[]}", "parse"),
                new Case("a response whose status is cancelled, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"cancelled\",\"output\":[]}}", "parse"),
                new Case("a response whose status is other", "openai", false, "{\"status\":\"other\",\"output\":[]}", "parse"),
                new Case("a response whose status is other, in a stream", "openai", true, "{\"type\":\"response.completed\",\"response\":{\"status\":\"other\",\"output\":[]}}", "parse"),
                new Case("a refusal beside content and a call", "openai_compatible", false, "{\"choices\":[{\"message\":{\"refusal\":\"No.\",\"content\":\"a\",\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"},\"index\":0}]},\"finish_reason\":\"stop\"}]}", "ok filtered -/- [text, text, tool_use c]"),
                new Case("a refusal beside content and a call, in a stream", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"refusal\":\"No.\",\"content\":\"a\",\"tool_calls\":[{\"id\":\"c\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"},\"index\":0}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok filtered -/- [text, text, tool_use c]"),
                new Case("a count that a later usage leaves out", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":2}}\n[DONE]", "ok end_turn 5/2 []"),
                new Case("a count that a later usage gives as no count", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":-1,\"completion_tokens\":2.5}}\n[DONE]", "ok end_turn 5/1 []"),
                new Case("a usage that is no object", "openai_compatible", true, "{\"choices\":[{\"delta\":{},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1}}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":\"x\"}\n[DONE]", "ok end_turn 5/1 []"),
                new Case("a count that a later usageMetadata leaves out", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}],\"usageMetadata\":{\"promptTokenCount\":5,\"thoughtsTokenCount\":3}}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"candidatesTokenCount\":2}}", "ok end_turn 5/5 [text]"),
                new Case("a cost of '0.01'", "openrouter", false, "{\"choices\":[{\"message\":{}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"0.01\"}}", "ok end_turn 5/1 [] cost 0.01"),
                new Case("a cost of '0.01', in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"0.01\"}}\n[DONE]", "ok end_turn 5/1 [] cost 0.01"),
                new Case("a cost of 0.5", "openrouter", false, "{\"choices\":[{\"message\":{}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":0.5}}", "ok end_turn 5/1 [] cost 0.5"),
                new Case("a cost of 0.5, in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":0.5}}\n[DONE]", "ok end_turn 5/1 [] cost 0.5"),
                new Case("a cost of ''", "openrouter", false, "{\"choices\":[{\"message\":{}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"\"}}", "ok end_turn 5/1 []"),
                new Case("a cost of '', in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":\"\"}}\n[DONE]", "ok end_turn 5/1 []"),
                new Case("a cost of None", "openrouter", false, "{\"choices\":[{\"message\":{}}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":null}}", "ok end_turn 5/1 []"),
                new Case("a cost of None, in a stream", "openrouter", true, "{\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"cost\":null}}\n[DONE]", "ok end_turn 5/1 []"),
                new Case("a call in an answer that ends as end_turn", "anthropic", false, "{\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}],\"stop_reason\":\"end_turn\"}", "ok tool_use -/- [tool_use t]"),
                new Case("a call in an answer that ends as end_turn, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok tool_use 7/2 [tool_use t]"),
                new Case("reasoning and content in one chunk, then a refusal", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\",\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [thinking, text, text]"),
                new Case("content, then reasoning and a refusal in one chunk", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\",\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"),
                new Case("content, then reasoning, then a refusal", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning_content\":\"t\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"),
                new Case("reasoning and content in one chunk, then a refusal", "openrouter", true, "{\"choices\":[{\"delta\":{\"reasoning\":\"t\",\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [thinking, text, text]"),
                new Case("content, then reasoning and a refusal in one chunk", "openrouter", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning\":\"t\",\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"),
                new Case("content, then reasoning, then a refusal", "openrouter", true, "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n{\"choices\":[{\"delta\":{\"reasoning\":\"t\"}}]}\n{\"choices\":[{\"delta\":{\"refusal\":\"No.\"}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok filtered -/- [text, thinking, text]"),
                new Case("a summary of two parts", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}]}", "ok end_turn -/- [thinking a|b]"),
                new Case("a summary of two parts, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":1,\"delta\":\"b\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|b]"),
                new Case("a summary of two parts without deltas", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}]}", "ok end_turn -/- [thinking a|b]"),
                new Case("a summary of two parts without deltas, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|b]"),
                new Case("a summary whose first part is empty", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}]}", "ok end_turn -/- [thinking |b]"),
                new Case("a summary whose first part is empty, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":1,\"delta\":\"b\"}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"\"},{\"type\":\"summary_text\",\"text\":\"b\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking |b]"),
                new Case("a summary whose last part is empty", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"\"}]}]}", "ok end_turn -/- [thinking a|]"),
                new Case("a summary whose last part is empty, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[]}}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":0}\n{\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":0,\"summary_index\":0,\"delta\":\"a\"}\n{\"type\":\"response.reasoning_summary_part.added\",\"output_index\":0,\"summary_index\":1}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"a\"},{\"type\":\"summary_text\",\"text\":\"\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn -/- [thinking a|]"),
                new Case("a piece for a call that has ended, while another is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"u\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"),
                new Case("a piece for a call that never started, while one is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"),
                new Case("a piece for a call that has ended, while a server tool's is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"),
                new Case("a piece for a call that never started, while a server tool's is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"),
                new Case("a piece when no call is open", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "parse"),
                new Case("an empty piece for a call that has ended", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "ok tool_use -/- [tool_use t]"),
                new Case("a server tool's call and a call, open at once", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "ok tool_use -/- [tool_use t, provider_tool]"),
                new Case("two server tools' calls, open at once", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"u\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "ok end_turn -/- [provider_tool, provider_tool]"),
                new Case("a call before an empty text, cut off after it", "anthropic", false, "{\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}},{\"type\":\"text\",\"text\":\"\"}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [tool_use t]"),
                new Case("a call before an empty text, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [tool_use t]"),
                new Case("a call before a block of an unknown kind, cut off after it", "anthropic", false, "{\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}},{\"type\":\"other\"}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [tool_use t, provider_tool]"),
                new Case("a call before a block of an unknown kind, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [tool_use t, provider_tool]"),
                new Case("a server tool's call before an empty text, cut off after it", "anthropic", false, "{\"content\":[{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}},{\"type\":\"text\",\"text\":\"\"}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [provider_tool]"),
                new Case("a server tool's call before an empty text, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [provider_tool]"),
                new Case("a server tool's call before a block of an unknown kind, cut off after it", "anthropic", false, "{\"content\":[{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}},{\"type\":\"other\"}],\"stop_reason\":\"max_tokens\"}", "ok max_tokens -/- [provider_tool, provider_tool]"),
                new Case("a server tool's call before a block of an unknown kind, cut off after it, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{\"x\":1}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- [provider_tool, provider_tool]"),
                new Case("a block without a type", "anthropic", false, "{\"content\":[{\"text\":\"a\"}],\"stop_reason\":\"end_turn\"}", "parse"),
                new Case("a block without a type, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"),
                new Case("a block that is null", "anthropic", false, "{\"content\":[null],\"stop_reason\":\"end_turn\"}", "parse"),
                new Case("a block that is null, in a stream", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":null}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"),
                new Case("a text delta for a block of an unknown kind", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "parse"),
                new Case("a block of an unknown kind that never ends, cut off", "anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"other\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}", "ok max_tokens -/- []"),
                new Case("an output item without a type", "openai", false, "{\"output\":[{\"id\":\"x\"}]}", "parse"),
                new Case("an output item without a type, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"x\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"),
                new Case("an output item that is null", "openai", false, "{\"output\":[null]}", "parse"),
                new Case("an output item that is null, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":null}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"),
                new Case("a message part without a type", "openai", false, "{\"output\":[{\"type\":\"message\",\"content\":[{\"text\":\"a\"}]}]}", "parse"),
                new Case("a message part without a type, in a stream", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"text\":\"a\"}]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}", "parse"),
                new Case("a part that is null", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[null]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Case("a part that is null, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[null]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Case("a part with only a signature", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[{\"thoughtSignature\":\"s\"}]},\"finishReason\":\"STOP\"}]}", "ok end_turn -/- []"),
                new Case("a part with only a signature, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"thoughtSignature\":\"s\"}]},\"finishReason\":\"STOP\"}]}", "ok end_turn -/- []"),
                new Case("a thought that is a call", "gemini", false, "{\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true,\"functionCall\":{\"name\":\"f\"}}]},\"finishReason\":\"STOP\"}]}", "ok end_turn -/- [provider_tool]"),
                new Case("a thought that is a call, in a stream", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true,\"functionCall\":{\"name\":\"f\"}}]},\"finishReason\":\"STOP\"}]}", "ok end_turn -/- [provider_tool]"),
                new Case("a response.incomplete without a status, in a stream", "openai", true, "{\"type\":\"response.incomplete\",\"response\":{\"output\":[],\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}", "ok max_tokens -/- []"));

    }

    /** A call of a provider, as text. */
    private interface Outcome {
        String of(Provider provider);
    }

    /** Runs {@code call} on a provider whose server answers with the body, or with the events. */
    private static String answered(String kind, boolean stream, String body, Outcome call)
            throws IOException {
        return answered(kind, stream, body, ClientOptions.builder().build(), call);
    }

    private static String answered(
            String kind, boolean stream, String body, ClientOptions options, Outcome call)
            throws IOException {
        try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
            Thread.ofVirtual().start(() -> answerOnce(server, stream, body));
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("loopback", ProviderKind.fromWireValue(kind))
                                    .baseUrl("http://127.0.0.1:" + server.getLocalPort())
                                    .build());
            try (ProviderCredential credential = ProviderCredential.apiKey("k");
                    Provider provider = LlmProviders.create(profile, credential, options)) {
                return call.of(provider);
            } catch (LlmProviderException ex) {
                return describe(ex.error());
            }
        }
    }

    private static final LlmRequest REQUEST =
            LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();

    @ParameterizedTest
    @MethodSource("cases")
    void anAnswerIsReadByTheCommonRules(Case c) throws Exception {
        CancellationToken cancel = CancellationToken.create();
        String outcome =
                answered(
                        c.kind(),
                        c.stream(),
                        c.body(),
                        provider -> {
                            Chat chat = provider.chat().orElseThrow();
                            return describe(
                                    c.stream()
                                            ? chat.dispatchStream(REQUEST, cancel).collect()
                                            : chat.dispatch(REQUEST, cancel));
                        });
        assertEquals(c.expected(), outcome);
    }

    /** An answer with a type the client does not know, and the types the error names. */
    private record UnknownType(String kind, boolean stream, String body, List<String> types) {}

    private static final List<UnknownType> UNKNOWN_TYPES =
            List.of(
                    new UnknownType("anthropic", true, "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"invented_type\",\"body\":\"quoted\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"invented_delta\",\"body\":\"quoted\"}}", List.of("invented_type", "invented_delta")),
                    new UnknownType("openai", false, "{\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"invented_part\",\"body\":\"quoted\"}]}]}", List.of("invented_part")),
                    new UnknownType("openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"message\",\"content\":[{\"type\":\"invented_part\",\"body\":\"quoted\"}]}}", List.of("invented_part")));

    @Test
    void anErrorNamesTheUnknownTypeAndQuotesNothingElse() throws Exception {
        CancellationToken cancel = CancellationToken.create();
        for (UnknownType c : UNKNOWN_TYPES) {
            String detail =
                    answered(
                            c.kind(),
                            c.stream(),
                            c.body(),
                            provider -> {
                                Chat chat = provider.chat().orElseThrow();
                                LlmProviderException ex =
                                        assertThrows(
                                                LlmProviderException.class,
                                                () -> {
                                                    if (c.stream()) {
                                                        chat.dispatchStream(REQUEST, cancel).collect();
                                                    } else {
                                                        chat.dispatch(REQUEST, cancel);
                                                    }
                                                });
                                return assertInstanceOf(LlmProviderError.Parse.class, ex.error())
                                        .detail();
                            });
            for (String type : c.types()) {
                assertTrue(detail.contains(type), detail);
            }
            assertFalse(detail.contains("quoted"), detail);
        }
    }

    /**
     * Such inputs too: what the reader of a chat stream or of a speech stream gets, chunk by chunk,
     * and what the other operations give.
     */
    record Call(String name, String kind, String call, String body, String expected) {}

    static Stream<Call> calls() {
        return Stream.of(
                new Call("a call whose args are no object, after a text in its event", "gemini", "chunks", "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}]}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"},{\"functionCall\":{\"name\":\"f\",\"args\":[1]}}]},\"finishReason\":\"STOP\"}]}", "model_id text_delta parse"),
                new Call("a piece when no call is open", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"x\\\":1}\"}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "model_id tool_use_start tool_use_stop parse"),
                new Call("the citations of a text, when a server tool's call ends beside it", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"web_search\",\"input\":{}}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"web_search_result_location\",\"url\":\"https://example.com\",\"title\":\"t\",\"cited_text\":\"c\",\"encrypted_index\":\"e\"}}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}", "model_id text_delta citation provider_tool message_delta"),
                new Call("the citations of a text, when a call starts beside it", "anthropic", "chunks", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"web_search_result_location\",\"url\":\"https://example.com\",\"title\":\"t\",\"cited_text\":\"c\",\"encrypted_index\":\"e\"}}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"a\"}}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{}}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}", "model_id text_delta citation tool_use_start tool_use_stop message_delta"),
                new Call("a usage of []", "openai", "chunks", "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":[]}}", "model_id message_delta"),
                new Call("a usage of \"x\"", "openai", "chunks", "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":\"x\"}}", "model_id message_delta"),
                new Call("a usage of 3", "openai", "chunks", "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":3}}", "model_id message_delta"),
                new Call("a usage of {}", "openai", "chunks", "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{}}}", "model_id message_delta"),
                new Call("a usage of []", "openai_compatible", "chunks", "{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":[]}\n[DONE]", "model_id message_delta"),
                new Call("a usage of []", "anthropic", "chunks", "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":[]}", "model_id message_delta"),
                new Call("a usageMetadata of []", "gemini", "chunks", "{\"candidates\":[{\"finishReason\":\"STOP\"}],\"usageMetadata\":[]}", "model_id message_delta"),
                new Call("an error object in a body", "gemini", "embed", "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Call("an error object in a body", "gemini", "transcribe", "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Call("an error object in a body", "gemini", "generate_image", "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Call("an error object in a body", "gemini", "generate_speech", "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Call("an error object beside a vector that is null", "openai_compatible", "embed", "{\"error\":{\"code\":503,\"message\":\"busy\"},\"data\":[{\"index\":0,\"embedding\":null}]}", "transient 503 busy"),
                new Call("an error object beside a list that is an object", "openai_compatible", "embed", "{\"error\":{\"code\":503,\"message\":\"busy\"},\"data\":{}}", "transient 503 busy"),
                new Call("an error object beside a vector that is null", "gemini", "embed", "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"},\"embeddings\":[{\"values\":null}]}", "transient 503 UNAVAILABLE: busy"),
                new Call("a file that is no JSON object", "gemini", "generate_image", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":\"x\"},{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "ok"),
                new Call("a file that is no JSON object", "gemini", "generate_speech", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":\"x\"},{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "ok"),
                new Call("a file that is no JSON object", "gemini", "generate_speech_stream", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":\"x\"},{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "audio end"),
                new Call("a transcription that is no JSON object", "gemini", "transcribe", "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\",\"audioTranscription\":\"x\"}]},\"finishReason\":\"STOP\"}]}", "parse"),
                new Call("an empty finishReason", "gemini", "transcribe", "{\"candidates\":[{\"content\":{\"parts\":[{\"audioTranscription\":{\"text\":\"a\"}}]},\"finishReason\":\"\"}]}", "parse"),
                new Call("a finishReason of STOP", "gemini", "transcribe", "{\"candidates\":[{\"content\":{\"parts\":[{\"audioTranscription\":{\"text\":\"a\"}}]},\"finishReason\":\"STOP\"}]}", "ok"),
                new Call("an empty finishReason", "gemini", "generate_image", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"AAAA\"}}]},\"finishReason\":\"\"}]}", "parse"),
                new Call("a finishReason of STOP", "gemini", "generate_image", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "ok"),
                new Call("an empty finishReason", "gemini", "generate_speech", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"\"}]}", "parse"),
                new Call("a finishReason of STOP", "gemini", "generate_speech", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "ok"),
                new Call("an empty finishReason", "gemini", "generate_speech_stream", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"\"}]}", "audio parse"),
                new Call("a finishReason of STOP", "gemini", "generate_speech_stream", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]},\"finishReason\":\"STOP\"}]}", "audio end"),
                new Call("two parts with audio in one event, the second not base64", "gemini", "generate_speech_stream", "{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}}]}}]}\n{\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"AAAA\"}},{\"inlineData\":{\"mimeType\":\"audio/mpeg\",\"data\":\"A!\"}}]},\"finishReason\":\"STOP\"}]}", "audio parse"),
                new Call("an error object in a body that is not JSON", "openai_compatible", "generate_speech", "{\"error\":{\"type\":\"server_error\",\"message\":\"m\"},\"x\":NaN}", "parse"),
                new Call("an error object in a body", "openai_compatible", "generate_speech", "{\"error\":{\"type\":\"server_error\",\"message\":\"m\"}}", "transient - server_error: m"),
                new Call("more vectors than inputs", "openai", "embed", "{\"model\":\"m\",\"data\":[{\"index\":0,\"embedding\":[1]},{\"index\":1,\"embedding\":[1]}]}", "parse"),
                new Call("a number over the range of a vector's type", "openai", "embed", "{\"model\":\"m\",\"data\":[{\"index\":0,\"embedding\":[1e39]}]}", "parse"),
                new Call("a base64 vector that holds no number", "openai", "embed", "{\"model\":\"m\",\"data\":[{\"index\":0,\"embedding\":\"AADAfw==\"}]}", "parse"),
                new Call("a word that starts before the recording", "openai_compatible", "transcribe", "{\"text\":\"a\",\"words\":[{\"word\":\"a\",\"start\":-1,\"end\":1}]}", "parse"),
                new Call("a word whose time is a string", "openai_compatible", "transcribe", "{\"text\":\"a\",\"words\":[{\"word\":\"a\",\"start\":\"0\",\"end\":1}]}", "parse"),
                new Call("an entry without an id", "openai", "list_models", "{\"data\":[{\"id\":\"a\"},{\"object\":\"model\"}]}", "parse"),
                new Call("an entry without an id", "openai_compatible", "list_models", "{\"data\":[{\"id\":\"a\"},{\"object\":\"model\"}]}", "parse"),
                new Call("an entry without an id", "openrouter", "list_models", "{\"data\":[{\"id\":\"a\"},{\"name\":\"b\"}]}", "parse"),
                new Call("an entry without an id", "anthropic", "list_models", "{\"data\":[{\"id\":\"a\"},{\"display_name\":\"b\"}],\"has_more\":false}", "parse"),
                new Call("an entry without an id", "gemini", "list_models", "{\"models\":[{\"name\":\"models/a\"},{\"displayName\":\"b\"}]}", "parse"),
                new Call("an entry without an id", "system_one", "list_models", "{\"models\":[{\"name\":\"a\"},{\"description\":\"b\"}]}", "parse"),
                new Call("an entry whose id is empty", "openai", "list_models", "{\"data\":[{\"id\":\"\"}]}", "parse"),
                new Call("a fact of another type", "anthropic", "list_models", "{\"data\":[{\"id\":\"a\",\"display_name\":3,\"max_input_tokens\":\"many\"}],\"has_more\":false}", "ok a:-"),
                new Call("one of the two booleans of the input", "anthropic", "list_models", "{\"data\":[{\"id\":\"a\",\"capabilities\":{\"image_input\":{\"supported\":true}}}],\"has_more\":false}", "ok a:-"),
                new Call("a further page without a place to start", "anthropic", "list_models", "{\"data\":[{\"id\":\"a\"}],\"has_more\":true,\"last_id\":\"\"}", "parse"),
                new Call("a kind of data with a name of its own", "openrouter", "list_models", "{\"data\":[{\"id\":\"a\",\"architecture\":{\"input_modalities\":[\"text\",\"file\",\"smell\"]}}]}", "ok a:text+document+smell"));

    }

    @ParameterizedTest
    @MethodSource("calls")
    void aCallIsReadByTheCommonRules(Call c) throws Exception {
        boolean stream = c.call().equals("chunks") || c.call().equals("generate_speech_stream");
        assertEquals(
                c.expected(),
                answered(c.kind(), stream, c.body(), provider -> run(provider, c.call())));
    }

    /**
     * The body fails the call; {@code expected} is the input and output tokens stated in it. A
     * stream's events are one a line.
     */
    static Stream<Call> failedAnswers() {
        return Stream.of(
                new Call("a block without a type", "anthropic", "dispatch", "{\"content\":[{\"text\":\"a\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no answer to a question", "openai", "decide", "{\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no answer to a question", "openrouter", "decide", "{\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("a repeated key", "openrouter", "decide", "{\"answers\":{},\"answers\":{},\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no text", "openai", "transcribe", "{\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no text", "openai_compatible", "transcribe", "{\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no image", "openai", "generate_image", "{\"data\":[],\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no image", "openai_compatible", "generate_image", "{\"data\":[],\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "7/2"),
                new Call("no vector", "openai_compatible", "embed", "{\"data\":[],\"usage\":{\"prompt_tokens\":7}}", "7/-"),
                new Call("no vector", "gemini", "embed", "{\"embeddings\":[],\"usageMetadata\":{\"promptTokenCount\":7}}", "7/-"),
                new Call("a call whose args are no object", "gemini", "chunks", "{\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"f\",\"args\":[1]}}]}}],\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":2}}", "7/2"),
                new Call("an error object beside the usage", "openai_compatible", "chunks", "{\"error\":{\"message\":\"m\"},\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}", "7/2"),
                new Call("a failed response", "openai", "chunks", "{\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"m\"},\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}}", "7/2"),
                new Call("an error after an event without a chunk", "anthropic", "chunks", "{\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"m\"}}", "7/1"));
    }

    @ParameterizedTest
    @MethodSource("failedAnswers")
    void aFailedAnswerReportsTheUsageInIt(Call c) throws Exception {
        List<CallEndEvent> ended = new CopyOnWriteArrayList<>();
        LlmObserver observer =
                new LlmObserver() {
                    @Override
                    public void onCallEnd(CallEndEvent event) {
                        ended.add(event);
                    }
                };
        answered(
                c.kind(),
                c.call().equals("chunks"),
                c.body(),
                ClientOptions.builder().observer(observer).build(),
                provider -> run(provider, c.call()));
        CallEndEvent event = ended.getFirst();
        TokenUsage usage = event.usage();
        assertEquals(CallOutcome.ERROR, event.outcome());
        assertEquals(
                c.expected(),
                orDash(usage == null ? null : usage.inputTokens())
                        + "/"
                        + orDash(usage == null ? null : usage.outputTokens()));
    }

    private static String run(Provider provider, String call) {
        CancellationToken cancel = CancellationToken.create();
        SpeechRequest speech = new SpeechRequest("m", "a", SpeechFormat.MP3);
        switch (call) {
            case "chunks" -> {
                try (ChunkStream chunks =
                        provider.chat().orElseThrow().dispatchStream(REQUEST, cancel)) {
                    return describeChunks(chunks::next);
                }
            }
            case "generate_speech_stream" -> {
                try (SpeechStream chunks =
                        provider.speechGenerator()
                                .orElseThrow()
                                .generateSpeechStream(speech, cancel)) {
                    return describeChunks(chunks::next);
                }
            }
            case "list_models" -> {
                StringJoiner told = new StringJoiner(" ").add("ok");
                for (ModelInfo model : provider.listModels(cancel)) {
                    List<String> kinds = model.inputModalities();
                    told.add(model.id() + ":" + (kinds == null ? "-" : String.join("+", kinds)));
                }
                return told.toString();
            }
            case "dispatch" -> provider.chat().orElseThrow().dispatch(REQUEST, cancel);
            case "decide" ->
                    provider.decider()
                            .orElseThrow()
                            .decide(
                                    new DecisionRequest(
                                            "m",
                                            DecisionState.text("s"),
                                            List.of(Question.yesNo("q", "Q?"))),
                                    cancel);
            case "embed" ->
                    provider.embedder()
                            .orElseThrow()
                            .embed(new EmbeddingRequest("m", List.of("a")), cancel);
            case "transcribe" ->
                    provider.transcriber()
                            .orElseThrow()
                            .transcribe(
                                    new TranscriptionRequest(
                                            "m", MediaSource.base64("audio/wav", "AAAA")),
                                    cancel);
            case "generate_image" ->
                    provider.imageGenerator()
                            .orElseThrow()
                            .generateImage(new ImageRequest("m", "a"), cancel);
            case "generate_speech" ->
                    provider.speechGenerator().orElseThrow().generateSpeech(speech, cancel);
            default -> throw new AssertionError(call);
        }
        return "ok";
    }

    /** The kinds of a stream's chunks, then its error; a message_delta with counts says so. */
    private static String describeChunks(Supplier<? extends Optional<?>> next) {
        StringJoiner kinds = new StringJoiner(" ");
        try {
            for (Optional<?> chunk = next.get(); chunk.isPresent(); chunk = next.get()) {
                String kind =
                        chunk.get()
                                .getClass()
                                .getSimpleName()
                                .replaceAll("Chunk$", "")
                                .replaceAll("([a-z])([A-Z])", "$1_$2")
                                .toLowerCase(Locale.ROOT);
                boolean counted =
                        chunk.get() instanceof StreamingChunk.MessageDelta(_, var usage, _)
                                && usage != null;
                kinds.add(counted ? kind + "+usage" : kind);
            }
        } catch (LlmProviderException ex) {
            kinds.add(describe(ex.error()));
        }
        return kinds.toString();
    }

    /** A number the provider stated, or {@code -}. */
    private static String orDash(Number number) {
        return Objects.requireNonNullElse(number, "-").toString();
    }

    private static String describe(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Status(var status, var message) ->
                    "status " + orDash(status) + " " + message;
            case LlmProviderError.Transient(var status, var detail) ->
                    "transient " + orDash(status) + " " + detail;
            case LlmProviderError.ContextExceeded _ -> "context_exceeded";
            case LlmProviderError.Parse _ -> "parse";
            default -> error.toString();
        };
    }

    private static String describe(LlmResponse response) {
        String blocks =
                response.content().stream()
                        .map(
                                block ->
                                        switch (block) {
                                            case ContentBlock.Text _ -> "text";
                                            case ContentBlock.ProviderTool _ -> "provider_tool";
                                            case ContentBlock.ToolUse call ->
                                                    "tool_use "
                                                            + call.id()
                                                                    .replaceAll(
                                                                            "[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$",
                                                                            "*");
                                            case ContentBlock.Thinking(var text, _, _, _)
                                                    when text.contains("\n") ->
                                                    "thinking " + text.replace('\n', '|');
                                            case ContentBlock.Thinking _ -> "thinking";
                                            default -> block.toString();
                                        })
                        .collect(Collectors.joining(", "));
        String finish =
                switch (response.finishReason()) {
                    case FinishReason.EndTurn _ -> "end_turn";
                    case FinishReason.ToolUse _ -> "tool_use";
                    case FinishReason.MaxTokens _ -> "max_tokens";
                    case FinishReason.Filtered _ -> "filtered";
                    default -> response.finishReason().toString();
                };
        TokenUsage usage = response.usage();
        UpstreamRoute route = response.upstreamRoute();
        String cost =
                route == null || route.settledCostUsd() == null
                        ? ""
                        : " cost " + route.settledCostUsd();
        String input = orDash(usage == null ? null : usage.inputTokens());
        String output = orDash(usage == null ? null : usage.outputTokens());
        return "ok %s %s/%s [%s]%s".formatted(finish, input, output, blocks, cost);
    }

    /** Accepts one connection, reads its request and answers {@code 200} with the body. */
    private static void answerOnce(ServerSocket server, boolean stream, String events) {
        try (Socket socket = server.accept()) {
            StringBuilder head = new StringBuilder();
            int b;
            while (!head.toString().endsWith("\r\n\r\n")
                    && (b = socket.getInputStream().read()) != -1) {
                head.append((char) b);
            }
            int length =
                    head.toString()
                            .lines()
                            .map(line -> line.toLowerCase(Locale.ROOT).split(": *", 2))
                            .filter(field -> field[0].equals("content-length"))
                            .mapToInt(field -> Integer.parseInt(field[1]))
                            .findFirst()
                            .orElse(0);
            socket.getInputStream().readNBytes(length);
            String body =
                    stream
                            ? events.lines()
                                    .map(event -> "data: " + event + "\n\n")
                                    .collect(Collectors.joining())
                            : events;
            String contentType = stream ? "text/event-stream" : "application/json";
            String answer =
                    "HTTP/1.1 200 OK\r\ncontent-type: %s\r\nconnection: close\r\ncontent-length: %d\r\n\r\n%s"
                            .formatted(contentType, body.length(), body);
            socket.getOutputStream().write(answer.getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /** How a consumer ends a stream. */
    @FunctionalInterface
    private interface End {
        void of(ChunkStream stream, CancellationToken cancel);
    }

    private record Ended(String name, String lastEvent, End end) {}

    @Test
    void aStreamIsTornDownBeforeItsCallIsReported() throws IOException {
        List<Ended> cases =
                List.of(
                        new Ended("read to its end", "[DONE]", (stream, _) -> stream.collect()),
                        new Ended("failed", "{", (stream, _) -> drain(stream)),
                        new Ended(
                                "cancelled",
                                "[DONE]",
                                (stream, cancel) -> {
                                    cancel.cancel();
                                    drain(stream);
                                }),
                        new Ended("closed", "[DONE]", (stream, _) -> stream.close()));
        for (Ended c : cases) {
            List<String> order = new CopyOnWriteArrayList<>();
            ClientOptions options =
                    ClientOptions.builder()
                            .limiter((_, _) -> _ -> order.add("released"))
                            .observer(
                                    new LlmObserver() {
                                        @Override
                                        public void onCallEnd(CallEndEvent event) {
                                            order.add("reported");
                                        }
                                    })
                            .build();
            answered(
                    "openai_compatible",
                    true,
                    "{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n" + c.lastEvent(),
                    options,
                    provider -> {
                        CancellationToken cancel = CancellationToken.create();
                        c.end().of(
                                provider.chat().orElseThrow().dispatchStream(REQUEST, cancel),
                                cancel);
                        return "";
                    });
            assertEquals(List.of("released", "reported"), order, c.name());
        }
    }

    private static void drain(ChunkStream stream) {
        assertThrows(
                LlmProviderException.class,
                () -> {
                    while (stream.next().isPresent()) {
                        // Reads on.
                    }
                });
    }
}
