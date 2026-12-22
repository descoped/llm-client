package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Locale;
import java.util.stream.Collectors;
import java.util.stream.Stream;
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
                new Case("an event that is null", "openai_compatible", true, "null", "parse"),
                new Case("a body that is a list", "openai_compatible", false, "[]", "parse"),
                new Case("an event that is a list", "openai_compatible", true, "[]", "parse"),
                new Case("a body that is a string", "openai_compatible", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openai_compatible", true, "\"x\"", "parse"),
                new Case("a body without an answer", "openai_compatible", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "openrouter", false, "null", "parse"),
                new Case("an event that is null", "openrouter", true, "null", "parse"),
                new Case("a body that is a list", "openrouter", false, "[]", "parse"),
                new Case("an event that is a list", "openrouter", true, "[]", "parse"),
                new Case("a body that is a string", "openrouter", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openrouter", true, "\"x\"", "parse"),
                new Case("a body without an answer", "openrouter", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "openai", false, "null", "parse"),
                new Case("an event that is null", "openai", true, "null", "parse"),
                new Case("a body that is a list", "openai", false, "[]", "parse"),
                new Case("an event that is a list", "openai", true, "[]", "parse"),
                new Case("a body that is a string", "openai", false, "\"x\"", "parse"),
                new Case("an event that is a string", "openai", true, "\"x\"", "parse"),
                new Case("a body without an answer", "openai", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "gemini", false, "null", "parse"),
                new Case("an event that is null", "gemini", true, "null", "parse"),
                new Case("a body that is a list", "gemini", false, "[]", "parse"),
                new Case("an event that is a list", "gemini", true, "[]", "parse"),
                new Case("a body that is a string", "gemini", false, "\"x\"", "parse"),
                new Case("an event that is a string", "gemini", true, "\"x\"", "parse"),
                new Case("a body without an answer", "gemini", false, "{\"id\":\"x\"}", "parse"),
                new Case("a body that is null", "anthropic", false, "null", "parse"),
                new Case("an event that is null", "anthropic", true, "null", "parse"),
                new Case("a body that is a list", "anthropic", false, "[]", "parse"),
                new Case("an event that is a list", "anthropic", true, "[]", "parse"),
                new Case("a body that is a string", "anthropic", false, "\"x\"", "parse"),
                new Case("an event that is a string", "anthropic", true, "\"x\"", "parse"),
                new Case("a body without an answer", "anthropic", false, "{\"id\":\"x\"}", "parse"),
                new Case("an error object without a message", "openai_compatible", false, "{\"error\":{\"type\":\"server_error\"}}", "transient 500 server_error: upstream stream error"),
                new Case("an error event without a message", "openai_compatible", true, "{\"error\":{\"type\":\"server_error\"}}", "transient 500 server_error: upstream stream error"),
                new Case("an error object without a message", "openrouter", false, "{\"error\":{\"code\":502}}", "transient 502 upstream stream error"),
                new Case("an error event without a message", "openrouter", true, "{\"error\":{\"code\":502}}", "transient 502 upstream stream error"),
                new Case("an error object without a message", "openai", false, "{\"type\":\"error\",\"error\":{\"type\":\"server_error\"}}", "transient 500 server_error: upstream stream error"),
                new Case("an error event without a message", "openai", true, "{\"type\":\"error\",\"error\":{\"type\":\"server_error\"}}", "transient 500 server_error: upstream stream error"),
                new Case("an error object without a message", "gemini", false, "{\"error\":{\"code\":503}}", "transient 503 upstream stream error"),
                new Case("an error event without a message", "gemini", true, "{\"error\":{\"code\":503}}", "transient 503 upstream stream error"),
                new Case("an error object without a message", "anthropic", false, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\"}}", "transient 500 api_error: upstream stream error"),
                new Case("an error event without a message", "anthropic", true, "{\"type\":\"error\",\"error\":{\"type\":\"api_error\"}}", "transient 500 api_error: upstream stream error"),
                new Case("an error code that is no error status", "openai_compatible", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status 400 boom"),
                new Case("an error code that is no error status, in a stream", "openai_compatible", true, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status 400 boom"),
                new Case("an error code that is no error status", "openrouter", false, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status 400 boom"),
                new Case("an error code that is no error status, in a stream", "openrouter", true, "{\"error\":{\"code\":1234,\"message\":\"boom\"}}", "status 400 boom"),
                new Case("context_length_exceeded without a code", "openrouter", false, "{\"error\":{\"message\":\"too long\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}", "context_exceeded"),
                new Case("context_length_exceeded without a code, in a stream", "openrouter", true, "{\"error\":{\"message\":\"too long\",\"metadata\":{\"error_type\":\"context_length_exceeded\"}}}", "context_exceeded"),
                new Case("an error object in a body", "gemini", false, "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"busy\"}}", "transient 503 UNAVAILABLE: busy"),
                new Case("an error object in a body", "anthropic", false, "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}", "transient 529 overloaded_error: busy"),
                new Case("an error object in a body", "openai", false, "{\"error\":{\"code\":\"server_error\",\"message\":\"busy\"}}", "transient 500 server_error: busy"),
                new Case("an empty list of choices", "openai_compatible", false, "{\"choices\":[]}", "ok end_turn 0/0 []"),
                new Case("an empty output", "openai", false, "{\"output\":[]}", "ok end_turn 0/0 []"),
                new Case("an empty content", "anthropic", false, "{\"content\":[]}", "ok end_turn 0/0 []"),
                new Case("a prompt feedback without candidates", "gemini", false, "{\"promptFeedback\":{}}", "ok end_turn 0/0 []"),
                new Case("a null usageMetadata after a count", "gemini", true, "{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"a\"}]}}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2}}\n{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"b\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":null}", "ok end_turn 5/2 [text]"),
                new Case("a message_delta with null usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":null}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"),
                new Case("a message_delta with no usage", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/1 []"),
                new Case("a call without any id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}]}", "ok tool_use 0/0 [tool_use openai-call:*]"),
                new Case("a call without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use 0/0 [tool_use openai-call:*]"),
                new Case("a call with only an item id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}]}", "ok tool_use 0/0 [tool_use fc_1]"),
                new Case("a call with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"function_call\",\"name\":\"f\",\"arguments\":\"{}\",\"status\":\"completed\",\"id\":\"fc_1\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use 0/0 [tool_use fc_1]"),
                new Case("a call of the computer with only an item id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}]}", "ok tool_use 0/0 [tool_use cu_1]"),
                new Case("a call of the computer with only an item id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"id\":\"cu_1\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use 0/0 [tool_use cu_1]"),
                new Case("a call of the computer without any id", "openai", false, "{\"status\":\"completed\",\"output\":[{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}]}", "ok tool_use 0/0 [tool_use openai-call:*]"),
                new Case("a call of the computer without any id, in a stream", "openai", true, "{\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"computer_call\",\"status\":\"completed\",\"actions\":[]}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok tool_use 0/0 [tool_use openai-call:*]"),
                new Case("a provider tool item that was never added", "openai", true, "{\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"type\":\"web_search_call\",\"id\":\"ws_1\",\"status\":\"completed\"}}\n{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}", "ok end_turn 0/0 [provider_tool]"),
                new Case("an id before the name is not another call's", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"name\":\"g\",\"arguments\":\"{}\"}}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n[DONE]", "ok tool_use 0/0 [tool_use chat-call:*]"),
                new Case("an id and no name is no call", "openai_compatible", true, "{\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\"}]}}]}\n{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n[DONE]", "ok end_turn 0/0 []"),
                new Case("adjacent thinking blocks without signatures", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"a\",\"signature\":\"\"},{\"type\":\"thinking\",\"thinking\":\"b\",\"signature\":\"\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks without signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"a\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"b\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks with only signatures", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"s\"},{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"t\"}],\"stop_reason\":\"end_turn\",\"usage\":{\"input_tokens\":7,\"output_tokens\":2}}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("adjacent thinking blocks with only signatures, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"s\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"t\"}}\n{\"type\":\"content_block_stop\",\"index\":1}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 [thinking, thinking]"),
                new Case("a thinking block with nothing in it", "anthropic", false, "{\"content\":[{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}],\"stop_reason\":\"end_turn\"}", "ok end_turn 0/0 []"),
                new Case("a thinking block with nothing in it, in a stream", "anthropic", true, "{\"type\":\"message_start\",\"message\":{\"model\":\"m\",\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n{\"type\":\"content_block_stop\",\"index\":0}\n{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n{\"type\":\"message_stop\"}", "ok end_turn 7/2 []"));
    }

    @ParameterizedTest
    @MethodSource("cases")
    void anAnswerIsReadByTheCommonRules(Case c) throws Exception {
        try (ServerSocket server = new ServerSocket(0, 1, InetAddress.getLoopbackAddress())) {
            Thread.ofVirtual().start(() -> answerOnce(server, c));
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("loopback", ProviderKind.fromWireValue(c.kind()))
                                    .baseUrl("http://127.0.0.1:" + server.getLocalPort())
                                    .build());
            LlmRequest request = LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
            CancellationToken cancel = CancellationToken.create();
            String outcome;
            try (ProviderCredential credential = ProviderCredential.apiKey("k");
                    Provider provider =
                            LlmProviders.create(
                                    profile, credential, ClientOptions.builder().build())) {
                Chat chat = provider.chat().orElseThrow();
                outcome =
                        describe(
                                c.stream()
                                        ? chat.dispatchStream(request, cancel).collect()
                                        : chat.dispatch(request, cancel));
            } catch (LlmProviderException ex) {
                outcome = describe(ex.error());
            }
            assertEquals(c.expected(), outcome);
        }
    }

    private static String describe(LlmProviderError error) {
        return switch (error) {
            case LlmProviderError.Status(int status, String message) ->
                    "status " + status + " " + message;
            case LlmProviderError.Transient(int status, String detail) ->
                    "transient " + status + " " + detail;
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
                                            case ContentBlock.Thinking _ -> "thinking";
                                            default -> block.toString();
                                        })
                        .collect(Collectors.joining(", "));
        String finish =
                switch (response.finishReason()) {
                    case FinishReason.EndTurn _ -> "end_turn";
                    case FinishReason.ToolUse _ -> "tool_use";
                    default -> response.finishReason().toString();
                };
        TokenUsage usage = response.usage();
        return "ok %s %d/%d [%s]"
                .formatted(finish, usage.inputTokens(), usage.outputTokens(), blocks);
    }

    /** Accepts one connection, reads its request and answers {@code 200} with the case's body. */
    private static void answerOnce(ServerSocket server, Case c) {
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
                    c.stream()
                            ? c.body()
                                    .lines()
                                    .map(event -> "data: " + event + "\n\n")
                                    .collect(Collectors.joining())
                            : c.body();
            String contentType = c.stream() ? "text/event-stream" : "application/json";
            String answer =
                    "HTTP/1.1 200 OK\r\ncontent-type: %s\r\nconnection: close\r\ncontent-length: %d\r\n\r\n%s"
                            .formatted(contentType, body.length(), body);
            socket.getOutputStream().write(answer.getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
