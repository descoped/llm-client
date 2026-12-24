"""The server of the comparison: returns the response of each case and records the request."""

import base64
import socket
import struct
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qsl

# What a language's HTTP client adds on its own, and says nothing about the request of the library.
OWN_HEADERS = {
    *("accept", "accept-encoding", "accept-language", "connection", "content-length", "host"),
    *("http2-settings", "sec-fetch-mode", "transfer-encoding", "upgrade", "user-agent"),
}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128

    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.answers = answers
        self.requests: dict[str, list[dict[str, Any]]] = {}
        self.url = f"http://127.0.0.1:{self.server_port}"

    def get_request(self) -> tuple[socket.socket, Any]:
        # Closing with a reset leaves no port in TIME_WAIT, or thousands of calls use up the ports.
        connection, address = super().get_request()
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        return connection, address

    def shutdown_request(self, request: Any) -> None:
        self.close_request(request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exception(), ConnectionError):  # the client closed the connection
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    wbufsize = -1  # headers and body in one write, or the client waits for the second
    disable_nagle_algorithm = True
    server: Server

    def answer(self) -> None:
        body = self.body()
        path, _, query = self.path.partition("?")
        _, case, *rest = path.split("/")
        headers = {name.lower(): value for name, value in self.headers.items()}
        request = {
            "method": self.command,
            "path": "/".join(rest),
            "query": sorted(parse_qsl(query, keep_blank_values=True)),
            "headers": {name: headers[name] for name in sorted(set(headers) - OWN_HEADERS)},
            "body": body,
        }
        self.server.requests.setdefault(case, []).append(request)
        answer = self.server.answers[case]
        data = base64.b64decode(answer["body"])
        self.send_response_only(answer["status"])
        for name, value in answer["headers"].items():
            if name.lower() not in ("content-length", "transfer-encoding"):
                self.send_header(name, value)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = answer

    def body(self) -> bytes:
        if "transfer-encoding" not in self.headers:
            return self.rfile.read(int(self.headers.get("content-length") or 0))
        body = b""
        while size := int(self.rfile.readline().split(b";")[0], 16):
            body += self.rfile.read(size)
            self.rfile.readline()
        self.rfile.readline()
        return body

    def log_message(self, format: str, *args: Any) -> None:
        pass
