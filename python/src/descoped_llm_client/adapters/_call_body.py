"""The body of a call that may upload files (`spec/v0.1.md` §7.3, §7.4): JSON, or
`multipart/form-data`."""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from descoped_llm_client.adapters._common import json_body
from descoped_llm_client.adapters._provider_options import option_parts, with_options
from descoped_llm_client.error import LlmProviderError

#: The content type of a request body, and the body.
CallBody = tuple[str, bytes]


@dataclass(frozen=True, slots=True)
class FilePart:
    name: str
    filename: str
    media_type: str
    data: bytes


def json_call_body(body: Mapping[str, Any], options: Mapping[str, Any] | None) -> CallBody:
    return "application/json", json_body(with_options(body, options))


def form_call_body(
    fields: Sequence[tuple[str, str]],
    files: Sequence[FilePart],
    options: Mapping[str, Any] | None,
) -> CallBody:
    """A form (RFC 7578): the text parts, then the provider options, then the files."""
    taken = {name for name, _ in fields} | {file.name for file in files}
    boundary = secrets.token_hex(32)
    start = f"--{boundary}\r\nContent-Disposition: form-data; name="
    texts = "".join(
        f'{start}"{name}"\r\n\r\n{value}\r\n'
        for name, value in [*fields, *option_parts(options, taken)]
    )
    chunks = [_encoded(texts)]
    for file in files:
        head = f'"{file.name}"; filename="{file.filename}"\r\nContent-Type: {file.media_type}'
        chunks += [_encoded(f"{start}{head}\r\n\r\n"), file.data, b"\r\n"]
    chunks.append(f"--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _encoded(text: str) -> bytes:
    try:
        return text.encode()
    except UnicodeEncodeError:
        pass
    raise LlmProviderError.configuration("request is not encodable: UnicodeEncodeError")
