"""The body of a call that may upload files (`spec/v0.3.md` §7.3, §7.4): JSON, or
`multipart/form-data`."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from descoped_llm_client.adapters._common import json_body
from descoped_llm_client.adapters._provider_options import option_parts, with_options
from descoped_llm_client.error import LlmProviderError


@dataclass(frozen=True, slots=True)
class CallBody:
    """A body made and checked before the first attempt, ``provider_options`` merged in (spec §2.5,
    step 13). ``encode`` writes its bytes at each attempt, once the attempt is admitted (spec
    §6.2.1, step 2): text in it that is not well-formed fails there as ``configuration``. Every
    attempt of a call sends the same bytes."""

    content_type: str
    encode: Callable[[], bytes]


@dataclass(frozen=True, slots=True)
class FilePart:
    name: str
    filename: str
    media_type: str
    data: bytes


def json_call_body(body: Mapping[str, Any], options: Mapping[str, Any] | None) -> CallBody:
    merged = with_options(body, options)
    return CallBody("application/json", lambda: json_body(merged))


def form_call_body(
    fields: Sequence[tuple[str, str]],
    files: Sequence[FilePart],
    options: Mapping[str, Any] | None,
) -> CallBody:
    """A form (RFC 7578): the text parts, then the provider options, then the files."""
    taken = {name for name, _ in fields} | {file.name for file in files}
    parts = [*fields, *option_parts(options, taken)]
    boundary = secrets.token_hex(32)
    start = f"--{boundary}\r\nContent-Disposition: form-data; name="

    def encode() -> bytes:
        texts = "".join(f'{start}"{name}"\r\n\r\n{value}\r\n' for name, value in parts)
        chunks = [_encoded(texts)]
        for file in files:
            head = f'"{file.name}"; filename="{file.filename}"\r\nContent-Type: {file.media_type}'
            chunks += [_encoded(f"{start}{head}\r\n\r\n"), file.data, b"\r\n"]
        chunks.append(f"--{boundary}--\r\n".encode())
        return b"".join(chunks)

    return CallBody(f"multipart/form-data; boundary={boundary}", encode)


def _encoded(text: str) -> bytes:
    try:
        return text.encode()
    except UnicodeEncodeError:
        pass
    raise LlmProviderError.configuration("request is not encodable: UnicodeEncodeError")
