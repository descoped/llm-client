"""Trust anchors and client identity (`spec/v0.3.md` §6.6), given as PEM text."""

from __future__ import annotations

import base64
import codecs
import contextlib
import os
import re
import shutil
import ssl
import tempfile
import threading
from collections.abc import Generator
from typing import NoReturn, Self

import httpx

from descoped_llm_client.credential import _wipe_bytearray
from descoped_llm_client.error import LlmProviderError

#: The first line of a PEM block. Text outside the blocks is ignored.
_BLOCK = re.compile(rb"^[ \t]*-----BEGIN ([^\r\n]*)-----[ \t\r]*$", re.MULTILINE)
#: A whole block of base64 text, its lines at the start of the line.
_CERTIFICATE_BLOCK = re.compile(
    rb"^-----BEGIN CERTIFICATE-----[ \t\r]*\n"
    rb"([A-Za-z0-9+/=\s]*\n)"
    rb"-----END CERTIFICATE-----[ \t\r]*$",
    re.MULTILINE,
)
_CERTIFICATE = b"CERTIFICATE"
#: The unencrypted private keys: PKCS#8, PKCS#1 and SEC1.
_PRIVATE_KEYS = (b"PRIVATE KEY", b"RSA PRIVATE KEY", b"EC PRIVATE KEY")
#: OpenSSL writes it before an EC key; the key names its curve itself.
_EC_PARAMETERS = b"EC PARAMETERS"

_KEY_OPTION = "ClientIdentity.private_key_pem"
_KEY_RULE = "must be one unencrypted private key"


def _refused(option: str, rule: str) -> LlmProviderError:
    return LlmProviderError.configuration(f"{option} {rule}")


def _text(option: str, pem: object) -> bytes:
    """The bytes of a PEM text, after its byte order mark. A character that UTF-8 cannot hold is
    replaced: an encode error would carry the whole text in its ``.object``."""
    if not isinstance(pem, str):
        raise _refused(option, "must be a string")
    return pem.encode(errors="replace").removeprefix(codecs.BOM_UTF8)


def _read_certificates(option: str, pem: object, into: ssl.SSLContext) -> bytes:
    """The certificates of ``pem``, as DER in PEM blocks of their own, each of them readable and
    added to the authorities of ``into``."""
    text = _text(option, pem)
    labels = _BLOCK.findall(text)
    if not labels or any(label != _CERTIFICATE for label in labels):
        raise _refused(option, "must be one or more PEM certificates")
    blocks = _CERTIFICATE_BLOCK.findall(text)
    readable = len(blocks) == len(labels)
    chain = ""
    try:
        for block in blocks:
            der = base64.b64decode(b"".join(block.split()), validate=True)
            # One at a time: of several, OpenSSL may pass over one it cannot read.
            into.load_verify_locations(cadata=der)
            chain += ssl.DER_cert_to_PEM_cert(der)
    except (ValueError, ssl.SSLError):
        readable = False
    if not readable:
        raise _refused(option, "holds a certificate that cannot be read")
    return chain.encode()


class ClientIdentity:
    """The certificate and private key a provider presents to a server that asks for a client
    certificate.

    ``certificate_chain_pem`` starts with the client's own certificate; ``private_key_pem`` is its
    unencrypted key as PKCS#8, PKCS#1 or SEC1. The key is kept in a wipeable bytearray. A provider
    reads it once, when it is built, so the identity may be closed right after.
    """

    __slots__ = ("_chain", "_closed", "_key_buf")

    def __init__(self, certificate_chain_pem: str, private_key_pem: str) -> None:
        # A context of its own, which holds the chain alone: no trust store is read.
        check = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        chain = _read_certificates(
            "ClientIdentity.certificate_chain_pem", certificate_chain_pem, check
        )
        self._key_buf: bytearray = bytearray(_text(_KEY_OPTION, private_key_pem))
        self._chain: bytes = chain
        self._closed: bool = False
        labels = [label for label in _BLOCK.findall(self._key_buf) if label != _EC_PARAMETERS]
        if len(labels) != 1 or labels[0] not in _PRIVATE_KEYS:
            raise _refused(_KEY_OPTION, _KEY_RULE)
        self._present_in(check)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def redacted_string(self) -> str:
        return "<redacted:client_identity>"

    def _present_in(self, context: ssl.SSLContext) -> None:
        """Makes ``context`` present this identity. OpenSSL checks that the key belongs to the
        first certificate."""
        if self._closed:
            raise _refused("ClientOptions.client_identity", "has been closed")
        key = bytearray(self._key_buf)
        try:
            _load_cert_chain(context, self._chain, key)
            return
        except (OSError, RuntimeError):  # no pipe, no path to one, no thread
            pass
        finally:
            _wipe_bytearray(key)
        raise _refused("ClientIdentity", "cannot be given to the TLS stack, which reads it by path")

    def close(self) -> None:
        if not self._closed:
            _wipe_bytearray(self._key_buf)
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        if hasattr(self, "_key_buf"):
            _wipe_bytearray(self._key_buf)

    def __str__(self) -> str:
        return self.redacted_string()

    def __repr__(self) -> str:
        return self.redacted_string()

    def __format__(self, format_spec: str) -> str:
        return self.redacted_string()

    def to_dict(self) -> NoReturn:
        raise TypeError("ClientIdentity cannot be serialized to dict or JSON")

    def __getstate__(self) -> NoReturn:
        raise TypeError("ClientIdentity cannot be serialized")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ClientIdentity cannot be pickled")


def _no_password() -> NoReturn:
    """Asked for the password of an encrypted key, which in OpenSSL's older form has the label of
    an unencrypted one. Without this OpenSSL would ask on the terminal."""
    raise _refused(_KEY_OPTION, _KEY_RULE)


def _load_paths(context: ssl.SSLContext, chain_path: str, key_path: str) -> None:
    """Loads two paths that can be opened, so whatever fails is what they hold. Which of the two
    it is stays unknown: over a pipe Python reports an ``OSError`` of its own in place of
    OpenSSL's reason."""
    try:
        context.load_cert_chain(chain_path, key_path, _no_password)
        return
    except OSError:  # `ssl.SSLError` is one
        pass
    raise _refused(
        "ClientIdentity",
        "has a key that does not belong to its certificate, or that the TLS stack does not take",
    )


#: Held while pipes are open, and by a fork: a child that inherits the end that writes keeps the
#: reader waiting for as long as it lives.
_PIPES = threading.RLock()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_PIPES.acquire, after_in_parent=_PIPES.release, after_in_child=_PIPES.release
    )


def _load_through_pipes(context: ssl.SSLContext, chain: bytes, key: bytearray) -> None:
    with _PIPES, _pipe(chain) as chain_path, _pipe(key) as key_path:
        _load_paths(context, chain_path, key_path)


@contextlib.contextmanager
def _pipe(data: bytes | bytearray) -> Generator[str, None, None]:
    """A path that gives ``data`` to whoever reads it. A thread writes it, because a pipe may hold
    less than a long chain."""
    read_fd, write_fd = os.pipe()
    with open(read_fd, "rb", buffering=0) as reader:
        writer = threading.Thread(target=_write_to_pipe, args=(write_fd, data), daemon=True)
        try:
            writer.start()
        except BaseException:
            os.close(write_fd)
            raise
        try:
            path = f"/dev/fd/{read_fd}"
            os.close(os.open(path, os.O_RDONLY))  # fails where the system has no such path
            yield path
        finally:
            # Reads what is left, so that the writer never meets a broken pipe: its signal ends a
            # process that does not ignore it.
            rest = bytearray(4096)
            while reader.readinto(rest):
                pass  # the bytes stay in the buffer, which is wiped below
            writer.join()
            _wipe_bytearray(rest)


def _write_to_pipe(fd: int, data: bytes | bytearray) -> None:
    with (
        contextlib.suppress(OSError),
        open(fd, "wb", buffering=0) as pipe,
        memoryview(data) as view,
    ):
        sent = 0
        while sent < len(view):
            sent += pipe.write(view[sent:])


def _load_through_files(context: ssl.SSLContext, chain: bytes, key: bytearray) -> None:
    directory = tempfile.mkdtemp()  # only its owner can open it
    chain_path = os.path.join(directory, "chain.pem")
    key_path = os.path.join(directory, "key.pem")
    try:
        for path, data in ((chain_path, chain), (key_path, key)):
            with open(path, "xb", buffering=0, opener=_open_for_owner) as file:
                file.write(data)
        _load_paths(context, chain_path, key_path)
    finally:
        # An overwrite that fails must not keep the file from being deleted.
        with contextlib.suppress(OSError), open(key_path, "r+b", buffering=0) as file:
            file.write(bytes(len(key)))
            os.fsync(file.fileno())
        shutil.rmtree(directory)


def _open_for_owner(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


#: `load_cert_chain` takes only paths. Windows has none for a pipe; elsewhere the key never
#: reaches a file.
_load_cert_chain = _load_through_files if os.name == "nt" else _load_through_pipes


def verification(
    base_url: str | None, trust_anchors_pem: str | None, client_identity: ClientIdentity | None
) -> ssl.SSLContext | bool:
    """httpx's ``verify`` for a provider: its default, or a context with what the options ask for.
    Both options have no effect on a plain ``http://`` base URL, so they are refused there."""
    if trust_anchors_pem is None and client_identity is None:
        return True
    if base_url is not None and base_url.lower().startswith("http://"):
        raise LlmProviderError.configuration(
            "ClientOptions.trust_anchors_pem and client_identity have no effect on an http:// "
            "base URL"
        )
    if trust_anchors_pem is None:
        context = httpx.create_ssl_context()
    else:
        # Not `create_default_context`: this one never reads the default roots, and leaves out
        # `VERIFY_X509_STRICT`, which refuses private authorities that lack an extension.
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # An intermediate is an anchor of its own.
        context.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
        _read_certificates("ClientOptions.trust_anchors_pem", trust_anchors_pem, context)
    if client_identity is not None:
        client_identity._present_in(context)
    return context
