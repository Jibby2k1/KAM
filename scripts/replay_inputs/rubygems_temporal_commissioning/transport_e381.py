"""Read one fixed, public, identity-encoded Compact Index response."""
import base64
import binascii
import hashlib
import re
import socket
import ssl
from time import monotonic

from compact_e378 import require, Stop

HOST = "index.rubygems.org"


def request_bytes(path, frame):
    members = frame["roles"]["commissioning"]["members"]
    require(path in {m["path"] for m in members}, "path-outside-stage")
    return (f"GET {path} HTTP/1.1\r\n"
            f"Host: {HOST}\r\n"
            "Accept: text/plain\r\n"
            "Accept-Encoding: identity\r\n"
            "User-Agent: kam-e378-source-qualification/1\r\n"
            "Connection: close\r\n\r\n").encode("ascii")


class Wire:
    def __init__(self, recv):
        self.recv = recv
        self.pending = bytearray()

    def until(self, delimiter, limit, reason):
        while True:
            at = self.pending.find(delimiter)
            if at >= 0:
                end = at + len(delimiter)
                require(end <= limit, reason)
                return self.take(end)
            remaining = limit - len(self.pending)
            require(remaining > 0, reason)
            data = self.recv(min(4096, remaining))
            require(bool(data), reason)
            self.pending.extend(data)

    def take(self, length):
        while len(self.pending) < length:
            data = self.recv(min(4096, length - len(self.pending)))
            require(bool(data), "body-truncated")
            self.pending.extend(data)
        out = bytes(self.pending[:length])
        del self.pending[:length]
        return out

    def to_close(self, limit):
        output = bytearray(self.pending)
        self.pending.clear()
        while len(output) < limit:
            data = self.recv(min(4096, limit - len(output)))
            if not data:
                return bytes(output)
            output.extend(data)
        raise Stop("body-cap")


def parse_headers(header):
    lines = header[:-4].split(b"\r\n")
    status = re.fullmatch(rb"HTTP/1\.[01] ([0-9]{3})(?: [ -~]*)?", lines[0])
    require(status is not None, "http-status-line")
    code = int(status[1])
    if code != 200:
        if 300 <= code < 400:
            raise Stop("http-redirect")
        raise Stop("http-rate-limit" if code == 429 else "http-non200")
    fields = {}
    for line in lines[1:]:
        name, separator, value = line.partition(b":")
        require(separator and re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name), "http-header-field")
        require(all(x == 9 or 32 <= x <= 126 for x in value), "http-header-field")
        fields.setdefault(name.lower(), []).append(value.strip(b" \t"))
    return fields


def single(fields, name):
    values = fields.get(name, [])
    require(len(values) <= 1, "http-header-duplicate")
    return values[0] if values else None


def chunked_body(wire, cap, overhead_cap):
    output = bytearray()
    framing = 0
    while True:
        prefix = wire.until(b"\r\n", min(16, overhead_cap - framing), "chunk-framing")
        framing += len(prefix)
        require(re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n", prefix), "chunk-framing")
        amount = int(prefix[:-2], 16)
        require(amount <= cap - len(output), "body-cap")
        require(framing + 2 <= overhead_cap, "chunk-framing")
        output.extend(wire.take(amount))
        require(wire.take(2) == b"\r\n", "chunk-framing")
        framing += 2
        if not amount:
            return bytes(output)


_B64 = rb"([A-Za-z0-9+/]{43}=)"
_COLON = re.compile(rb"sha-256=:" + _B64 + rb":")
_QUOTED = re.compile(rb'sha-256="' + _B64 + rb'"')
_BARE = re.compile(rb"sha-256=" + _B64)


def decode_known_digest(value, patterns, reason):
    if value is not None:
        for shape, pattern in patterns:
            match = pattern.fullmatch(value)
            if match:
                encoded = match[1]
                try:
                    binary = base64.b64decode(encoded, validate=True)
                except binascii.Error:
                    break
                if len(binary) == 32 and base64.b64encode(binary) == encoded:
                    return binary, shape
                break
    raise Stop(reason)


def expected_digests(fields):
    expected, representation_shape = decode_known_digest(
        single(fields, b"repr-digest"), (("colon", _COLON), ("quoted", _QUOTED)), "repr-digest-shape")
    legacy = single(fields, b"digest")
    if legacy is None:
        return expected, representation_shape, "absent"
    companion, legacy_shape = decode_known_digest(
        legacy, (("bare", _BARE), ("quoted", _QUOTED)), "digest-shape")
    require(companion == expected, "digest-header-disagreement")
    return expected, representation_shape, legacy_shape


def verified_response(recv, config):
    wire = Wire(recv)
    header = wire.until(b"\r\n\r\n", config["header_cap_bytes"], "response-header-cap-or-truncation")
    fields = parse_headers(header)
    media = single(fields, b"content-type")
    require(media is not None and re.fullmatch(rb"text/plain(?:[ \t]*;[ \t]*charset=(?:utf-8|\x22utf-8\x22))?",
                                              media.lower()), "response-media")
    coding = single(fields, b"content-encoding")
    require(coding is None or coding.lower() == b"identity", "response-encoding")
    require(all(key not in fields for key in (b"content-range", b"location", b"trailer")), "response-scope")
    expected, representation_shape, legacy_shape = expected_digests(fields)
    length = single(fields, b"content-length")
    transfer = single(fields, b"transfer-encoding")
    cap = config["body_cap_bytes"]
    if transfer is not None:
        require(length is None and transfer.lower() == b"chunked", "response-framing")
        body = chunked_body(wire, cap, config["chunk_framing_cap_bytes"])
    elif length is not None:
        require(re.fullmatch(rb"[1-9][0-9]{0,8}", length), "response-length")
        count = int(length)
        require(count <= cap, "body-cap")
        body = wire.take(count)
    else:
        body = wire.to_close(cap)
    require(not wire.pending, "response-framing")
    digest = hashlib.sha256(body).digest()
    require(bool(body) and digest == expected, "repr-digest-mismatch")
    return body, {"body_bytes": len(body), "response_header_bytes": len(header),
                  "body_sha256": digest.hex(), "repr_digest_shape": representation_shape,
                  "legacy_digest_shape": legacy_shape}


def fetch(path, frame):
    request = request_bytes(path, frame)
    config = frame["request"]
    deadline = monotonic() + config["timeout_seconds_per_attempt"]

    def remaining():
        left = deadline - monotonic()
        require(left > 0, "network-deadline")
        return left

    try:
        security = ssl.create_default_context()
        security.minimum_version = ssl.TLSVersion.TLSv1_2
        addresses = socket.getaddrinfo(HOST, 443, type=socket.SOCK_STREAM)
        require(bool(addresses), "dns-empty")
        family, kind, protocol, _, address = min(addresses, key=lambda item: item[0] != socket.AF_INET)
        with socket.socket(family, kind, protocol) as tcp:
            tcp.settimeout(remaining())
            tcp.connect(address)
            tcp.settimeout(remaining())
            with security.wrap_socket(tcp, server_hostname=HOST) as stream:
                stream.settimeout(remaining())
                stream.sendall(request)

                def recv(length):
                    stream.settimeout(remaining())
                    return stream.recv(length)

                return verified_response(recv, config)
    except (OSError, ssl.SSLError):
        raise Stop("network-or-tls") from None
