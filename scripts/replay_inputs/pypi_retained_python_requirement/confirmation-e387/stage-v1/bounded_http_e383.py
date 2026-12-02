"""Bounded HTTPS/HTTP 1.1 transfer for the E383 fixed commissioning plan."""
import re
import socket
import ssl
from time import monotonic

from prospect_e383 import SourceStop, checked, plan, sha, strict_document

CHUNK_OVERHEAD_CAP = 32_768


def request(path, frame):
    planned = {item["path"]: item["request_sha256"] for item in plan(frame)["queries"]}
    checked(path in planned, "path-outside-commissioning")
    cfg = frame["transport"]
    data = (f"GET {path} HTTP/1.1\r\nHost: {cfg['authority']}\r\n"
            f"Accept: {cfg['accept']}\r\nAccept-Encoding: {cfg['accept_encoding']}\r\n"
            f"User-Agent: {cfg['user_agent']}\r\nConnection: close\r\n\r\n").encode("ascii")
    checked(sha(data) == planned[path], "request-plan-mismatch")
    return data


class Wire:
    def __init__(self, recv):
        self.recv = recv
        self.pending = bytearray()

    def until(self, delimiter, limit, reason):
        while True:
            at = self.pending.find(delimiter)
            if at >= 0:
                end = at + len(delimiter)
                checked(end <= limit, reason)
                return self.take(end)
            remaining = limit - len(self.pending)
            checked(remaining > 0, reason)
            data = self.recv(min(4096, remaining))
            checked(bool(data), reason)
            self.pending.extend(data)

    def take(self, length):
        while len(self.pending) < length:
            data = self.recv(min(4096, length - len(self.pending)))
            checked(bool(data), "body-truncated")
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
        raise SourceStop("body-cap")


def parse_headers(header):
    lines = header[:-4].split(b"\r\n")
    status = re.fullmatch(rb"HTTP/1\.[01] ([0-9]{3})(?: [ -~]*)?", lines[0])
    checked(status is not None, "http-status-line")
    code = int(status[1])
    if code != 200:
        if 300 <= code < 400:
            raise SourceStop("http-redirect")
        raise SourceStop("http-rate-limit" if code == 429 else "http-non200")
    fields = {}
    for line in lines[1:]:
        name, separator, value = line.partition(b":")
        checked(separator and re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name), "http-header-field")
        checked(all(x == 9 or 32 <= x <= 126 for x in value), "http-header-field")
        fields.setdefault(name.lower(), []).append(value.strip(b" \t"))
    return fields


def single(fields, name):
    values = fields.get(name, [])
    checked(len(values) <= 1, "http-header-duplicate")
    return values[0] if values else None


def chunked_body(wire, cap, overhead_cap):
    output = bytearray()
    framing = 0
    while True:
        prefix = wire.until(b"\r\n", min(16, overhead_cap - framing), "chunk-framing")
        framing += len(prefix)
        checked(re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n", prefix), "chunk-framing")
        amount = int(prefix[:-2], 16)
        checked(amount <= cap - len(output), "body-cap")
        checked(framing + 2 <= overhead_cap, "chunk-framing")
        output.extend(wire.take(amount))
        checked(wire.take(2) == b"\r\n", "chunk-framing")
        framing += 2
        if not amount:
            return bytes(output)


def verified_response(recv, path, frame):
    cfg = frame["transport"]
    wire = Wire(recv)
    header = wire.until(b"\r\n\r\n", cfg["header_bytes_per_object"], "response-header-cap-or-truncation")
    fields = parse_headers(header)
    media = single(fields, b"content-type")
    expected_media = re.escape(cfg["accept"].encode("ascii"))
    checked(media is not None and re.fullmatch(
        expected_media + rb"(?:[ \t]*;[ \t]*charset=(?:utf-8|\x22utf-8\x22))?", media.lower()), "response-media")
    coding = single(fields, b"content-encoding")
    checked(coding is None or coding.lower() == b"identity", "response-encoding")
    checked(not any(name in fields for name in (b"content-range", b"location", b"trailer")), "response-scope")
    location = single(fields, b"content-location")
    checked(location is None or location in {path.encode("ascii"), b"https://pypi.org" + path.encode("ascii")},
            "response-content-location")

    serial = single(fields, b"x-pypi-last-serial")
    checked(serial is not None and re.fullmatch(rb"[1-9][0-9]{0,19}", serial), "response-header-serial")
    etag = single(fields, b"etag")
    checked(etag is not None and re.fullmatch(rb'(?:W/)?"[!#-~]{1,256}"', etag), "response-etag")
    size = single(fields, b"content-length")
    transfer = single(fields, b"transfer-encoding")
    cap = cfg["body_bytes_per_object"]
    if transfer is not None:
        checked(size is None and transfer.lower() == b"chunked", "response-framing")
        data = chunked_body(wire, cap, CHUNK_OVERHEAD_CAP)
        framing = "chunked"
    elif size is not None:
        checked(re.fullmatch(rb"[1-9][0-9]{0,8}", size), "response-length")
        length = int(size)
        checked(length <= cap, "body-cap")
        data = wire.take(length)
        framing = "length"
    else:
        data = wire.to_close(cap)
        framing = "close"
    checked(not wire.pending, "response-framing")
    doc = strict_document(data, frame)
    checked(isinstance(doc, dict) and isinstance(doc.get("meta"), dict), "response-meta-shape")
    declared = doc["meta"].get("_last-serial")
    checked(type(declared) is int and declared == int(serial), "response-serial-disagreement")
    return data, doc, {"body_bytes": len(data), "header_bytes": len(header), "body_sha256": sha(data),
                       "serial": declared, "etag": etag.decode("ascii"), "framing": framing}


def fetch(path, frame, round_deadline):
    data = request(path, frame)
    cfg = frame["transport"]
    host = cfg["authority"]
    deadline = min(round_deadline, monotonic() + cfg["socket_deadline_s"])

    def remaining():
        left = deadline - monotonic()
        checked(left > 0, "network-deadline")
        return left

    try:
        security = ssl.create_default_context()
        security.minimum_version = ssl.TLSVersion.TLSv1_2
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        checked(addresses, "dns-empty")
        family, kind, protocol, _, address = min(addresses, key=lambda item: item[0] != socket.AF_INET)
        with socket.socket(family, kind, protocol) as tcp:
            tcp.settimeout(remaining())
            tcp.connect(address)
            tcp.settimeout(remaining())
            with security.wrap_socket(tcp, server_hostname=host, suppress_ragged_eofs=False) as stream:
                stream.settimeout(remaining())
                stream.sendall(data)

                def recv(length):
                    stream.settimeout(remaining())
                    return stream.recv(length)

                return verified_response(recv, path, frame)
    except (OSError, ssl.SSLError):
        raise SourceStop("network-or-tls") from None
