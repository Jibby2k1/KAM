"""Capture only the fixed, named GovInfo annual CFR directory/HEAD metadata."""
from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import socket
import ssl
import sys
from tempfile import mkstemp
import time
from urllib.parse import unquote, urlsplit


STUDY = "kam-e362-govinfo-annual-cfr-v1"
FRAME_SHA = "ec85be0ab3bc8191b031ed22d2398c7a5e1fb8afeb3ac7b0f17ddd9086d5f12d"
PROTOCOL_SHA = "ce2802838d03d7b0c3c16b4f8460f94bfd567b440097dff026bbb254a6630958"
HOST = "www.govinfo.gov"
ORIGIN = f"https://{HOST}"
TIMEOUT = 25
HERE = Path(__file__).resolve().parent
HEADER_NAME = re.compile(rb"[!#$%&'*+.\-^_`|~0-9A-Za-z]+")
CANONICAL_NUMBER = re.compile(r"(?:0|[1-9][0-9]{0,14})")
SIZE = re.compile(r"([0-9]{1,10}(?:\.[0-9]{1,3})?)\s*(B|BYTES?|KIB|MIB|GIB|KB|MB|GB)", re.I)
STAMP = re.compile(r"([0-9]{1,2})-([A-Za-z]{3})-([0-9]{4}) ([0-9]{2}):([0-9]{2})(?: GMT)?")
MONTHS = {name: i for i, name in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
HEXDIGEST = re.compile(r"[0-9a-f]{64}")
STATUS = re.compile(rb"HTTP/1\.[01] ([1-5][0-9][0-9])(?: [\x20-\x7e]*)?\r\n")
CHUNK = re.compile(rb"[0-9A-Fa-f]{1,10}\r\n")
NATIVE_PHASES = ("commissioning", "replication")


class Stop(ValueError):
    pass


def require(predicate, reason):
    if not predicate:
        raise Stop(reason)


def sha(value):
    return sha256(value).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def decode_json(raw):
    def distinct(pairs):
        value = dict(pairs)
        require(len(value) == len(pairs), "invalid-json")
        return value

    def no_constant(_):
        raise Stop("invalid-json")

    return json.loads(raw, object_pairs_hook=distinct, parse_constant=no_constant)


def read_pin(path, expected, cap):
    require(isinstance(expected, str) and HEXDIGEST.fullmatch(expected), "invalid-digest")
    with path.open("rb") as source:
        value = source.read(cap + 1)
    require(0 < len(value) <= cap and sha(value) == expected, "pinned-file-mismatch")
    return value


def atomic_write(path, payload):
    descriptor, provisional = mkstemp(prefix=".partial-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.link(provisional, path)
    finally:
        os.unlink(provisional)


def save(path, value):
    atomic_write(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


@dataclass
class Budget:
    limit: int
    used: int = 0

    def allowance(self, wanted):
        permitted = min(wanted, self.limit - self.used)
        require(permitted > 0, "metadata-total-cap")
        return permitted


class Wire:
    def __init__(self, stream, budget, raw, before_read):
        self.stream = stream
        self.budget = budget
        self.raw = raw
        self.before_read = before_read

    def read(self, size):
        self.before_read()
        value = self.stream.read(self.budget.allowance(size))
        self.budget.used += len(value)
        self.raw.extend(value)
        return value

    def line(self, cap, stop):
        line = bytearray()
        while len(line) < cap:
            item = self.read(1)
            require(item, "incomplete-response")
            line.extend(item)
            if item == b"\n":
                require(line.endswith(b"\r\n"), "noncanonical-http-framing")
                return bytes(line)
        raise Stop(stop)

    def exact(self, size):
        result = bytearray()
        while len(result) < size:
            chunk = self.read(min(8192, size - len(result)))
            require(chunk, "incomplete-response")
            result.extend(chunk)
        return bytes(result)


def positive_length(value):
    require(value is not None and CANONICAL_NUMBER.fullmatch(value), "content-length")
    number = int(value)
    require(number > 0, "content-length")
    return number


def receive(wire, method, caps):
    start = wire.line(caps["response_headers"], "response-header-cap")
    m = STATUS.fullmatch(start)
    require(m is not None, "status-line")
    if int(m[1]) in range(300, 400):
        raise Stop("redirect-blocked")
    require(m[1] == b"200", "unexpected-http-status")
    headers = {}
    repeated = {"accept-ranges", "cache-control", "server-timing", "vary"}
    while True:
        wanted = caps["response_headers"] - len(wire.raw)
        require(wanted > 0, "response-header-cap")
        line = wire.line(wanted, "response-header-cap")
        if line == b"\r\n":
            break
        key, sep, value = line[:-2].partition(b":")
        require(sep and HEADER_NAME.fullmatch(key) and not any(c < 32 and c != 9 or c == 127 for c in value),
                "invalid-header")
        key = key.decode("ascii").lower()
        require(key not in headers or key in repeated, "duplicate-header")
        value = value.decode("iso-8859-1").strip(" \t")
        headers[key] = headers.get(key, value) + ", " + value if key in headers else value
    require(not (set(headers) & {"location", "refresh", "set-cookie", "set-cookie2",
                                 "content-range", "content-location"}), "redirect-cookie-or-range-header")
    require(headers.get("content-encoding", "identity").lower() == "identity", "content-encoding")
    media = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    transfer = headers.get("transfer-encoding")
    declared = headers.get("content-length")
    require(not (transfer and declared), "ambiguous-transfer-framing")
    if method == "HEAD":
        require(media in {"application/xml", "text/xml"}, "head-is-not-xml")
        require(transfer is None, "head-transfer-encoding")
        return headers, b"", positive_length(declared)

    require(method == "GET" and media == "text/html", "listing-is-not-html")
    cap = caps["listing_response_body"]
    if declared is not None:
        count = positive_length(declared)
        require(count <= cap, "listing-body-cap")
        return headers, wire.exact(count), None
    require(transfer is not None and transfer.lower() == "chunked", "ambiguous-transfer-framing")
    output = bytearray()
    frame_bytes = 0
    while True:
        line = wire.line(16, "chunk-size-line")
        require(CHUNK.fullmatch(line), "chunk-size-line")
        size = int(line[:-2], 16)
        frame_bytes += len(line) + 2
        require(frame_bytes <= caps["response_headers"], "chunk-framing-cap")
        require(size <= cap - len(output), "listing-body-cap")
        if size == 0:
            require(wire.exact(2) == b"\r\n", "chunk-trailers")
            break
        output.extend(wire.exact(size))
        require(wire.exact(2) == b"\r\n", "chunk-framing")
    require(output, "incomplete-response")
    return headers, bytes(output), None


def request_bytes(method, url):
    parsed = urlsplit(url)
    require(parsed.scheme == "https" and parsed.netloc == HOST and not parsed.query and not parsed.fragment,
            "unregistered-request")
    require(method in {"GET", "HEAD"} and re.fullmatch(r"/bulkdata/CFR/[0-9]{4}/title-[0-9]{2}"
            r"(?:/CFR-[0-9]{4}-title[0-9]{2}-vol1\.xml)?", parsed.path), "unregistered-request")
    require(parsed.path.endswith(".xml") == (method == "HEAD"), "native-body-forbidden")
    media = "text/html" if method == "GET" else "application/xml,text/xml"
    return (f"{method} {parsed.path} HTTP/1.1\r\nHost: {HOST}\r\nConnection: close\r\n"
            f"User-Agent: KAM-E362-source-metadata/1\r\nAccept: {media}\r\nAccept-Encoding: identity\r\n\r\n").encode()


def transport(method, url, caps, budget, raw):
    request = request_bytes(method, url)
    deadline = time.monotonic() + TIMEOUT

    def adjust(wrapped):
        left = deadline - time.monotonic()
        require(left > 0, "request-timeout")
        wrapped.settimeout(left)

    try:
        family, socktype, proto, _, address = socket.getaddrinfo(HOST, 443, type=socket.SOCK_STREAM)[0]
        with socket.socket(family, socktype, proto) as base:
            adjust(base)
            base.connect(address)
            with ssl.create_default_context().wrap_socket(base, server_hostname=HOST) as wrapped:
                adjust(wrapped)
                wrapped.sendall(request)
                # Unbuffered reads preserve the application-byte request caps and avoid reading a HEAD body.
                with wrapped.makefile("rb", buffering=0) as stream:
                    return receive(Wire(stream, budget, raw, lambda: adjust(wrapped)), method, caps)
    except TimeoutError:
        raise Stop("request-timeout") from None
    except OSError:
        raise Stop("tls-or-transport-stop") from None


def words(value):
    return " ".join(value.split())


class Listing(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.row = self.cell = self.link = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            require(self.row is None, "listing-row-nesting")
            self.row = {"attrs": attrs, "cells": [], "links": []}
        elif tag in {"td", "th"} and self.row is not None:
            require(self.cell is None, "listing-cell-nesting")
            self.cell = []
        elif tag == "a" and self.row is not None:
            require(self.link is None, "listing-link-nesting")
            self.link = [attrs, []]

    def handle_endtag(self, tag):
        if tag == "a" and self.link is not None:
            self.row["links"].append(self.link)
            self.link = None
        elif tag in {"td", "th"} and self.cell is not None:
            require(self.link is None, "listing-link-nesting")
            self.row["cells"].append(words("".join(self.cell)))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            require(self.cell is None and self.link is None, "listing-row-nesting")
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.link is not None:
            self.link[1].append(data)


def attributes(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate-listing-attribute")
    return data


def decode_href(link):
    require(isinstance(link, str) and not re.search(r"[^\x21-\x7e]", link), "unsafe-listing-href")
    for encoded in re.findall(r"%([0-9a-fA-F]{2})", link):
        require(re.fullmatch(r"[A-Za-z0-9._~-]", chr(int(encoded, 16))), "unsafe-listing-href")
    require(not re.search(r"%(?![0-9a-fA-F]{2})", link) and "\\" not in link, "unsafe-listing-href")
    return unquote(link)


def printed_stamp(text):
    m = STAMP.fullmatch(text)
    if m is None:
        return None
    day, month, year, hour, minute = m.groups()
    try:
        return datetime(int(year), MONTHS[month.title()], int(day), int(hour), int(minute),
                        tzinfo=timezone.utc).isoformat()
    except (ValueError, KeyError):
        raise Stop("invalid-listing-clock") from None


def size_range(text, length):
    m = SIZE.fullmatch(text)
    require(m is not None, "invalid-listing-size")
    count, unit = m.groups()
    unit = unit.upper()
    scale = {"K": 1, "M": 2, "G": 3}.get(unit[0], 0)
    steps = (1024,) if unit in {"KIB", "MIB", "GIB"} else (1000, 1024)
    rounded = Decimal(count)
    resolution = Decimal(1).scaleb(rounded.as_tuple().exponent)
    for base in steps:
        factor = base ** scale
        if abs(Decimal(length) - rounded * factor) <= resolution * factor:
            return True
    return False


def listing_identity(body, edition):
    target = edition["package_id"] + ".xml"
    reader = Listing()
    reader.feed(body.decode("utf-8", errors="strict"))
    reader.close()
    require(reader.row is None, "incomplete-listing-row")
    hits = []
    for row in reader.rows:
        claims = [value for key, value in row["attrs"] if key == "data-name"]
        anchors = []
        for attrs, content in row["links"]:
            values = [value for key, value in attrs if key == "href" and isinstance(value, str)]
            label = words("".join(content))
            tails = [re.split(r"[?#]", href, maxsplit=1)[0].rsplit("/", 1)[-1] for href in values]
            if label == target or any(unquote(x) == target for x in tails):
                anchors.append((attrs, label))
        if target in claims or target in row["cells"] or anchors:
            hits.append((row, anchors))
    require(len(hits) == 1, "missing-or-duplicate-listing-row")
    row, anchors = hits[0]
    row_attrs = attributes(row["attrs"])
    require(row_attrs.get("data-name") == target and row["cells"].count(target) == 1,
            "inconsistent-publisher-row-identity")
    require(len(anchors) == 1, "missing-or-duplicate-listing-href")
    values, label = anchors[0]
    href = decode_href(attributes(values).get("href"))
    approved = edition["xml_metadata"]["url"]
    require(label == target and href in {approved, approved.removeprefix(ORIGIN)}, "unapproved-listing-href")
    sizes = [value for value in row["cells"] if SIZE.fullmatch(value)]
    stamps = [printed_stamp(value) for value in row["cells"] if STAMP.fullmatch(value)]
    require(len(sizes) == len(stamps) == 1 and stamps[0] is not None, "missing-or-duplicate-listing-metadata")
    designated_date = row_attrs.get("data-date")
    require(isinstance(designated_date, str) and printed_stamp(words(designated_date)) == stamps[0],
            "inconsistent-publisher-row-date")
    designated_size = row_attrs.get("data-size")
    require(isinstance(designated_size, str) and (words(designated_size).upper() == sizes[0].upper()
            or CANONICAL_NUMBER.fullmatch(designated_size)), "inconsistent-publisher-row-size")
    return {"publisher_listed_size": sizes[0], "publisher_listed_object_modified_gmt": stamps[0],
            "publisher_listed_exact_size_if_numeric": int(designated_size)
            if CANONICAL_NUMBER.fullmatch(designated_size) else None,
            "edition_id": edition["package_id"]}


def phase_rows(frame, phase):
    return [edition for block in frame["frames"] if block["role"] == phase for edition in block["editions"]]


def prior_admission(args, frame):
    if args.phase == "commissioning":
        require(not any((args.commissioning_metadata, args.commissioning_metadata_sha256,
                         args.commissioning_source, args.commissioning_source_sha256)), "unexpected-prior-phase-input")
        return 0, 0
    require(all((args.commissioning_metadata, args.commissioning_metadata_sha256,
                 args.commissioning_source, args.commissioning_source_sha256)), "commissioning-source-gate-required")
    known = decode_json(read_pin(args.commissioning_metadata, args.commissioning_metadata_sha256, 4096))
    source = decode_json(read_pin(args.commissioning_source, args.commissioning_source_sha256, 4096))
    require(isinstance(known, dict) and known.get("study") == STUDY and known.get("phase") == "commissioning"
            and known.get("status") == "metadata-qualified" and known.get("frame_sha256") == FRAME_SHA
            and known.get("protocol_sha256") == PROTOCOL_SHA and known.get("metadata_requests_attempted") == 8
            and known.get("raw_metadata_exported") is False
            and known.get("native_xml_bodies_requested") == 0 and known.get("xml_heads_validated") == 4
            and known.get("directory_rows_validated") == 4
            and type(known.get("metadata_response_bytes")) is int and
            0 < known["metadata_response_bytes"] <= frame["byte_caps"]["metadata_total"]
            and type(known.get("declared_native_xml_bytes")) is int and
            0 < known["declared_native_xml_bytes"] <= frame["byte_caps"]["xml_body_total"],
            "commissioning-metadata-gate-required")
    scope = source.get("matched_pairs_by_title") if isinstance(source, dict) else None
    require(isinstance(scope, dict) and set(scope) == {"13", "16"} and
            all(type(v) is int and v >= 2 for v in scope.values()) and sum(scope.values()) >= 6
            and source.get("study") == STUDY and source.get("phase") == "commissioning"
            and source.get("status") == "source-qualified" and source.get("frame_sha256") == FRAME_SHA
            and source.get("protocol_sha256") == PROTOCOL_SHA and
            source.get("commissioning_metadata_sha256") == args.commissioning_metadata_sha256
            and source.get("complete_volume_objects_verified") == 4
            and type(source.get("semantic_unit_class_count")) is int
            and 2 <= source["semantic_unit_class_count"] <= 3 and source.get("replication_xml_opened") is False,
            "commissioning-source-gate-required")
    return known["metadata_response_bytes"], known["declared_native_xml_bytes"]


def capture(output, frame, phase, prior_bytes, prior_declared, fetch=transport):
    caps = frame["byte_caps"]
    budget = Budget(caps["metadata_total"], prior_bytes)
    editions = phase_rows(frame, phase)
    heads = directories = attempted = declared = 0
    status = "metadata-qualified"
    reason = None
    for index, edition in enumerate(editions):
        entry = None
        for kind in ("listing", "xml_metadata"):
            req = edition[kind]
            attempted += 1
            raw = bytearray()
            response_complete = False
            receipt = {"frame_sha256": FRAME_SHA, "captured_utc": now(),
                       "method": req["method"], "url": req["url"]}
            try:
                headers, body, length = fetch(req["method"], req["url"], caps, budget, raw)
                response_complete = True
                require(isinstance(headers, dict), "invalid-response")
                if kind == "listing":
                    entry = listing_identity(body, edition)
                    receipt.update(entry)
                    directories += 1
                else:
                    require(entry is not None and type(length) is int and 0 < length <= caps["xml_body_each"],
                            "xml-object-cap")
                    require(prior_declared + declared + length <= caps["xml_body_total"], "all-xml-object-cap")
                    require(size_range(entry["publisher_listed_size"], length), "listing-head-size-mismatch")
                    require(entry["publisher_listed_exact_size_if_numeric"] in (None, length),
                            "listing-head-size-mismatch")
                    modified = headers.get("last-modified")
                    if modified is not None:
                        try:
                            modified_date = parsedate_to_datetime(modified)
                            require(modified_date.tzinfo is not None, "http-last-modified")
                        except (ValueError, TypeError, OverflowError):
                            raise Stop("http-last-modified") from None
                    receipt.update({"declared_content_length": length, "content_type": headers["content-type"],
                                    "last_modified": modified, "etag": headers.get("etag")})
                    heads += 1
                    declared += length
            except Stop as failure:
                status, reason = "metadata-stopped", str(failure)
            except (UnicodeError, ValueError):
                status, reason = "metadata-stopped", "metadata-decode"
            stem = f"{index:02d}-{kind.replace('_', '-')}"
            if raw:
                atomic_write(output / f"{stem}.private.http", raw)
            receipt.update({"captured_response_bytes": len(raw), "response_sha256": sha(raw) if raw else None,
                            "metadata_response_framing_completed": response_complete,
                            "status": "verified" if reason is None else "stopped", "reason": reason})
            save(output / f"{stem}.private.json", receipt)
            if reason is not None:
                break
        if reason is not None:
            break
    return {"study": STUDY, "phase": phase, "status": status, "reason": reason,
            "frame_sha256": FRAME_SHA, "protocol_sha256": PROTOCOL_SHA,
            "fixed_target_editions": len(editions), "metadata_requests_attempted": attempted,
            "metadata_response_bytes": budget.used - prior_bytes,
            "cumulative_metadata_response_bytes": budget.used,
            "declared_native_xml_bytes": declared,
            "cumulative_declared_native_xml_bytes": declared + prior_declared,
            "directory_rows_validated": directories, "xml_heads_validated": heads,
            "native_xml_bodies_requested": 0, "redirects_followed": 0, "raw_metadata_exported": False}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=NATIVE_PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commissioning-metadata", type=Path)
    parser.add_argument("--commissioning-metadata-sha256")
    parser.add_argument("--commissioning-source", type=Path)
    parser.add_argument("--commissioning-source-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        args.output.mkdir(mode=0o700)
    except OSError:
        print("E362 requires a new writable owner-only output directory", file=sys.stderr)
        return 2
    try:
        read_pin(HERE / "PROSPECTIVE_E362.md", PROTOCOL_SHA, 32768)
        frame = decode_json(read_pin(HERE / "FRAME_E362.json", FRAME_SHA, 16384))
        spent, declared = prior_admission(args, frame)
        result = capture(args.output, frame, args.phase, spent, declared)
    except (Stop, OSError, ValueError) as failure:
        result = {"study": STUDY, "phase": args.phase, "status": "metadata-stopped",
                  "reason": str(failure) if isinstance(failure, Stop) else "private-receipt-or-input-failure",
                  "frame_sha256": FRAME_SHA, "protocol_sha256": PROTOCOL_SHA,
                  "native_xml_bodies_requested": 0, "raw_metadata_exported": False}
    try:
        save(args.output / "transport.safe.json", result)
    except (Stop, OSError):
        print("E362 could not write its bounded receipt", file=sys.stderr)
        return 2
    return 0 if result["status"] == "metadata-qualified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
