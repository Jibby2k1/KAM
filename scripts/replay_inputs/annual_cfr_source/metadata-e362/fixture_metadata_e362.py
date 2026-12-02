"""Offline E362 transport, custody, and independently rendered publisher metadata cases."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from capture_metadata_e362 import (
    Budget, FRAME_SHA, HERE, PROTOCOL_SHA, STUDY, Stop, Wire, atomic_write, capture,
    listing_identity, prior_admission, receive, request_bytes, sha,
)


def bad(action, code):
    try:
        action()
    except Stop as failure:
        assert str(failure) == code, str(failure)
    else:
        raise AssertionError(code)


def listing(edition, href=None, label=None, size="1.0 KB", stamp="29-Oct-2026 17:35",
            declared="1000", extra_row="", copy=False, date_attr=None):
    name = edition["package_id"] + ".xml"
    href = edition["xml_metadata"]["url"] if href is None else href
    label = name if label is None else label
    attr = f' data-size="{declared}"' if declared is not None else ''
    date_attr = stamp if date_attr is None else date_attr
    row = f'<tr data-name="{name}" data-date="{date_attr}"{attr}><td><a href="{href}">{label}</a></td><td>{stamp}</td><td>{size}</td></tr>'
    return (f"<!doctype html><table><thead><tr><th>Name</th><th>Last Modified</th><th>Size</th></tr></thead>"
            f"<tbody>{row}{row if copy else ''}{extra_row}</tbody></table>").encode()


def frame(method, body=b"", status="200 OK", media=None, length=None, more=b"", encoding=b"", chunked=False):
    media = media or ("text/html; charset=utf-8" if method == "GET" else "application/xml")
    response = f"HTTP/1.1 {status}\r\nContent-Type: {media}\r\n".encode()
    if not chunked and length is None:
        length = len(body) if method == "GET" else 1000
    if length is not None:
        response += f"Content-Length: {length}\r\n".encode()
    if chunked:
        response += b"Transfer-Encoding: chunked\r\n"
    if encoding:
        response += b"Content-Encoding: " + encoding + b"\r\n"
    if chunked and body:
        body = f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    return response + more + b"\r\n" + body


def decode(raw, method, caps, total=None):
    budget = Budget(caps["metadata_total"] if total is None else total)
    observed = bytearray()
    stream = BytesIO(raw)
    result = receive(Wire(stream, budget, observed, lambda: None), method, caps)
    assert observed == raw[:stream.tell()] and budget.used == len(observed)
    return result, bytes(observed)


def main():
    locked = json.loads((HERE / "FRAME_E362.json").read_text())
    edition = locked["frames"][0]["editions"][0]
    caps = locked["byte_caps"]
    root_url = "https://www.govinfo.gov"
    url = edition["xml_metadata"]["url"]
    escaped_href = url.removeprefix(root_url).replace("-title", "%2Dtitle")
    encoded_label = edition["package_id"].replace("-", "&#45;") + ".xml"
    html = listing(edition, href=escaped_href, label=encoded_label)
    metadata = listing_identity(html, edition)
    assert metadata == {"publisher_listed_size": "1.0 KB", "publisher_listed_exact_size_if_numeric": 1000,
                        "publisher_listed_object_modified_gmt": "2026-10-29T17:35:00+00:00",
                        "edition_id": edition["package_id"]}
    raw_heads = frame("HEAD", b"private-forbidden-wire-body", more=b"Last-Modified: Thu, 29 Oct 2026 17:35:00 GMT\r\n")
    (headers, empty, length), observed = decode(raw_heads, "HEAD", caps)
    assert headers["content-type"] == "application/xml" and empty == b"" and length == 1000
    assert observed == raw_heads.removesuffix(b"private-forbidden-wire-body")
    for encoding in (False, True):
        actual, observed = decode(frame("GET", html, chunked=encoding), "GET", caps)
        assert actual[1:] == (html, None)
        assert observed.endswith(b"0\r\n\r\n") if encoding else observed.endswith(html)

    for wrong in (url.replace("www.govinfo.gov", "tracker.invalid"), f"{url}?test=x", f"{url}#hint",
                  url.replace("/title-13/", "%2Ftitle-13%2F"), url.replace("https:", "http:"),
                  url.replace("https:", ""), url.replace("www.govinfo.gov", "user@www.govinfo.gov")):
        message = "unsafe-listing-href" if "%2F" in wrong else "unapproved-listing-href"
        if "%2F" in wrong:
            wrong = wrong.replace("13%2F", "13/%2F")
        bad(lambda: listing_identity(listing(edition, href=wrong), edition), message)
    bad(lambda: listing_identity(listing(edition, copy=True), edition), "missing-or-duplicate-listing-row")
    bad(lambda: listing_identity(listing(edition, stamp="31-Feb-2026 17:35"), edition), "invalid-listing-clock")
    bad(lambda: listing_identity(listing(edition, declared="unexpected"), edition), "inconsistent-publisher-row-size")
    bad(lambda: listing_identity(listing(edition).replace(b"data-size=", b"data-name=\"x\" data-size="), edition),
        "duplicate-listing-attribute")
    bad(lambda: listing_identity(listing(edition, size="A lot"), edition), "missing-or-duplicate-listing-metadata")
    bad(lambda: listing_identity(listing(edition, date_attr="01-Nov-2026 17:35"), edition),
        "inconsistent-publisher-row-date")
    bad(lambda: listing_identity(listing(edition, declared=None), edition), "inconsistent-publisher-row-size")

    headers_cases = (
        (frame("HEAD", status="302 Found", more=b"Location: https://unapproved.invalid/?sig=secret\r\n"),
         "HEAD", "redirect-blocked"),
        (frame("HEAD", status="206 Partial Content"), "HEAD", "unexpected-http-status"),
        (frame("HEAD", media="text/html"), "HEAD", "head-is-not-xml"),
        (frame("HEAD", length=0), "HEAD", "content-length"),
        (frame("HEAD", length="01000"), "HEAD", "content-length"),
        (frame("HEAD", more=b"Content-Length: 1000\r\n"), "HEAD", "duplicate-header"),
        (frame("HEAD", more=b"Content-Range: bytes 0-99/1000\r\n"), "HEAD", "redirect-cookie-or-range-header"),
        (frame("HEAD", more=b"Set-Cookie: Secret=something\r\n"), "HEAD", "redirect-cookie-or-range-header"),
        (frame("HEAD", more=b"Refresh: 0, https://unapproved.invalid/\r\n"), "HEAD",
         "redirect-cookie-or-range-header"),
        (frame("GET", html, encoding=b"gzip"), "GET", "content-encoding"),
        (frame("GET", html, length=32, chunked=True), "GET", "ambiguous-transfer-framing"),
        (frame("GET", html, length=caps["listing_response_body"] + 1), "GET", "listing-body-cap"),
        (frame("GET", html, more=b"X-Wide: " + b"a" * caps["response_headers"] + b"\r\n"),
         "GET", "response-header-cap"),
        (frame("GET", html, length=len(html) + 1), "GET", "incomplete-response"),
        (frame("GET", html, chunked=True).replace(b"0\r\n\r\n", b"0\r\nX: not admitted\r\n\r\n"),
         "GET", "chunk-trailers"),
        (frame("GET", html, chunked=True).replace(b"0\r\n\r\n", b"0;secret=abc\r\n\r\n"),
         "GET", "chunk-size-line"),
    )
    for raw, method, message in headers_cases:
        bad(lambda: decode(raw, method, caps), message)
    bad(lambda: decode(frame("GET", html), "GET", caps, total=25), "metadata-total-cap")
    bad(lambda: request_bytes("GET", url), "native-body-forbidden")
    bad(lambda: request_bytes("HEAD", f"{url}?refresh=1"), "unregistered-request")
    head = request_bytes("HEAD", url)
    assert head.startswith(b"HEAD /bulkdata/CFR/2021/title-13/CFR-2021-title13-vol1.xml HTTP/1.1\r\n")
    assert all(key not in head.lower() for key in (b"cookie", b"authorization", b"range:", b"proxy"))

    all_editions = {edition[k]["url"]: edition for block in locked["frames"] for edition in block["editions"]
                    for k in ("listing", "xml_metadata")}
    attempts = []

    def mock(method, url, limits, budget, raw):
        attempts.append((method, url))
        response = frame(method, listing(all_editions[url]) if method == "GET" else b"")
        return receive(Wire(BytesIO(response), budget, raw, lambda: None), method, limits)

    with TemporaryDirectory() as temporary:
        output = Path(temporary)
        commission = capture(output, locked, "commissioning", 0, 0, fetch=mock)
        assert commission["status"] == "metadata-qualified"
        expected_calls = [(edition[key]["method"], edition[key]["url"]) for block in locked["frames"][:2]
                          for edition in block["editions"] for key in ("listing", "xml_metadata")]
        assert attempts == expected_calls
        assert commission["metadata_requests_attempted"] == len(attempts) == 8
        assert commission["directory_rows_validated"] == commission["xml_heads_validated"] == 4
        assert commission["native_xml_bodies_requested"] == 0 and commission["declared_native_xml_bytes"] == 4000
        assert len(list(output.iterdir())) == 16
        for artifact in output.iterdir():
            assert artifact.stat().st_mode & 0o777 == 0o600
            if artifact.suffix == ".json":
                entry = json.loads(artifact.read_text())
                raw = artifact.with_suffix(".http").read_bytes()
                assert entry["response_sha256"] == sha(raw) and entry["captured_response_bytes"] == len(raw)
        try:
            atomic_write(output / "00-listing.private.http", b"replacement")
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote a raw receipt")
        assert not list(output.glob(".partial-*"))
        meta = output / "commission.safe.json"
        src = output / "source.safe.json"
        atomic_write(meta, json.dumps(commission).encode())
        args = SimpleNamespace(phase="replication", commissioning_metadata=meta,
                               commissioning_metadata_sha256=sha(meta.read_bytes()),
                               commissioning_source=None, commissioning_source_sha256=None)
        bad(lambda: prior_admission(args, locked), "commissioning-source-gate-required")
        admitted = {
            "study": STUDY, "phase": "commissioning", "status": "source-qualified",
            "frame_sha256": FRAME_SHA, "protocol_sha256": PROTOCOL_SHA,
            "commissioning_metadata_sha256": args.commissioning_metadata_sha256,
            "complete_volume_objects_verified": 4, "semantic_unit_class_count": 2,
            "replication_xml_opened": False, "matched_pairs_by_title": {"13": 3, "16": 3},
        }
        src.write_text(json.dumps(admitted))
        args.commissioning_source = src
        args.commissioning_source_sha256 = "0" * 64
        bad(lambda: prior_admission(args, locked), "pinned-file-mismatch")
        args.commissioning_source_sha256 = sha(src.read_bytes())
        counts = prior_admission(args, locked)
        assert counts == (commission["metadata_response_bytes"], 4000)
        replica = output / "replication"
        replica.mkdir()
        accepted = capture(replica, locked, "replication", *counts, fetch=mock)
        assert accepted["status"] == "metadata-qualified" and accepted["metadata_requests_attempted"] == 12
        assert len(attempts) == 20 and accepted["cumulative_declared_native_xml_bytes"] == 10000
        inadmissible = {**admitted, "matched_pairs_by_title": {"13": 4, "16": 1}}
        src.write_text(json.dumps(inadmissible))
        args.commissioning_source_sha256 = sha(src.read_bytes())
        bad(lambda: prior_admission(args, locked), "commissioning-source-gate-required")

    def redirected(method, url, limits, budget, raw):
        attempts.append((method, url))
        mock_redirect = frame(method, status="301 Moved", more=b"Location: https://forbidden.invalid/?cookie=abc\r\n")
        return receive(Wire(BytesIO(mock_redirect), budget, raw, lambda: None), method, limits)

    with TemporaryDirectory() as temporary:
        attempts.clear()
        stopped = capture(Path(temporary), locked, "commissioning", 0, 0, fetch=redirected)
        assert attempts == expected_calls[:1] and stopped["reason"] == "redirect-blocked"
        assert b"Location" not in (Path(temporary) / "00-listing.private.http").read_bytes()
        assert "forbidden.invalid" not in json.dumps(stopped)

    small = deepcopy(locked)
    small["byte_caps"]["xml_body_each"] = 999
    with TemporaryDirectory() as temporary:
        attempts.clear()
        stopped = capture(Path(temporary), small, "commissioning", 0, 0, fetch=mock)
        assert stopped["reason"] == "xml-object-cap" and len(attempts) == 2
    small["byte_caps"]["xml_body_each"] = 1000
    small["byte_caps"]["xml_body_total"] = 3999
    with TemporaryDirectory() as temporary:
        attempts.clear()
        stopped = capture(Path(temporary), small, "commissioning", 0, 0, fetch=mock)
        assert stopped["reason"] == "all-xml-object-cap" and len(attempts) == 8

    print("Offline E362 fixtures passed: exact two-phase transport/custody, 14 link/row negatives, 16 HTTP negatives, and aggregate cap stops.")


if __name__ == "__main__":
    main()
