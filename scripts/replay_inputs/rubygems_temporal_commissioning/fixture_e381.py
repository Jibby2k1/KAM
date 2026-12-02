"""Offline generated cases for wire, dual parser, chronology and source gate."""
import base64
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from io import BytesIO
import random
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from compact_e378 import FRAME_SHA256, Stop, census, classify, cutoff, load_frame, probe_for, requirement_mask, sorted_rows
from stage_e381 import PROTOCOL_SHA256, TOKEN, capture, dual_project, only_plan, run_round
from transport_e381 import request_bytes, verified_response

FRAME = load_frame()
REG = FRAME["request"]
ROLE = FRAME["roles"]["commissioning"]
SHA = b"a" * 64


def fails(fn, expected):
    try:
        fn()
    except Stop as actual:
        assert str(actual) == expected, (str(actual), expected)
    else:
        raise AssertionError(expected)


def row(ident, clock, literal=None, requirements=()):
    fields = [b"checksum:" + SHA]
    if clock is not None:
        fields.append(b"created_at:" + clock)
    if literal is not None:
        fields.append(b"ruby:" + literal)
    fields += list(requirements)
    return ident + b" dependency:>= 0,a:~> 2.2&< 5|" + b",".join(fields) + b"\n"


def clock(seconds):
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ").encode("ascii")


def body(rows, header=b"---\n"):
    return header + b"".join(rows)


def http_response(content, *extra, status=b"200 OK", mode="length", terminal=b""):
    digest = base64.b64encode(hashlib.sha256(content).digest())
    headers = [b"Content-Type: text/plain; charset=utf-8", b"Repr-Digest: sha-256=:" + digest + b":", *extra]
    if mode == "length":
        headers.append(b"Content-Length: " + str(len(content)).encode())
        data = content
    elif mode == "chunked":
        headers.append(b"Transfer-Encoding: chunked")
        parts = [content[:17], content[17:]]
        data = b"".join(f"{len(p):x}\r\n".encode() + p + b"\r\n" for p in parts) + b"0\r\n\r\n"
    else:
        data = content
    return b"HTTP/1.1 " + status + b"\r\n" + b"\r\n".join(headers) + b"\r\n\r\n" + data + terminal


def recv_limited(wire, size=37):
    data = BytesIO(wire)
    return lambda n: data.read(min(n, size))


def check_transport():
    plan = only_plan(FRAME)
    assert plan["contacted"] is False and len(plan["exact_requests"]) == 8
    for call, member in zip(plan["exact_requests"], ROLE["members"]):
        raw = request_bytes(member["path"], FRAME)
        assert raw.startswith(f"GET {member['path']} HTTP/1.1\r\n".encode())
        assert b"Accept: text/plain\r\nAccept-Encoding: identity\r\n" in raw
        assert len(raw.split(b"\r\n")) == 8
        assert hashlib.sha256(raw).hexdigest() == call["request_sha256"]
    for path in ("/info/jekyll", "/versions", "/names", "/info/rails?x=1", "/info/RAILS", "/info/rails\r\nX: class"):
        fails(lambda: request_bytes(path, FRAME), "path-outside-stage")
    content = body([row(b"1.2.3", b"2021-02-20T00:00:00Z", b">= 2.7")])
    for mode in ("length", "chunked", "close"):
        for n in (1, 9, 8192):
            result, receipt = verified_response(recv_limited(http_response(content, mode=mode), n), REG)
            assert result == content and receipt["body_bytes"] == len(content)
            assert receipt["body_sha256"] == hashlib.sha256(content).hexdigest()
    errors = [
        (http_response(content, b"Location: https://example.invalid/", status=b"302"), "http-redirect"),
        (http_response(content, status=b"429 Too Many Requests"), "http-rate-limit"),
        (http_response(content, status=b"206 Partial Content"), "http-non200"),
        (http_response(content, b"Content-Encoding: br"), "response-encoding"),
        (http_response(content, b"Content-Length: 1"), "http-header-duplicate"),
        (http_response(content, b"Content-Range: bytes 0-3/10"), "response-scope"),
        (http_response(content, b"Transfer-Encoding: chunked"), "response-framing"),
        (http_response(content).replace(b"Repr-Digest:", b"Digest:"), "repr-digest-shape"),
        (http_response(content)[:-1], "body-truncated"),
        (http_response(content)[:-1] + b"x", "repr-digest-mismatch"),
        (http_response(content, mode="chunked").replace(b"0\r\n\r\n", b"0\r\nX: none\r\n\r\n"), "chunk-framing"),
        (http_response(content, b"Extra: " + b"x" * REG["header_cap_bytes"]), "response-header-cap-or-truncation"),
    ]
    for fixture, expected in errors:
        fails(lambda: verified_response(recv_limited(fixture), REG), expected)
    reduced = {**REG, "body_cap_bytes": len(content) - 1}
    for mode in ("length", "chunked", "close"):
        fails(lambda: verified_response(recv_limited(http_response(content, mode=mode)), reduced), "body-cap")
    reduced = {**REG, "chunk_framing_cap_bytes": 5}
    fails(lambda: verified_response(recv_limited(http_response(content, mode="chunked")), reduced), "chunk-framing")
    return 9, len(errors) + 4


def check_digest_forms():
    value = body([row(b"1.2.3", b"2021-02-20T00:00:00Z", b">= 2.7")])
    digest = base64.b64encode(hashlib.sha256(value).digest())
    different = base64.b64encode(hashlib.sha256(b"different").digest())
    alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    noncanonical = digest[:-2] + bytes([alphabet[alphabet.index(digest[-2]) ^ 1]]) + b"="
    assert base64.b64decode(noncanonical, validate=True) == base64.b64decode(digest, validate=True)
    colon = b"sha-256=:" + digest + b":"
    quoted = b'sha-256="' + digest + b'"'
    bare = b"sha-256=" + digest

    def response(repr_value, legacy_value, mode="length"):
        extras = (b"Digest: " + legacy_value,) if legacy_value is not None else ()
        raw = http_response(value, *extras, mode=mode)
        original = b"Repr-Digest: " + colon + b"\r\n"
        replacement = b"Repr-Digest: " + repr_value + b"\r\n" if repr_value is not None else b""
        return raw.replace(original, replacement, 1)

    passing = 0
    for repr_shape, repr_value in (("colon", colon), ("quoted", quoted)):
        for legacy_shape, legacy_value in (("absent", None), ("bare", bare), ("quoted", quoted)):
            for mode in ("length", "chunked", "close"):
                raw = response(repr_value, legacy_value, mode)
                actual, receipt = verified_response(recv_limited(raw), REG)
                assert actual == value and receipt["repr_digest_shape"] == repr_shape
                assert receipt["legacy_digest_shape"] == legacy_shape
                passing += 1

    header_errors = [
        (response(None, bare), "repr-digest-shape"),
        (response(None, quoted), "repr-digest-shape"),
        (response(bare, None), "repr-digest-shape"),
        (response(b"sha-256=:" + noncanonical + b":", None), "repr-digest-shape"),
        (response(b'sha-256="' + noncanonical + b'"', None), "repr-digest-shape"),
        (response(b'sha-256="' + digest + b'', None), "repr-digest-shape"),
        (response(colon[:-2] + b":", None), "repr-digest-shape"),
        (response(colon + b", " + colon, None), "repr-digest-shape"),
        (response(colon + b";p=1", None), "repr-digest-shape"),
        (response(colon.replace(b"sha-256", b"sha-512"), None), "repr-digest-shape"),
        (response(quoted.replace(b"sha-256=", b'SHA-256='), None), "repr-digest-shape"),
        (response(quoted + b'\\x22', None), "repr-digest-shape"),
        (response(quoted, colon), "digest-shape"),
        (response(quoted, b"sha-256=" + noncanonical), "digest-shape"),
        (response(quoted, b'sha-256="' + noncanonical + b'"'), "digest-shape"),
        (response(quoted, quoted + b", " + quoted), "digest-shape"),
        (response(quoted, b'sha-256="' + different + b'"'), "digest-header-disagreement"),
        (response(colon, b"sha-256=" + different), "digest-header-disagreement"),
        (http_response(value, b"rEpR-DiGeSt: " + quoted), "http-header-duplicate"),
        (http_response(value, b"Digest: " + bare, b"diGest: " + bare), "http-header-duplicate"),
        (http_response(value, b"Digest: " + bare, b"diGest: " + quoted), "http-header-duplicate"),
    ]
    for raw, expected in header_errors:
        stream = BytesIO(raw)
        def receive(amount):
            return stream.read(min(amount, 1))
        fails(lambda: verified_response(receive, REG), expected)
        assert stream.tell() == raw.index(b"\r\n\r\n") + 4

    for repr_value, legacy_value in ((colon, bare), (quoted, quoted)):
        wire = response(repr_value, legacy_value)
        fails(lambda: verified_response(recv_limited(wire[:-1] + b"x"), REG), "repr-digest-mismatch")
    agreeing_bad = response(b'sha-256="' + different + b'"', b'sha-256="' + different + b'"')
    fails(lambda: verified_response(recv_limited(agreeing_bad), REG), "repr-digest-mismatch")
    return passing, len(header_errors) + 3


def check_projection():
    fixture = body([
        row(b"1.9.0", b"2021-01-02T00:00:00Z", b">= 2.6&< 4.0"),
        row(b"1.9.1-java", None, b">= 2.6", (b"platform:java",)),
        row(b"1.9.2.preview.1", None, b">= 2.6"),
        row(b"2.0.0", b"2021-02-03T00:00:00Z", b"~> 3.1"),
        row(b"2.0.1", b"2021-02-30T00:00:00Z", b""),
        row(b"2.0.2", None, None),
    ], header=b"cache note: \xc3\xa9\ncreated_at: 2026-01-01T00:00:00Z\n---\n")
    projection = dual_project(fixture, FRAME)
    assert projection["excluded"] == {"nonplain": 1, "suffix": 1}
    assert len(projection["rows"]) == 4 and projection["rows"][2][1] is None
    assert projection["rows"][2][2:4] == ["", None]
    assert projection["rows"][3][2:4] == [None, None]
    for ident, epoch, ruby, mask, release_span, time_span, ruby_span in projection["rows"]:
        assert fixture[slice(*release_span)] == ident.encode()
        if epoch is not None:
            assert fixture[slice(*time_span)] == clock(epoch)
        if ruby is not None:
            assert fixture[slice(*ruby_span)] == ruby.encode()
        if time_span and ruby_span:
            assert release_span[1] < time_span[0] < time_span[1] < ruby_span[0] <= ruby_span[1]
    samples = [b"~> 2", b"~> 2.7", b"~> 2.7.0", b"~> 2.7.0.1", b"1.2.3",
               b"<=4", b" != 3", b"!= 3", b">=2.7&!=3", b">3.1.2&<=3.1.3", b"", b"3.1.2.preview", b"01"]
    generated = random.Random(378)
    for _ in range(70):
        terms = []
        for _ in range(generated.randint(1, 3)):
            op = generated.choice(("", "=", ">", ">=", "<", "<=", "!=", "~>"))
            ver = ".".join(str(generated.randrange(5)) for _ in range(generated.randint(1,4)))
            terms.append(f"{op} {ver}".strip().encode())
        samples.append(b"&".join(terms))
    extra_rows = [row(f"3.0.{i}".encode(), clock(1577850000 + i), literal) for i, literal in enumerate(samples)]
    second = dual_project(body(extra_rows), FRAME)
    assert len(second["rows"]) == len(samples)
    probes = probe_for(FRAME)
    for checked, sample in zip(second["rows"], samples):
        assert checked[3] == requirement_mask(sample, probes)
    for fixture, error in (
        (body([row(b"1.2.3", None, b">= 2", (b"ruby:>= 2",))]), "row-key"),
        (body([row(b"1.2.3", None, b">= 2")] * 2), "row-id"),
        (body([row(b"1.2.3", None, None, (b"platform:ruby",))]), "row-platform"),
        (body([row(b"1.2.3", None, None)])[:-1], "index-framing"),
        (body([row(b"1.2.3", None, None)], header=b"\xff\n---\n"), "index-encoding"),
        (body([row(b"1.2.3", None, None)]).replace(b"|checksum:", b"|other:"), "row-checksum"),
        (body([b"1.2.3 |checksum:" + SHA + b",\n"]), "row-field-tail"),
        (body([row(b"1.2.3", None, None)], header=b"opaque\n"), "index-empty-or-format"),
    ):
        fails(lambda: dual_project(fixture, FRAME), error)
    trip = [b"2020-02-29T00:00:00Z", b"2021-02-29T00:00:00Z", b"2020-02-29T00:00:00.5Z",
            b"2020-02-29T00:00:00+00:00", b"2020-02-29T00:00:60Z", b"2020-02-29T24:00:00Z"]
    times = dual_project(body([row(f"4.0.{i}".encode(), t, b">= 2") for i, t in enumerate(trip)]), FRAME)
    assert [r[1] is not None for r in times["rows"]] == [True, False, False, False, False, False]
    return len(samples), len(trip)


def check_controls():
    t = 1609459200
    power = 10 * 86400
    rows = [
        row(b"1.9.0", clock(t), b">= 2"),
        row(b"1.10.0", clock(t+power), b">= 2.2"),
        row(b"1.10.1", clock(t+2*power), b">= 2.2"),
        row(b"1.10.2", clock(t+3*power), b">= 2.3"),
        row(b"1.10.3", clock(t+3*power+1), b">= 2.4"),
        row(b"1.10.4", clock(t+4*power), b">= 2.4"),
        row(b"1.10.5", clock(t+4*power), b">= 2.5"),
        row(b"1.10.6", clock(t+5*power), b">= 2.5"),
        row(b"1.10.7", clock(t+5*power+7*86400), b">= 2.6"),
        row(b"1.8.9", clock(t+7*power), b">= 2.6"),
        row(b"1.11.0", clock(t+8*power), b">= 2.6"),
        row(b"1.11.1", clock(t+9*power), None),
        row(b"1.11.2", clock(t+10*power), b">= 2.7"),
    ]
    data = dual_project(body(list(reversed(rows))), FRAME)
    ordered = sorted_rows(data)
    assert cutoff(ordered, t+power, False)[1][0] == "1.9.0"
    assert cutoff(ordered, t+power, True)[1][0] == "1.10.0"
    assert cutoff(ordered, t+4*power, True) == ("same-second", None)
    assert cutoff(ordered, t+10*power-1, True)[1][2] is None
    counts, _ = classify(data, ROLE, FRAME)
    for key, expected in (("narrowed", 1), ("stable", 1), ("same-second", 2),
                          ("near-tie", 2), ("cadence-boundary", 1), ("release-line", 2),
                          ("requirement-abstention", 2)):
        assert counts[key] == expected, (key, counts)
    stop = dual_project(body(rows + [row(b"1.11.3", None, b">= 2")]), FRAME)
    assert classify(stop, ROLE, FRAME)[0] == {"package-clock-stop": 1}


def positive_year(year):
    t = int(datetime(year, 4, 1, tzinfo=timezone.utc).timestamp())
    requirements = [2, 3, 3, 3, 3, 4, 4, 4, 4]
    rows = [row(f"1.0.{i}".encode(), clock(t+i*10*86400), f">= {major}".encode())
            for i, major in enumerate(requirements)]
    return body(rows)



def check_capture_guard():
    with TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        output = root / "owner-output"
        args = SimpleNamespace(authorize="invalid", expected_frame_sha256=FRAME_SHA256,
                               expected_protocol_sha256=PROTOCOL_SHA256, output_directory=output)
        with patch("stage_e381.fetch", side_effect=AssertionError("unexpected native request")):
            fails(lambda: capture(args, FRAME), "owner-authorization")
            assert not output.exists()
            args.authorize, args.expected_frame_sha256 = TOKEN, "0" * 64
            fails(lambda: capture(args, FRAME), "owner-authorization")
            assert not output.exists()
            args.expected_frame_sha256 = FRAME_SHA256
            args.expected_protocol_sha256 = "0" * 64
            fails(lambda: capture(args, FRAME), "owner-authorization")
            assert not output.exists()
            args.expected_protocol_sha256 = PROTOCOL_SHA256
            output.mkdir()
            fails(lambda: capture(args, FRAME), "fresh-output-directory")
            assert not list(output.iterdir())

        other = root / "authorized-generated-output"
        args.output_directory = other
        cfg = deepcopy(FRAME)
        cfg["request"]["minimum_start_spacing_seconds"] = 0

        def generated_read(path, frame):
            assert path in {member["path"] for member in ROLE["members"]}
            return verified_response(recv_limited(http_response(positive_year(2020))), frame["request"])

        with patch("stage_e381.fetch", side_effect=generated_read), patch("builtins.print"):
            capture(args, cfg)
        assert stat.S_IMODE(other.stat().st_mode) == 0o700
        assert {f.name for f in other.iterdir()} == {"commissioning-e381.safe.json", "typed-projection.private.json"}
        assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in other.iterdir())
        report = json.loads((other / "commissioning-e381.safe.json").read_text())
        assert report["per_row_exported"] is False
        assert report["capture_started_utc"] <= report["capture_ended_utc"]
        assert report["verified_repr_digest_shape_counts"] == {"colon": 8}
        assert report["verified_legacy_digest_shape_counts"] == {"absent": 8}
        report_bytes = (other / "commissioning-e381.safe.json").read_bytes()
        assert not any(token in report_bytes for token in (b"1.0.8", b">= 2", b"2020-04-01T00:00:00Z", b"rails"))


def check_round():
    fixtures = {member["path"]: positive_year(2020 + (i % 2))
                for i, member in enumerate(ROLE["members"])}
    seen = []

    def generated_read(path, frame):
        assert frame is FRAME
        assert path not in seen
        seen.append(path)
        return verified_response(recv_limited(http_response(fixtures[path])), REG)

    safe, private = run_round(FRAME, generated_read, min_spacing=0)
    assert len(private) == len(seen) == safe["attempts"] == 8
    assert safe["all_eight_dual_projection_pass"] is True
    assert safe["raw_body_retained"] is safe["per_row_exported"] is safe["replication_contacted"] is False
    assert len(safe["wire_commitment_sha256"]) == len(safe["typed_projection_commitment_sha256"]) == 64
    assert safe["source_capacity"]["matched_pairs"] == 16
    assert safe["source_capacity"]["matched_projects"] == 8
    assert safe["source_capacity"]["status"] == "provisional-capacity-pass"
    same_time = {m["name"]: dual_project(positive_year(2020), FRAME) for m in ROLE["members"][:4]}
    assert census(same_time, "commissioning", FRAME)["status"] == "capacity-below-floor"
    config = deepcopy(FRAME)
    config["gate"]["minimum_project_strata"] = 1
    assert census(same_time, "commissioning", config)["status"] == "capacity-below-floor"
    seen.clear()

    def stop_429(path, frame):
        if seen:
            raise Stop("http-rate-limit")
        return generated_read(path, frame)

    stopped, _ = run_round(FRAME, stop_429, min_spacing=0)
    assert stopped["attempts"] == 2 and stopped["source_capacity"]["status"] == "round-stopped"
    seen.clear()

    def last_429(path, frame):
        if len(seen) == 7:
            raise Stop("http-rate-limit")
        return generated_read(path, frame)

    last_stopped, _ = run_round(FRAME, last_429, min_spacing=0)
    assert last_stopped["attempts"] == 8
    assert last_stopped["source_capacity"]["matched_pairs"] >= 6
    assert last_stopped["source_capacity"]["status"] == "round-stopped"


if __name__ == "__main__":
    success_wire, rejected_wire = check_transport()
    lexical_cases, clock_cases = check_projection()
    admitted_digest, denied_digest = check_digest_forms()
    check_controls()
    check_capture_guard()
    check_round()
    print(f"Generated only: {success_wire} admitted and {rejected_wire} rejected wire cases; "
          f"{lexical_cases} Ruby requirement projections x 400 probes; {clock_cases} UTC shapes; "
          "two-parser byte spans, cutoff controls and commissioning gate passed.")
    print(f"E381 format-only controls: {admitted_digest} admitted, {denied_digest} denied, "
          "including pre-body duplicate or conflicting headers and complete body mismatch.")
