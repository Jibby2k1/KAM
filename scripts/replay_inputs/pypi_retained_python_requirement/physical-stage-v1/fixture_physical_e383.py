"""Scripted wire cursor, capacity linkage, and owner custody tests."""
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import stat

from bounded_http_e383 import request, verified_response
from capture_e383 import AUTHORIZATION, PHYSICAL_PIN, run_round, start_capture
from fixture_e383 import FRAME, COHORT, artifact, fixture, expect_stop
from prospect_e383 import FRAME_PIN, SourceStop, canonical, plan, sha, utc_us, DAY

MEDIA = b"Content-Type: application/vnd.pypi.simple.v1+json"
SERIAL = b"X-PyPI-Last-Serial: 123"
ETAG = b'ETag: "synthetic-revision"'
FIRST = COHORT["projects"][0]["path"]


def sample(name="black", year=2021):
    versions = [f"201.{i}.0" for i in range(9)]
    literals = [">=3.6", ">=3.7", ">=3.7", ">=3.7", ">=3.7", ">=3.8", ">=3.8", ">=3.8", ">=3.8"]
    start = utc_us(f"{year}-04-01T00:00:00Z")
    from fixture_e383 import stamp
    doc = fixture(name, versions,
                  [artifact(name, version, stamp(start+i*10*DAY), literal)
                   for i, (version, literal) in enumerate(zip(versions, literals))])
    doc["meta"]["_last-serial"] = 123
    return canonical(doc)


def response(body, *, fields=(MEDIA,SERIAL,ETAG), status=b"200 OK", mode="length"):
    fields = list(fields)
    if mode == "length":
        fields.append(b"Content-Length: " + str(len(body)).encode())
    elif mode == "chunked":
        fields.append(b"Transfer-Encoding: chunked")
        parts = [body[:9], body[9:]]
        body = b"".join(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n" for chunk in parts) + b"0\r\n\r\n"
    return b"HTTP/1.1 " + status + b"\r\n" + b"\r\n".join(fields) + b"\r\n\r\n" + body


def receiver(wire, step=37):
    cursor = BytesIO(wire)
    return cursor, lambda amount: cursor.read(min(amount, step))


def check_wire():
    allowed = plan(FRAME)["queries"]
    for item in allowed:
        raw = request(item["path"], FRAME)
        assert sha(raw) == item["request_sha256"]
        assert b"Host: pypi.org\r\n" in raw and b"Accept-Encoding: identity\r\n" in raw
    for path in ("/simple/", "/pypi/black/json", "/simple/black", "/simple/black/?x=1",
                 "/simple/sphinx/", "/simple/black/\r\nX: y", "https://files.pythonhosted.org/a"):
        expect_stop(lambda: request(path, FRAME), "path-outside-commissioning")
    raw = sample()
    for mode in ("length","chunked","close"):
        for step in (1,17,8192):
            wire = response(raw, mode=mode)
            cursor, read = receiver(wire, step)
            verified, doc, receipt = verified_response(read, FIRST, FRAME)
            assert verified == raw and doc["name"] == "black"
            assert receipt["serial"] == 123 and receipt["body_bytes"] == len(raw) and receipt["framing"] == mode
            assert receipt["body_sha256"] == sha(raw) and cursor.tell() == len(wire)
    for wire, reason in (
        (response(raw, status=b"302 Found"), "http-redirect"),
        (response(raw, status=b"429 Rate limited"), "http-rate-limit"),
        (response(raw, status=b"404 Missing"), "http-non200"),
        (response(raw, fields=(b"Content-Type: application/json",SERIAL,ETAG)), "response-media"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Content-Encoding: gzip")), "response-encoding"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Location: /else")), "response-scope"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Content-Range: bytes 0-1/9")), "response-scope"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Content-Location: /different")), "response-content-location"),
        (response(raw, fields=(MEDIA,ETAG)), "response-header-serial"),
        (response(raw, fields=(MEDIA,SERIAL)), "response-etag"),
        (response(raw, fields=(MEDIA,SERIAL,b'ETag: weak')), "response-etag"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"x-pypi-last-serial: 123")), "http-header-duplicate"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"eTAG: synthetic")), "http-header-duplicate"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Content-Length: 1")), "http-header-duplicate"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"Transfer-Encoding: chunked")), "response-framing"),
        (response(raw, fields=(MEDIA,SERIAL,ETAG,b"X: " + b"a" * FRAME["transport"]["header_bytes_per_object"])),
         "response-header-cap-or-truncation"),
    ):
        cursor, read = receiver(wire,1)
        expect_stop(lambda: verified_response(read,FIRST,FRAME),reason)
        assert cursor.tell() <= wire.index(b"\r\n\r\n") + 4
    for wire, reason in (
        (response(raw, fields=(MEDIA,b"X-PyPI-Last-Serial: 124",ETAG)), "response-serial-disagreement"),
        (response(raw.replace(b'"_last-serial":123', b'"_last-serial":true')), "response-serial-disagreement"),
        (response(raw.replace(b'"_last-serial":123,', b'')), "response-serial-disagreement"),
        (response(raw)[:-1], "body-truncated"),
        (response(raw, mode="chunked").replace(b"0\r\n\r\n", b"0\r\nX: t\r\n\r\n"), "chunk-framing"),
        (response(raw, mode="chunked").replace(b"9\r\n", b"9;a=1\r\n",1), "chunk-framing"),
    ):
        _, read = receiver(wire)
        expect_stop(lambda: verified_response(read,FIRST,FRAME),reason)
    _,read=receiver(response(raw, fields=(MEDIA,SERIAL,b'ETag: W/"weak"',b"Content-Location: https://pypi.org"+FIRST.encode())))
    assert verified_response(read,FIRST,FRAME)[2]["etag"] == 'W/"weak"'
    small = {**FRAME, "transport": {**FRAME["transport"], "body_bytes_per_object": len(raw)-1}}
    for mode in ("length","chunked","close"):
        _, read = receiver(response(raw, mode=mode),1)
        expect_stop(lambda: verified_response(read,FIRST,small), "body-cap")


class Clock:
    def __init__(self):
        self.value = Fraction(0)

    def tick(self):
        return self.value

    def wait(self, amount):
        self.value += amount


def check_round():
    clock = Clock()
    received = []
    configs = {p["path"]:(p["name"], 2020+i%2) for i,p in enumerate(COHORT["projects"])}

    def generated(path, frame, deadline):
        assert clock.tick() < deadline
        received.append((path,clock.tick()))
        name, year = configs[path]
        _,read=receiver(response(sample(name,year)))
        return verified_response(read,path,frame)

    replay, private = run_round(FRAME,generated,b"a"*32,tick=clock.tick,wait=clock.wait)
    assert len(received) == replay["attempted"] == replay["verified_representation_count"] == 10
    assert all(b[1]-a[1]==1 for a,b in zip(received,received[1:]))
    assert replay["capacity"]["status"] == "provisional-capacity-pass"
    assert replay["capacity"]["pairs"] == 20 and replay["projection_dispositions"]["typed-projects"] == 10
    assert len(private["typed"])==10 and len(private["typed"]["black"]["typed_files"])==9
    assert "url" not in str(private) and "provenance" not in str(private)
    safe = canonical(replay)
    assert not any(token in safe for token in (b"black", b"synthetic-revision", b"py3-none-any", b">=3.7"))
    clock=Clock()
    shortened={**FRAME,"transport":{**FRAME["transport"],"maximum_round_s":2}}
    halted,_=run_round(shortened,generated,b"b"*32,tick=clock.tick,wait=clock.wait)
    assert halted["attempted"]==2 and halted["halt"]=="round-deadline"
    rate_clock=Clock()
    paths=[]
    def last_rate(path, frame, deadline):
        paths.append(path)
        if len(paths)==10:
            raise SourceStop("http-rate-limit")
        name,year=configs[path]
        return verified_response(receiver(response(sample(name,year)))[1],path,frame)
    stopped,_=run_round(FRAME,last_rate,b"c"*32,tick=rate_clock.tick,wait=rate_clock.wait)
    assert stopped["attempted"]==10 and stopped["capacity"]["pairs"]>=6
    assert stopped["halt"]=="http-rate-limit" and not stopped["capacity"]["provisional-pass"]


def check_owner():
    with TemporaryDirectory() as local:
        root = Path(local).resolve()
        dest = root/"owner"
        args = SimpleNamespace(authorize="denied",expected_frame_sha256=FRAME_PIN,
                               expected_physical_sha256=PHYSICAL_PIN,output_directory=dest)
        with patch("capture_e383.fetch", side_effect=AssertionError("unexpected request")):
            expect_stop(lambda: start_capture(args,FRAME),"owner-authorization")
            assert not dest.exists()
            args.authorize=AUTHORIZATION
            args.expected_physical_sha256="0"*64
            expect_stop(lambda: start_capture(args,FRAME),"owner-authorization")
            assert not dest.exists()
            args.expected_physical_sha256=PHYSICAL_PIN
            dest.mkdir()
            expect_stop(lambda: start_capture(args,FRAME),"owner-output-new")
        args.output_directory = root/"new"
        default=run_round
        paths={p["path"]:p["name"] for p in COHORT["projects"]}
        def generated(path,frame,deadline):
            return verified_response(receiver(response(sample(paths[path])))[1],path,frame)
        def instant(frame, reader, nonce):
            altered = {**frame, "transport": {**frame["transport"], "minimum_start_gap_s":0}}
            return default(altered,reader,nonce)
        with patch("capture_e383.fetch",side_effect=generated), patch("capture_e383.run_round",side_effect=instant), patch("builtins.print"):
            start_capture(args,FRAME)
        assert stat.S_IMODE(args.output_directory.stat().st_mode)==0o700
        assert {p.name for p in args.output_directory.iterdir()}=={"commissioning.safe.json","typed-projection.private.json"}
        assert all(stat.S_IMODE(p.stat().st_mode)==0o600 for p in args.output_directory.iterdir())
        result=json.loads((args.output_directory/"commissioning.safe.json").read_text())
        assert result["attempted"]==10 and result["capture_started_utc"]<=result["capture_ended_utc"]
        assert result["raw_body_retained"] is result["per_row_exported"] is False


if __name__=="__main__":
    check_wire()
    check_round()
    check_owner()
    print("Generated E383 physical passed: 10 admitted and 25 rejected response cases, exact path and cursor checks, "
          "serial/validator provenance, deadline and rate-limit custody, and 0700/0600 safe/private outputs.")
