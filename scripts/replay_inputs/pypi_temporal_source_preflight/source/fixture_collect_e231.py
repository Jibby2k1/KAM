"""No-network fixtures for the frozen E231 collector and offline handoff."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

import collect_e231 as c
import oracle_e231 as oracle
from fixture_e231 import file, snapshot


def need(ok, reason):
    if not ok:
        raise AssertionError(reason)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def pause(self, delay):
        need(delay > 0, "unexpected zero wait")
        self.t += delay

    def utc(self):
        instant = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(seconds=self.t)
        return instant.isoformat(timespec="microseconds").replace("+00:00", "Z")


class MemoryResponse:
    def __init__(self, body, url, config, *, status=200, extra_headers=(), length=None, read_callback=None):
        self.raw = BytesIO(body)
        self.raw_body_bytes = 0
        self.closed = False
        self.largest_requested = 0
        self.status = status
        self.url = url
        self.headers = Message()
        self.headers["Content-Type"] = config["accept"]
        if length is not None:
            self.headers["Content-Length"] = str(length)
        for key, value in extra_headers:
            self.headers[key] = value
        self.read_callback = read_callback

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True
        self.raw.close()

    def geturl(self):
        return self.url

    def read(self, n):
        return self.read1(n)

    def read1(self, n):
        need(0 < n <= c.CHUNK, "unbounded application read")
        self.largest_requested = max(n, self.largest_requested)
        # Partial transport reads are an ordinary response, not a new request.
        block = self.raw.read(min(n, 71))
        self.raw_body_bytes += len(block)
        if self.read_callback:
            self.read_callback()
        return block


def synthetic_body(name, pair_round):
    spec = [file(name, "2.9"), file(name, "2.10", "2025-01-01T01:00:00Z", ">=3.9")]
    versions = ["2.9", "2.10"]
    if pair_round == 2:
        spec.reverse()
        versions.reverse()
    return json.dumps(snapshot(name, spec, versions), indent=pair_round).encode()


class FakeOpener:
    def __init__(self, config, clock, mutate=None):
        self.config = config
        self.clock = clock
        self.calls = []
        self.responses = []
        self.per_project = {}
        self.mutate = mutate

    def open(self, request, timeout):
        route = urlsplit(request.full_url)
        need(request.get_method() == "GET" and route.scheme == "https" and route.netloc == "pypi.org"
             and not route.fragment and not route.query and route.path.startswith("/simple/") and route.path.endswith("/")
             and "Authorization" not in dict(request.header_items())
             and request.get_header("Accept") == self.config["accept"]
             and request.get_header("Accept-encoding") == "identity" and "metadata-research" in request.get_header("User-agent")
             and 0 < timeout <= self.config["request_timeout_seconds"], "official request shape was changed")
        name = route.path.split("/")[2]
        count = self.per_project.get(name, 0) + 1
        self.per_project[name] = count
        self.calls.append((self.clock(), name, count))
        self.clock.t += 0.05
        body = synthetic_body(name, count)
        correct = {"url": request.full_url, "body": body, "length": len(body),
                   "extra_headers": [("X-PyPI-Last-Serial", "1585648")]}
        args = self.mutate(correct, name, count, self) if self.mutate else correct
        response = MemoryResponse(config=self.config, **args)
        self.responses.append(response)
        return response


def fixture_run(base, token, lock, mutate=None):
    clock = FakeClock()
    op = FakeOpener(lock["request"], clock, mutate)
    path = base / token
    result, pin = c.record_capture(path, lock, op, clock=clock, pause=clock.pause, utc_now=clock.utc)
    need(oracle.digest((path / "capture.json").read_bytes()) == pin and all(r.closed for r in op.responses)
         and S_IMODE(path.stat().st_mode) == 0o700 and S_IMODE((path / "capture.json").stat().st_mode) == 0o600,
         "terminal digest, close, or private custody differs")
    need(result["network_metadata_gets"] == len(op.calls) and result["retries"] == result["redirects_followed"] == 0
         and result["distribution_or_auxiliary_requests"] == 0
         and result["sum_body_bytes"] == sum(x.raw_body_bytes for x in op.responses), "request or byte accounting differs")
    need(all(b[0] - a[0] >= lock["request"]["minimum_seconds_between_requests"] - 1e-9
             for a, b in zip(op.calls, op.calls[1:])), "global serial pacing differs")
    need(all(S_IMODE(f.stat().st_mode) == 0o600 for f in path.glob("round-*/*.json")), "private native bytes permissions differ")
    return result, path, op


def stops(base, lock):
    cases = {}
    tweaks = {
        "mime": ("unexpected-simple-json-content-type", lambda d, *_: {**d, "extra_headers": [("Content-Type", "text/html")]}),
        "encoding": ("unexpected-body-content-encoding", lambda d, *_: {**d, "extra_headers": [("Content-Encoding", "gzip")]}),
        "body-tamper": ("empty-or-truncated-body", lambda d, *_: {**d, "length": len(d["body"]) + 1}),
        "unsupported-route": ("effective-route-differs", lambda d, *_: {**d, "url": "https://example.invalid/"}),
        "declared-cap": ("declared-body-exceeds-cap",
                         lambda d, *_: {**d, "length": lock["request"]["max_body_bytes_per_request"] + 1}),
        "body-framing": ("unexpected-or-ambiguous-body-framing",
                         lambda d, *_: {**d, "extra_headers": [("Transfer-Encoding", "chunked")]}),
        "unknown-length-and-cap": ("body-cap-reached-with-unconfirmed-eof",
                                    lambda d, *_: {**d, "length": None,
                                                   "body": b"x" * (lock["request"]["max_body_bytes_per_request"] + 25)}),
        "wrong-status": ("http-status-rejected", lambda d, *_: {**d, "status": 429}),
    }
    # Message.add_header appends in the fake transport, so the duplicate MIME
    # is explicitly treated as ambiguous before MIME parsing.
    tweaks["mime"] = ("ambiguous-http-header", tweaks["mime"][1])
    for tag, (reason, mutate) in tweaks.items():
        result, _, op = fixture_run(base, tag, lock, mutate)
        need(not result["complete"] and result["terminal_failure_code"] == reason
             and result["network_metadata_gets"] == 1, "an invalid response should stop before further calls")
        if tag in ("declared-cap", "wrong-status", "body-framing"):
            need(result["sum_body_bytes"] == 0, "metadata headers failure consumed a body")
        if tag == "unknown-length-and-cap":
            need(result["sum_body_bytes"] == lock["request"]["max_body_bytes_per_request"],
                 "bounded read probed beyond cap to infer EOF")
        cases[tag] = {"stop": reason, "requests": len(op.calls), "body_bytes": result["sum_body_bytes"]}

    def changed(d, name, round_number, _op):
        if round_number == 1:
            return d
        obj = json.loads(d["body"])
        obj["files"][0]["requires-python"] = ">=3.10"
        payload = json.dumps(obj).encode()
        return {**d, "body": payload, "length": len(payload)}

    result, _, _ = fixture_run(base, "moved-canonical-content", lock, changed)
    need(not result["complete"] and result["network_metadata_gets"] == 17 and result["stable_projects"] == 0
         and result["terminal_failure_code"] == "canonical-repeated-metadata-differs", "source changes should stop and keep prior attempts")
    cases["moved-canonical-content"] = {"requests": 17, "stop": result["terminal_failure_code"]}

    def slow_read(d, _name, _round, op):
        def jump():
            op.clock.t += lock["request"]["wall_limit_seconds"]
        return {**d, "read_callback": jump}

    result, _, _ = fixture_run(base, "slow-read", lock, slow_read)
    need(not result["complete"] and result["network_metadata_gets"] == 1
         and result["terminal_failure_code"] == "capture-wall-limit", "running body read exceeded wall or retried")
    cases["elapsed"] = {"requests": 1, "stop": result["terminal_failure_code"]}

    narrowed = deepcopy(lock)
    first = oracle.roster_check(lock)[0]
    first_len = len(synthetic_body(first, 1))
    narrowed["request"]["max_body_bytes_total"] = first_len + 1
    result, _, _ = fixture_run(base, "aggregate-cap", narrowed)
    need(not result["complete"] and result["sum_body_bytes"] == first_len and result["network_metadata_gets"] == 2
         and result["terminal_failure_code"] == "declared-body-exceeds-cap", "declared aggregate cap did not stop before more body bytes")
    cases["aggregate"] = {"requests": 2, "stop": result["terminal_failure_code"]}

    def errors(d, _name, _round, _op):
        reason = URLError(TimeoutError())
        raise reason
    result, _, _ = fixture_run(base, "socket-timeout", lock, errors)
    need(not result["complete"] and result["network_metadata_gets"] == 1
         and result["terminal_failure_code"] == "metadata-request-timeout", "socket timeout should stop")
    cases["timeout"] = {"requests": 1, "stop": result["terminal_failure_code"]}

    def http_failure(d, _name, _round, _op):
        raise HTTPError(d["url"], 403, "fixture", Message(), BytesIO(b"do not read"))
    result, _, _ = fixture_run(base, "denied", lock, http_failure)
    need(not result["complete"] and result["terminal_http_status"] == 403
         and result["sum_body_bytes"] == 0 and result["network_metadata_gets"] == 1, "access denial should stop before body and never retry")
    cases["denied"] = {"requests": 1, "stop": result["terminal_failure_code"]}
    return cases


def redirect_fixture():
    redirect = c.NoRedirect()
    for status in (301, 302, 303, 307, 308):
        fp = BytesIO(b"never followed")
        try:
            getattr(redirect, f"http_error_{status}")(None, fp, status, "fixture", Message())
        except c.TransportStop as err:
            need(err.http_status == status and fp.closed and str(err) == "http-redirect-denied", "redirect disabled")
        else:
            raise AssertionError("redirect guard allowed follow-up")
    return True


def main(output):
    lock = c.verified_plan()
    names = oracle.roster_check(lock)
    with TemporaryDirectory(prefix="e231-collector-no-network-") as d:
        base = Path(d)
        good, path, fake = fixture_run(base, "accepted", lock)
        need(good["complete"] and good["stable_projects"] == 16 and good["network_metadata_gets"] == 32
             and all(response[1]["raw_bytes_equal_to_first"] is False for response in good["responses"].values())
             and [r[1] for r in fake.calls] == names * 2, "two prespecified normal metadata rounds do not match frozen schedule")
        snapshots, bytes_read, rooted = oracle.hydrate(path, good, lock, names)
        need(set(snapshots) == set(names) and bytes_read == good["sum_body_bytes"]
             and rooted == good["canonical_capture_commitment"], "independent offline handoff pin differs")
        control = stops(base, lock)
    report = {"generated_fixture": True, "actual_network_requests": 0, "distribution_bytes_read": 0,
              "verified_original_source_manifest_sha256": c.SOURCE_PACKAGE_SHA256, "fake_rounds": 2,
              "fake_successful_project_pairs": 16, "fake_has_semantically_stable_different_raw_bytes": True,
              "caps_and_failure_cases": control, "private_paths_and_http_redirect_fixture": redirect_fixture(),
              "independent_offline_capture_digest_agrees": True, "collector_sha256": oracle.digest(Path(c.__file__).read_bytes()),
              "fixture_sha256": oracle.digest(Path(__file__).read_bytes())}
    print("E231 collector no-network fixture", oracle.store(output, report))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
