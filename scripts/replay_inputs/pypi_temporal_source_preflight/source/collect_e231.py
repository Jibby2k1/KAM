"""Capture only the prelocked PyPI Simple JSON metadata using ordinary GET."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import os
from pathlib import Path
import signal
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from oracle_e231 import canonical, canonical_snapshot, digest, need, parse, roster_check, store, Stop


HERE = Path(__file__).resolve().parent
LOCK_SHA256 = "cd084bb8fc4056d1852af19ec1d8974e0c05a41b7f7b64cc32f6c2bdbe8714f0"
PLAN_SHA256 = "2d163871813938cb0be9dd0da48a4f162982bcb90760fccf6efc6d5c304b3844"
SOURCE_PACKAGE_SHA256 = "c0fa58f606d1c021d7512392698b204812eaa4a3d6fa02233218c1b07d75f05c"
USER_AGENT = "KAM-E231-metadata-research/1.0 (+https://github.com/Jibby2k1/KAM)"
CHUNK = 32768


class TransportStop(Stop):
    def __init__(self, why, http_status=None):
        super().__init__(why)
        self.http_status = http_status


class NoRedirect(HTTPRedirectHandler):
    def deny(self, req, fp, code, msg, headers):
        fp.close()
        raise TransportStop("http-redirect-denied", http_status=code)

    http_error_301 = http_error_302 = http_error_303 = http_error_307 = http_error_308 = deny


@dataclass
class Budget:
    start: float
    clock: object
    cap: dict
    attempts: int = 0
    body_read: int = 0

    def remaining_time(self):
        left = self.cap["wall_limit_seconds"] - (self.clock() - self.start)
        if left <= 0:
            raise TransportStop("capture-wall-limit")
        return left


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


@contextmanager
def timer(seconds):
    def deadline(_sig, _frame):
        raise TransportStop("capture-wall-limit")

    old_handler = signal.signal(signal.SIGALRM, deadline)
    previous = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous)
        signal.signal(signal.SIGALRM, old_handler)


def verified_plan():
    files = {
        "SOURCE_LOCK_E231.json": LOCK_SHA256,
        "PROSPECTIVE_E231.md": PLAN_SHA256,
        "E231_SOURCE_PACKAGE.sha256": SOURCE_PACKAGE_SHA256,
    }
    for name, pin in files.items():
        need(digest((HERE / name).read_bytes()) == pin, "frozen-e231-plan-or-manifest-differs")
    manifest = (HERE / "E231_SOURCE_PACKAGE.sha256").read_text(encoding="ascii")
    for line in manifest.splitlines():
        expected, name = line.split(maxsplit=1)
        need(Path(name).name == name and digest((HERE / name).read_bytes()) == expected,
             "frozen-e231-source-helper-differs")
    lock = parse((HERE / "SOURCE_LOCK_E231.json").read_bytes())
    configs = lock["request"]
    need(configs["origin"] == "https://pypi.org" and configs["path_template"] == "/simple/{canonical_project}/"
         and configs["accept"] == "application/vnd.pypi.simple.v1+json"
         and configs["accept_encoding"] == "identity" and configs["redirects"] == configs["retries"] == 0,
         "frozen-e231-network-scope-differs")
    return lock


def safe_header(headers, name):
    choices = headers.get_all(name, [])
    if len(choices) > 1:
        raise TransportStop("ambiguous-http-header")
    if not choices:
        return None
    val, = choices
    if len(val) > 256 or not val.isascii() or any(ord(c) < 32 or ord(c) > 126 for c in val):
        raise TransportStop("invalid-http-header-shape")
    return val.strip()


def read_response(resp, url, budget, cap):
    status = resp.status
    if status != 200:
        raise TransportStop("http-status-rejected", status)
    if resp.geturl() != url:
        raise TransportStop("effective-route-differs", status)
    mime = safe_header(resp.headers, "Content-Type")
    content_type = resp.headers.get_content_type()
    charset = resp.headers.get_content_charset()
    encoding = safe_header(resp.headers, "Content-Encoding")
    if mime is None or content_type != cap["accept"] or charset not in (None, "utf-8"):
        raise TransportStop("unexpected-simple-json-content-type", status)
    if encoding not in (None, cap["accept_encoding"]):
        raise TransportStop("unexpected-body-content-encoding", status)
    raw_length = safe_header(resp.headers, "Content-Length")
    if raw_length is not None and (not raw_length.isdecimal() or len(raw_length) > 12 or int(raw_length) <= 0):
        raise TransportStop("invalid-declared-body-length", status)
    length = int(raw_length) if raw_length is not None else None
    transfer = safe_header(resp.headers, "Transfer-Encoding")
    if transfer is not None and (transfer.lower() != "chunked" or length is not None):
        raise TransportStop("unexpected-or-ambiguous-body-framing", status)
    file_cap = min(cap["max_body_bytes_per_request"], cap["max_body_bytes_total"] - budget.body_read)
    if file_cap <= 0 or (length is not None and length > file_cap):
        raise TransportStop("declared-body-exceeds-cap", status)
    requested = length if length is not None else file_cap
    raw = bytearray()
    read = getattr(resp, "read1", resp.read)
    while len(raw) < requested:
        budget.remaining_time()
        want = min(CHUNK, requested - len(raw))
        block = read(want)
        if not isinstance(block, bytes) or len(block) > want:
            raise TransportStop("body-read-count-differs", status)
        budget.body_read += len(block)
        budget.remaining_time()
        if not block:
            break
        raw.extend(block)
    if length is None and len(raw) == file_cap:
        raise TransportStop("body-cap-reached-with-unconfirmed-eof", status)
    if not raw or (length is not None and len(raw) != length):
        raise TransportStop("empty-or-truncated-body", status)
    return bytes(raw), {
        "status": status, "request_url": url, "final_url": resp.geturl(), "content_type": content_type,
        "content_encoding": encoding, "transfer_encoding": transfer, "declared_content_length": length,
        "etag": safe_header(resp.headers, "ETag"),
        "pypi_last_serial": safe_header(resp.headers, "X-PyPI-Last-Serial"),
    }


def invoke(opener, url, budget, cap, utc_now):
    if budget.attempts >= cap["max_requests"]:
        raise TransportStop("metadata-request-cap")
    if budget.body_read >= cap["max_body_bytes_total"]:
        raise TransportStop("aggregate-body-cap-before-request")
    target = urlsplit(url)
    if target.scheme != "https" or target.netloc != "pypi.org" or target.query or target.fragment:
        raise TransportStop("request-outside-locked-origin")
    request = Request(url, method="GET", headers={
        "Accept": cap["accept"], "Accept-Encoding": cap["accept_encoding"], "User-Agent": USER_AGENT,
        "Connection": "close",
    })
    timeout = min(cap["request_timeout_seconds"], budget.remaining_time())
    started = utc_now()
    budget.attempts += 1
    try:
        with opener.open(request, timeout=timeout) as response:
            body, safe = read_response(response, url, budget, cap)
    except HTTPError as err:
        err.close()
        raise TransportStop("http-status-rejected", http_status=err.code) from None
    except (TimeoutError, URLError) as err:
        reason = err.reason if isinstance(err, URLError) else err
        timed_out = isinstance(reason, TimeoutError) or getattr(reason, "errno", None) == errno.ETIMEDOUT
        budget.remaining_time()
        raise TransportStop("metadata-request-timeout" if timed_out else "metadata-request-error") from None
    budget.remaining_time()
    return body, {**safe, "request_started_at_utc": started, "captured_at_utc": utc_now(),
                  "body_bytes": len(body), "body_sha256": digest(body)}


def write_bytes(path, body):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())


def record_capture(output, lock, opener, *, clock=monotonic, pause=sleep, utc_now=utc, enforce_alarm=False):
    names = roster_check(lock)
    output.mkdir(mode=0o700)
    for round_number in (1, 2):
        (output / f"round-{round_number}").mkdir(mode=0o700)
    started_utc = utc_now()
    cap = lock["request"]
    budget = Budget(clock(), clock, cap)
    responses = {name: [] for name in names}
    semantic = {}
    failure = None
    response_codes = None
    phase = "initialization"
    round_number = 0
    next_call = budget.start
    completed_pairs = 0
    try:
        @contextmanager
        def untimed_fixture_guard():
            yield

        with (timer(cap["wall_limit_seconds"]) if enforce_alarm else untimed_fixture_guard()):
            for round_number in (1, 2):
                phase = "capture"
                for name in names:
                    wait = max(0.0, next_call - clock())
                    if wait:
                        if wait >= budget.remaining_time():
                            raise TransportStop("capture-wall-limit")
                        pause(wait)
                    budget.remaining_time()
                    path = cap["path_template"].format(canonical_project=name)
                    body, item = invoke(opener, cap["origin"] + path, budget, cap, utc_now)
                    write_bytes(output / f"round-{round_number}" / f"{name}.json", body)
                    responses[name].append(item)
                    admitted = canonical_snapshot(body, name)
                    pin = digest(canonical(admitted))
                    item["canonical_snapshot_sha256"] = pin
                    if round_number == 1:
                        semantic[name] = pin
                    else:
                        if pin != semantic[name]:
                            raise TransportStop("canonical-repeated-metadata-differs")
                        item["raw_bytes_equal_to_first"] = item["body_sha256"] == responses[name][0]["body_sha256"]
                        completed_pairs += 1
                    next_call = clock() + cap["minimum_seconds_between_requests"]
                    budget.remaining_time()
    except Stop as err:
        failure = str(err)
        response_codes = getattr(err, "http_status", None)
    except (OSError, ValueError, RuntimeError, RecursionError):
        failure = "local-io-or-response-processing-error"
    complete = failure is None and completed_pairs == len(names) and budget.attempts == cap["max_requests"]
    if not complete and failure is None:
        failure = "incomplete-fixed-metadata-schedule"
    result = {
        "study": lock["study"], "source_lock_sha256": LOCK_SHA256, "prospective_sha256": PLAN_SHA256,
        "source_package_manifest_sha256": SOURCE_PACKAGE_SHA256, "collector_sha256": digest(Path(__file__).read_bytes()),
        "capture_started_at_utc": started_utc, "capture_closed_at_utc": utc_now(),
        "capture_elapsed_seconds": clock() - budget.start, "complete": complete,
        "transport_status": "verified" if complete else "stopped",
        "network_metadata_gets": budget.attempts, "distribution_or_auxiliary_requests": 0, "sum_body_bytes": budget.body_read,
        "responses": responses, "stable_projects": completed_pairs, "metadata_rounds_planned": 2,
        "canonical_capture_commitment": digest(canonical(semantic)) if complete else None,
        "release_role_files_owner_only": True, "oracle_outcomes_read_or_generated": 0,
        "retries": 0, "redirects_followed": 0, "terminal_failure_code": failure,
        "terminal_http_status": response_codes, "terminal_round": round_number,
        "terminal_phase": phase,
    }
    return result, store(output / "capture.json", result)


def main(args):
    os.umask(0o077)
    lock = verified_plan()
    opener = build_opener(NoRedirect())
    result, pin = record_capture(args.output, lock, opener, enforce_alarm=True)
    state = result["transport_status"]
    detail = f" ({result['terminal_failure_code']})" if not result["complete"] else ""
    print(f"E231 metadata capture {state}{detail}: {pin}")
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))
