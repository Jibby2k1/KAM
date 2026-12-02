"""E253 bounded official transport derived from the E250 exact collector."""

from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import http.client
import json
from math import isfinite
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from oracle_e250 import Stop, history_urls, owner_url

ACCEPT = {
    "owner": {"application/json"},
    "api": {"application/json"},
    "index": {"application/x-ndjson", "application/json", "text/plain", "application/octet-stream"},
}
LIMIT = {"owner": "max_owner_body_bytes", "api": "max_api_history_bytes", "index": "max_sparse_history_bytes"}
TRANSIENT = {408, 500, 502, 503, 504}
UA = "KAM-Release-Metadata-Research/1.0 (+https://github.com/Jibby2k1/KAM)"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check_url(url, kind):
    parts = urlsplit(url)
    if kind not in ACCEPT:
        raise Stop("transport-unregistered-request-kind")
    expected = "index.crates.io" if kind == "index" else "crates.io"
    if (parts.scheme, parts.netloc) != ("https", expected) or not parts.path.startswith("/") or parts.fragment:
        raise Stop("transport-official-host-policy")
    if not re.fullmatch(r"/[A-Za-z0-9_/-]+", parts.path):
        raise Stop("transport-unregistered-request")
    parts_path = parts.path.strip("/").split("/")
    if kind == "owner":
        target = owner_url(parts_path[-2]) if len(parts_path) == 5 else None
    elif kind == "api":
        target = history_urls(parts_path[-1])[0]
    elif kind == "index":
        target = history_urls(parts_path[-1])[1]
    else:
        target = None
    if target != url:
        raise Stop("transport-unregistered-request")


def retry_seconds(header):
    if not header:
        return 0.
    try:
        delay = float(header)
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            delay = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            raise Stop("invalid-retry-after") from None
    if not isfinite(delay):
        raise Stop("invalid-retry-after")
    return max(delay, 0.)


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


class Capture:
    def __init__(self, directory, limits):
        self.directory = directory
        self.limits = limits
        self.began = monotonic()
        self.previous = -1e6
        self.attempts = 0
        self.retries = 0
        self.total = 0
        self.staged = {}
        self.phase_attempts = Counter()
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def ledger(self, record):
        with (self.directory / "transport-private.jsonl").open("a") as log:
            log.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")

    def one(self, phase, kind, url, delay):
        check_url(url, kind)
        cap = min(self.limits[LIMIT[kind]], self.limits["max_all_body_bytes"] - self.total)
        if cap <= 0:
            raise Stop("transport-global-byte-budget")
        needed_wait = max(delay, self.limits["minimum_seconds_between_attempts"] - (monotonic() - self.previous), 0.)
        if self.attempts >= self.limits["max_http_attempts"] or monotonic() - self.began + needed_wait >= self.limits["max_seconds"]:
            raise Stop("transport-attempt-or-time-budget")
        sleep(needed_wait)
        self.attempts += 1
        self.phase_attempts[phase] += 1
        self.previous = monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        req = Request(url, headers={
            "User-Agent": UA,
            "Accept": ", ".join(sorted(ACCEPT[kind])),
            "Accept-Encoding": "identity",
        })
        timeout = min(self.limits["request_socket_timeout_seconds"], self.limits["max_seconds"] - (monotonic() - self.began))
        record = {"ordinal": self.attempts, "phase": phase, "kind": kind, "url": url, "utc": stamp}
        consumed = bytearray()
        state = "transport-unknown"
        retry = None
        try:
            with self.opener.open(req, timeout=timeout) as received:
                headers = received.headers
                record.update({str(k).lower(): headers.get(k) for k in (
                    "Content-Type", "Content-Encoding", "Content-Length", "ETag", "Last-Modified", "Retry-After",
                )})
                record["status"] = received.status
                if received.status != 200 or received.geturl() != url:
                    raise Stop("unexpected-status-or-redirect")
                if headers.get("Content-Type") is None or headers.get_content_type() not in ACCEPT[kind] or headers.get("Content-Encoding", "identity") != "identity":
                    raise Stop("unsupported-media-or-encoding")
                reported = headers.get("Content-Length")
                if reported is not None and (not reported.isdigit() or int(reported) > cap):
                    raise Stop("per-response-byte-cap")
                while len(consumed) < cap:
                    if monotonic() - self.began >= self.limits["max_seconds"]:
                        raise Stop("transport-wall-budget")
                    chunk = received.read(min(65536, cap - len(consumed)))
                    if not chunk:
                        break
                    consumed.extend(chunk)
                if reported is None and len(consumed) == cap:
                    raise Stop("unproven-body-completion-at-byte-cap")
                if reported is not None and len(consumed) < int(reported):
                    raise http.client.IncompleteRead(b"", int(reported) - len(consumed))
                if not consumed or (reported is not None and len(consumed) != int(reported)):
                    raise Stop("empty-or-incomplete-body")
                if kind == "index" and not consumed.endswith(b"\n"):
                    raise Stop("incomplete-ndjson-line")
                state = "complete"
        except HTTPError as failure:
            record["status"] = failure.code
            record["retry-after"] = failure.headers.get("Retry-After") if failure.headers is not None else None
            state = f"http-{failure.code}"
            failure.close()
            if failure.code in TRANSIENT:
                retry = retry_seconds(record["retry-after"])
        except http.client.IncompleteRead as failure:
            consumed.extend(failure.partial)
            if len(consumed) > cap:
                state = "partial-body-over-read"
            else:
                state = "incomplete-body"
                retry = 0.
        except (URLError, TimeoutError, ConnectionError):
            state = "network-interruption"
            retry = 0.
        except Stop as failure:
            state = str(failure)
        finally:
            self.total += len(consumed)
            record.update({"bytes": len(consumed), "state": state})
            if state == "complete":
                pin = sha256(consumed).hexdigest()
                record["body_sha256"] = pin
                file = self.directory / f"payload-{self.attempts:03}.private"
                with file.open("xb") as bodyfile:
                    bodyfile.write(consumed)
                self.staged[self.attempts] = file, pin, len(consumed)
            self.ledger(record)
        if state == "complete":
            return self.attempts, None
        if retry is not None:
            return None, retry
        raise Stop(state)

    def fetch(self, phase, kind, url):
        attempt, retry = self.one(phase, kind, url, 0.)
        if retry is not None:
            if self.retries >= self.limits["max_transient_retries_total"]:
                raise Stop("transport-retry-budget")
            self.retries += 1
            attempt, retry = self.one(phase, kind, url, retry)
        if attempt is None:
            raise Stop("repeated-transient-failure")
        return attempt

    def read(self, attempt):
        file, pin, size = self.staged[attempt]
        data = file.read_bytes()
        if len(data) != size or sha256(data).hexdigest() != pin:
            raise Stop("stored-transport-receipt-changed")
        return data

    def summary(self):
        return {
            "attempts": self.attempts, "phase_attempts": dict(self.phase_attempts),
            "retry_attempts": self.retries, "response_body_bytes": self.total,
            "complete_responses": len(self.staged), "elapsed_seconds": monotonic() - self.began,
        }


