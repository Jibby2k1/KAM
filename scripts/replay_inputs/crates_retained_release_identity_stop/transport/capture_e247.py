"""Bounded official crates.io metadata transport for the sealed E247 study."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
import http.client
import json
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from oracle_e247 import LOCK, Stop, identity_queue, owner_url
from replay_e247 import commit, freeze_roster, nominated_census, reflect


ACCEPT = {
    "census": {"application/json"},
    "owner": {"application/json"},
    "api": {"application/json"},
    "index": {"application/x-ndjson", "application/json", "text/plain", "application/octet-stream"},
}
LIMIT = {"census": "max_identity_census_bytes", "owner": "max_owner_body_bytes",
         "api": "max_api_history_bytes", "index": "max_index_history_bytes"}
TRANSIENT = {408, 429, 500, 502, 503, 504}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check_url(url, kind):
    parts = urlsplit(url)
    expected = "index.crates.io" if kind == "index" else "crates.io"
    if (parts.scheme, parts.netloc) != ("https", expected) or not parts.path.startswith("/") or parts.fragment:
        raise Stop("transport-official-host-policy")


def retry_seconds(header):
    if not header:
        return 0.
    try:
        return max(float(header), 0.)
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            return max((date - datetime.now(timezone.utc)).total_seconds(), 0.)
        except (TypeError, ValueError, OverflowError):
            raise Stop("invalid-retry-after") from None


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


class Capture:
    def __init__(self, directory):
        self.directory = directory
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
        needed_wait = max(delay, LOCK["minimum_seconds_between_attempts"] - (monotonic() - self.previous), 0.)
        if self.attempts >= LOCK["max_http_attempts"] or monotonic() - self.began + needed_wait >= LOCK["max_seconds"]:
            raise Stop("transport-attempt-or-time-budget")
        sleep(needed_wait)
        self.attempts += 1
        self.phase_attempts[phase] += 1
        self.previous = monotonic()
        stamp = datetime.now(timezone.utc).isoformat()
        cap = min(LOCK[LIMIT[kind]], LOCK["max_all_body_bytes"] - self.total)
        if cap <= 0:
            raise Stop("transport-global-byte-budget")
        req = Request(url, headers={
            "User-Agent": "KAM research metadata audit (https://github.com/Jibby2k1/KAM)",
            "Accept": ", ".join(sorted(ACCEPT[kind])),
            "Accept-Encoding": "identity",
        })
        timeout = min(LOCK["request_socket_timeout_seconds"], LOCK["max_seconds"] - (monotonic() - self.began))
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
                if headers.get_content_type() not in ACCEPT[kind] or headers.get("Content-Encoding", "identity") != "identity":
                    raise Stop("unsupported-media-or-encoding")
                reported = headers.get("Content-Length")
                if reported is not None and (not reported.isdigit() or int(reported) > cap):
                    raise Stop("per-response-byte-cap")
                while len(consumed) < cap:
                    if monotonic() - self.began >= LOCK["max_seconds"]:
                        raise Stop("transport-wall-budget")
                    chunk = received.read(min(65536, cap - len(consumed)))
                    if not chunk:
                        break
                    consumed.extend(chunk)
                if reported is None and len(consumed) == cap:
                    raise Stop("unproven-body-completion-at-byte-cap")
                if not consumed or (reported is not None and len(consumed) != int(reported)):
                    raise Stop("empty-or-incomplete-body")
                if kind == "index" and not consumed.endswith(b"\n"):
                    raise Stop("incomplete-ndjson-line")
                state = "complete"
        except HTTPError as failure:
            record["status"] = failure.code
            record["retry-after"] = failure.headers.get("Retry-After") if failure.headers is not None else None
            state = f"http-{failure.code}"
            if failure.code in TRANSIENT:
                retry = retry_seconds(record["retry-after"])
            failure.close()
        except http.client.IncompleteRead as failure:
            if len(consumed) + len(failure.partial) <= cap:
                consumed.extend(failure.partial)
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
            if self.retries >= LOCK["max_transient_retries_total"]:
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


def run(capture):
    ids = {label: capture.fetch(phase, "census", url) for phase, label, url in identity_queue()}
    census = {label: capture.read(i) for label, i in ids.items()}
    nominated, _ = nominated_census(census)
    owner_ids = {
        name: capture.fetch("owners-before", "owner", owner_url(name))
        for name, _ in sorted(nominated.values())
    }
    roster = freeze_roster(census, {name: capture.read(i) for name, i in owner_ids.items()})
    if roster["status"] != "sealed-identity-plan":
        return roster
    save(capture.directory / "sealed-roster-private.json", roster)
    tally = {
        "status": roster["status"], "roster_sha256": commit(roster),
        "identity_components": roster["identity_components"], "reservation_components": roster["reservation_components"],
        "census_counts": roster["tally"], "owner_exclusions": roster["owner_exclusions"],
        "panel_counts": {label: len(groups) for label, groups in roster["panels"].items()},
    }
    save(capture.directory / "identity-safe.json", tally)
    print(json.dumps(tally, sort_keys=True), flush=True)
    selected = {row["representative"]: row for items in roster["panels"].values() for row in items}
    histories = {}
    for run_no in (1, 2):
        for name, row in sorted(selected.items()):
            pair = tuple(capture.fetch(f"history-{run_no}", kind, row[f"{kind}_url"]) for kind in ("api", "index"))
            histories.setdefault(name, []).append(pair)
    owner_ids = {
        name: capture.fetch("owners-after", "owner", row["owner_recheck_url"])
        for name, row in sorted(selected.items())
    }
    read = lambda seq: tuple(capture.read(i) for i in seq)
    history_bodies = {name: tuple(read(batch) for batch in rounds) for name, rounds in histories.items()}
    return reflect(roster, history_bodies, {name: capture.read(i) for name, i in owner_ids.items()})


def main(a):
    a.output.mkdir(mode=0o700)
    capture = Capture(a.output)
    try:
        result = run(capture)
    except Stop as failure:
        result = {"status": "transport-or-schema-stop", "reason": str(failure)}
    answer = {"study": LOCK["study"], **result, "transport": capture.summary()}
    save(a.output / "aggregate-safe.json", answer)
    print(json.dumps(answer, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
