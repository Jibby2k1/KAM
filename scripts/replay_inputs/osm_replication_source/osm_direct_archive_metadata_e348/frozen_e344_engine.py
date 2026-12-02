"""Phase A only: one bounded, direct OSM replication-minute metadata census."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException, HTTPResponse, HTTPSConnection
import json
import os
from pathlib import Path
import re
import signal
import ssl
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
STUDY = "kam-e344-osm-native-archive-metadata-v1"
PROSPECTIVE_PIN = "da2cdb8f584859b1f159f8ad86b73915b6e8d55584c37abc708bb5911efa0061"
SOURCE_LOCK_PIN = "bd42736cbbb4bed0a2de3f86bac744cf67b49eb49cf5e206716c7687f8d13d3c"
AUTH = "owner-authorized-e344-metadata-only"
HOST = "planet.openstreetmap.org"
PREFIX = "/replication/minute/"
AGENT = "KAMRevisionResearchBot/1.0 (+https://github.com/Jibby2k1/KAM)"
HEADER_LIMIT, STATE_LIMIT = 16384, 4096
TIMEOUT_SECONDS, MIN_START_SPACING_SECONDS = 12, 2
PROPERTY = re.compile(r"([A-Za-z][A-Za-z0-9_.-]{0,63})[ \t]*=[ \t]*(.*?)\Z")
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:"
                       r"[0-9]{2}:[0-9]{2}Z\Z")
LENGTH = re.compile(r"[0-9]{1,12}\Z")


class HardStop(Exception):
    pass


class LaneStop(Exception):
    pass


class Timeout(Exception):
    pass


def need(condition, code, stop=HardStop):
    if not condition:
        raise stop(code)


def sha(raw):
    return sha256(raw).hexdigest()


def canonical(document):
    return (json.dumps(document, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def utc_stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plan():
    raw = (HERE / "SOURCE_LOCK_E344.json").read_bytes()
    need(sha(raw) == SOURCE_LOCK_PIN and sha((HERE / "PROSPECTIVE_E344.md").read_bytes()) == PROSPECTIVE_PIN,
         "frozen_E344_source_lock_changed")
    lock = json.loads(raw)
    need(lock["authority"] == HOST and lock["feed_prefix"] == PREFIX,
         "unregistered_publisher_authority")
    return lock


def name(sequence, suffix):
    need(type(sequence) is int and 0 <= sequence <= 999999999 and suffix in (".state.txt", ".osc.gz"),
         "invalid_named_sequence_or_extension")
    digits = f"{sequence:09d}"
    return PREFIX + "/".join((digits[:3], digits[3:6], digits[6:])) + suffix


@dataclass(frozen=True)
class State:
    sequence: int
    timestamp: str
    sha256: str


def parse_state(raw, expected=None):
    need(type(raw) is bytes and 0 < len(raw) <= STATE_LIMIT, "state_empty_or_overrun", LaneStop)
    try:
        text = raw.decode("ascii", "strict")
    except UnicodeError:
        raise LaneStop("state_not_ASCII_properties") from None
    fields = {}
    for original in text.split("\n"):
        line = original.removesuffix("\r").strip(" \t")
        if not line or line[0] in "#!":
            continue
        match = PROPERTY.fullmatch(line)
        need(match is not None, "state_invalid_properties_line", LaneStop)
        key, value = match.groups()
        need(key not in fields, "state_duplicate_property", LaneStop)
        fields[key] = value
    sequence = fields.get("sequenceNumber", "")
    need(re.fullmatch(r"[0-9]{1,9}", sequence) is not None, "state_missing_or_invalid_sequence", LaneStop)
    seq = int(sequence)
    need(expected is None or seq == expected, "state_embedded_sequence_mismatch", LaneStop)
    raw_time = fields.get("timestamp", "")
    # Java properties spell the two literal colons as backslash-colon. Admit
    # either canonical spelling, while rejecting any other escape form.
    utc = raw_time.replace("\\:", ":")
    need(raw_time in (utc, utc.replace(":", "\\:")) and TIMESTAMP.fullmatch(utc) is not None,
         "state_timestamp_not_exact_UTC_second", LaneStop)
    try:
        datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise LaneStop("state_timestamp_calendar_invalid") from None
    return State(seq, utc, sha(raw))


@dataclass
class MetadataBudget:
    total_cap: int
    total: int = 0

    @property
    def remaining(self):
        return self.total_cap - self.total

    def charge(self, used):
        need(0 <= used <= self.remaining, "aggregate_metadata_byte_cap")
        self.total += used


class LimitedReader:
    """Bound HTTP bytes consumed while the stdlib parses fields and chunk framing."""
    def __init__(self, source, shared):
        self.source, self.shared = source, shared
        self.header_bytes = 0
        self.header_open = True
        self.last_header = None

    def _allowed(self):
        return (min(self.shared.remaining, HEADER_LIMIT - self.header_bytes)
                if self.header_open else self.shared.remaining)

    def _account(self, value):
        self.shared.charge(len(value))
        if self.header_open:
            self.header_bytes += len(value)
        return value

    def readline(self, size=-1):
        maximum = self._allowed()
        need(maximum > 0, "metadata_header_or_aggregate_limit")
        limited = size < 0 or maximum < size
        data = self._account(self.source.readline(maximum if limited else size))
        if self.header_open:
            self.last_header = data
        if limited and len(data) == maximum and not data.endswith(b"\n"):
            raise HardStop("metadata_header_or_aggregate_limit")
        return data

    def read(self, size=-1):
        maximum = self._allowed()
        need(0 <= size <= maximum, "metadata_bounded_read_required")
        return self._account(self.source.read(size))

    def readinto(self, target):
        need(0 <= len(target) <= self._allowed(), "metadata_bounded_read_required")
        count = self.source.readinto(target)
        need(type(count) is int and 0 <= count <= len(target), "metadata_read_counter_invalid")
        self.shared.charge(count)
        if self.header_open:
            self.header_bytes += count
        return count

    def flush(self):
        self.source.flush()

    def close(self):
        self.source.close()


class BoundedResponse(HTTPResponse):
    def __init__(self, sock, *args, budget, **kwargs):
        super().__init__(sock, *args, **kwargs)
        self.reader = LimitedReader(self.fp, budget)
        self.fp = self.reader

    def begin(self):
        super().begin()
        need(self.reader.last_header in (b"\r\n", b"\n"), "metadata_headers_truncated")
        self.reader.header_open = False


@contextmanager
def deadline(seconds):
    def expired(_signal, _frame):
        raise Timeout

    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def header_values(response, key):
    return response.headers.get_all(key, [])


def declared_size(response, maximum, *, required):
    values = header_values(response, "Content-Length")
    need(len(values) <= 1 and all(LENGTH.fullmatch(x.strip()) for x in values),
         "invalid_or_duplicate_content_length", LaneStop)
    need(values or not required, "required_content_length_missing", LaneStop)
    if not values:
        return None
    length = int(values[0].strip())
    need(0 < length <= maximum, "declared_content_length_outside_cap", LaneStop)
    return length


def actual_payload(response, method, per_diff_cap, budget):
    encodings = [x.strip().lower() for x in header_values(response, "Content-Encoding")]
    supported = ([], ["identity"]) if method == "GET" else ([], ["identity"], ["gzip"], ["x-gzip"])
    need(encodings in supported and not header_values(response, "Content-Range"),
         "encoded_or_partial_transport_outside_scope", LaneStop)
    transfer = [x.strip().lower() for x in header_values(response, "Transfer-Encoding")]
    if method == "HEAD":
        need(not transfer, "ambiguous_declared_head_length", LaneStop)
        return declared_size(response, per_diff_cap, required=True)
    formats = header_values(response, "Content-Type")
    need(len(formats) <= 1 and (not formats or formats[0].split(";",1)[0].strip().lower() in
         ("text/plain", "application/octet-stream")), "unexpected_state_media_type", LaneStop)
    length = declared_size(response, STATE_LIMIT, required=False)
    need(transfer in ([], ["chunked"]) and (not transfer or length is None),
         "ambiguous_state_transport_length", LaneStop)
    if length is not None:
        need(length <= budget.remaining, "aggregate_metadata_byte_cap")
        data = response.read(length)
        need(len(data) == length, "truncated_state_response", LaneStop)
    else:
        bound = min(STATE_LIMIT + 1, budget.remaining)
        need(bound > 0, "aggregate_metadata_byte_cap")
        data = response.read(bound)
        if len(data) == bound and bound <= STATE_LIMIT:
            raise HardStop("state_end_unresolved_at_metadata_byte_cap")
    need(0 < len(data) <= STATE_LIMIT, "state_empty_or_overrun", LaneStop)
    return data


class Transport:
    def __init__(self, lock, sequences, *, now=monotonic, pause=sleep, connection=HTTPSConnection):
        self.authorized = set(sequences)
        self.now, self.pause, self.connection = now, pause, connection
        self.per_diff_cap = lock["future_body_caps"]["encoded_bytes_per_object"]
        self.caps = lock["future_metadata_caps"]
        self.budget = MetadataBudget(self.caps["state_and_headers_bytes"])
        self.last = None
        self.context = ssl.create_default_context()
        need(self.context.check_hostname and self.context.verify_mode == ssl.CERT_REQUIRED,
             "TLS_hostname_verification_off")
        self.calls, self.events, self.met, self.heads = Counter(), [], set(), None

    def set_complete_head_sequences(self, sequences):
        selected = set(sequences)
        need(self.heads is None and selected <= self.authorized and
             self.calls["numbered_states"] == len(self.authorized),
             "head_lane_called_before_frozen_state_census")
        self.heads = selected

    def request(self, role, sequence=None):
        if role == "latest_states":
            need(sequence is None and not self.events, "latest_must_be_exactly_first")
            method, path = "GET", PREFIX + "state.txt"
        elif role == "numbered_states":
            need(sequence in self.authorized and self.calls["latest_states"] == 1 and self.heads is None,
                 "unregistered_numbered_state")
            method, path = "GET", name(sequence, ".state.txt")
        else:
            need(role == "diff_head" and self.heads is not None and sequence in self.heads,
                 "unregistered_or_unqualified_head")
            method, path = "HEAD", name(sequence, ".osc.gz")
        need(self.calls[role] < self.caps[role] and (method, path) not in self.met,
             "duplicate_or_over_budget_metadata_request")
        if self.last is not None:
            self.pause(max(0, MIN_START_SPACING_SECONDS - (self.now() - self.last)))
        self.last = self.now()
        before = self.budget.total
        event = {"phase": role, "http": None, "elapsed_seconds": None, "parsed_metadata_bytes": None}
        self.met.add((method, path))
        self.calls[role] += 1
        self.events.append(event)
        client = None
        try:
            with deadline(TIMEOUT_SECONDS):
                client = self.connection(HOST, 443, timeout=TIMEOUT_SECONDS, context=self.context)
                client.response_class = lambda sock, *a, **k: BoundedResponse(sock, *a, budget=self.budget, **k)
                client.request(method, path, headers={"Host": HOST, "User-Agent": AGENT,
                    "Accept": "text/plain, application/octet-stream" if method == "GET" else "application/gzip, */*",
                    "Accept-Encoding": "identity", "Connection": "close"})
                response = client.getresponse()
                with response:
                    event["http"] = response.status
                    if response.status in (401, 403, 407, 429) or response.status >= 500:
                        raise HardStop("publisher_denial_rate_limit_or_unavailable")
                    if 300 <= response.status < 400:
                        raise LaneStop("publisher_redirect_not_followed")
                    if response.status in (404, 410):
                        raise LaneStop("named_metadata_not_found")
                    need(response.status == 200, "publisher_metadata_status_outside_scope", LaneStop)
                    return actual_payload(response, method, self.per_diff_cap, self.budget)
        except (HTTPException, OSError, Timeout):
            raise HardStop("TLS_HTTP_transport_or_wall_stop") from None
        finally:
            if client is not None:
                client.close()
            event["elapsed_seconds"] = round(self.now() - self.last, 6)
            event["parsed_metadata_bytes"] = self.budget.total - before


def ordinary_gate(lanes, lock):
    return (len(lanes) >= lock["source_gates"]["qualified_windows_minimum"]
            and len({lane["role"] for lane in lanes}) == 2)


def sealed_phase(transport, lock, aggregate):
    windows = lock["fixed_windows"]
    states, heads = {}, {}
    ready = {}
    try:
        newest = parse_state(transport.request("latest_states"))
    except LaneStop as error:
        raise HardStop("latest_" + str(error)) from None
    need(newest.sequence >= max(w["last"] for w in windows), "latest_state_does_not_bound_original_scope")
    aggregate["completed_upper_bound_verified"] = True
    aggregate["latest_state_response_sha256"] = newest.sha256
    for window, report in zip(windows, aggregate["windows"]):
        lane = {}
        for seq in range(window["first"], window["last"] + 1):
            try:
                lane[seq] = parse_state(transport.request("numbered_states", seq), seq)
                report["valid_states"] += 1
            except LaneStop as error:
                errs = report["state_exclusions"]
                errs[str(error)] = errs.get(str(error), 0) + 1
        states[window["name"]] = lane
        if len(lane) != report["registered_states"]:
            continue
        clocks = [state.timestamp for state in lane.values()]
        if any(a >= b for a, b in zip(clocks, clocks[1:])):
            report["state_exclusions"]["nonincreasing_window_timestamps"] = 1
        else:
            ready[window["name"]] = {timestamp[:10] for timestamp in clocks}
    conflict = {key for key, dates in ready.items()
                if any(dates & v for other, v in ready.items() if other != key)}
    head_lanes = [report for report in aggregate["windows"]
                  if report["name"] in ready and report["name"] not in conflict]
    for report in aggregate["windows"]:
        if report["name"] in conflict:
            report["state_exclusions"]["complete_windows_share_UTC_date"] = 1
        report["state_qualified"] = report in head_lanes
    aggregate["state_window_gate_passes"] = ordinary_gate(head_lanes, lock)

    transport.set_complete_head_sequences(
        seq for report in head_lanes for seq in states[report["name"]])
    sized = []
    for report in head_lanes:
        lane = report["name"]
        sizes = {}
        for seq in states[lane]:
            report["diff_heads_attempted"] += 1
            try:
                sizes[seq] = transport.request("diff_head", seq)
                report["valid_diff_lengths"] += 1
            except LaneStop as error:
                report["diff_head_exclusions"][str(error)] = 1
                break
        if len(sizes) == report["registered_states"]:
            report["size_qualified"] = True
            report["encoded_bytes"] = sum(sizes.values())
            heads[lane] = sizes
            sized.append(report)
    total = sum(report["encoded_bytes"] for report in sized)
    aggregate["encoded_bytes_in_size_qualified_windows"] = total
    aggregate["complete_size_window_gate_passes"] = ordinary_gate(sized, lock)
    aggregate["encoded_aggregate_size_gate_passes"] = total <= lock["future_body_caps"]["encoded_bytes_total"]
    eligible = (aggregate["state_window_gate_passes"] and aggregate["complete_size_window_gate_passes"]
                and aggregate["encoded_aggregate_size_gate_passes"])
    aggregate["eligible_for_separate_body_protocol_review"] = eligible
    aggregate["status"] = "metadata_eligible" if eligible else "metadata_capacity_stop"
    if not eligible:
        return None
    return {
        "source_design_sha256": SOURCE_LOCK_PIN, "prospective_sha256": PROSPECTIVE_PIN,
        "publisher_authority": HOST, "first_public_web_time_verified": False,
        "metadata_eligibility_only": True, "body_requests_authorized": False,
        "newest": vars(newest),
        "windows": [{"name": report["name"], "role": report["role"],
            "members": [{"state": vars(state), "diff_encoded_bytes": heads[report["name"]][seq]}
                       for seq, state in states[report["name"]].items()]}
                    for report in sized],
    }


def empty_report(lock):
    return {
        "study": STUDY, "status": "stop", "source_design_sha256": SOURCE_LOCK_PIN,
        "prospective_sha256": PROSPECTIVE_PIN, "completed_upper_bound_verified": False,
        "state_window_gate_passes": False, "complete_size_window_gate_passes": False,
        "encoded_aggregate_size_gate_passes": False, "eligible_for_separate_body_protocol_review": False,
        "body_requests": 0, "native_OSM_diff_body_reads": 0, "rerouting_or_retries": 0,
        "redirects_followed": 0, "first_public_web_time_verified": False, "typed_revision_pairs_measured": False,
        "windows": [{"name": w["name"], "role": w["role"], "registered_states": w["last"]-w["first"]+1,
                     "valid_states": 0, "state_exclusions": {}, "state_qualified": False,
                     "diff_heads_attempted": 0, "valid_diff_lengths": 0, "diff_head_exclusions": {},
                     "size_qualified": False, "encoded_bytes": None} for w in lock["fixed_windows"]],
    }


def write(path, document):
    blob = canonical(document)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    return sha(blob)


def run(output, lock):
    output.mkdir(mode=0o700)
    expected = [seq for window in lock["fixed_windows"] for seq in range(window["first"], window["last"]+1)]
    need(len(set(expected)) == len(expected) == 64, "frozen_sequential_roster_wrong")
    transport = Transport(lock, expected)
    report = empty_report(lock)
    before = utc_stamp()
    try:
        private = sealed_phase(transport, lock, report)
        if private is not None:
            report["owner_exact_body_candidates_sha256"] = write(
                output / "eligible-inventory.owner-only.json", private)
    except HardStop as error:
        report["stop_code"] = str(error)
        report["status"] = "stop"
        report["eligible_for_separate_body_protocol_review"] = False
    finally:
        report["phase_a_counts"] = dict(transport.calls)
        report["parsed_metadata_bytes"] = transport.budget.total
        report["event_status_counts"] = dict(Counter(str(event["http"]) for event in transport.events))
        report["started_utc"] = before
        report["finished_utc"] = utc_stamp()
        pin = write(output / "aggregate.safe.json", report)
    print(json.dumps({"status": report["status"], "aggregate_sha256": pin}))
    return 0 if report["status"] != "stop" else 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        need(args.authorization == AUTH, "metadata_scope_not_authorized")
        return run(args.output, plan())
    except (ValueError, OSError, KeyError, HardStop):
        raise SystemExit("E344_metadata_setup_stopped") from None


if __name__ == "__main__":
    raise SystemExit(main())
