"""Owner-local OSM Phase B transport primitives. No acquisition CLI."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException, HTTPResponse, HTTPSConnection
import json
from pathlib import Path
import re
import signal
import ssl
from time import monotonic, sleep
import zlib

from projection_e351 import CheckedProjection, ProjectionStop, pos_reference, wall_reference

HERE = Path(__file__).resolve().parent
PLAN_SHA = "bffe4def498a868b0739778805609f1a64b143a7bc8d3b4a0716050a4a267a26"
LOCK_SHA = "469e59679c98185d2c302679d322b2dff732a06daec5ffe09c82bd1f924f8a7d"
AUTH = "owner-authorized-e351-exact-osm-diff-source-only"
HOST = "osm-planet-eu-central-1.s3.dualstack.eu-central-1.amazonaws.com"
PREFIX = "/planet/replication/minute/"
AGENT = "KAMRevisionResearchBot/1.0 (+https://github.com/Jibby2k1/KAM)"
EXPECTED_WINDOWS = (
    ("A", "commissioning", 4100000, 4100015), ("B", "commissioning", 4310000, 4310015),
    ("C", "replication_feasibility", 4520000, 4520015), ("D", "replication_feasibility", 4730000, 4730015),
)
STREAM_CHUNK = 65536
SHA256_TEXT = re.compile(r"[0-9a-f]{64}\Z")
BODY_LENGTH = re.compile(r"[0-9]{1,12}\Z")


class CaptureStop(Exception):
    pass


class WallStop(Exception):
    pass


def need(condition, reason):
    if not condition:
        raise CaptureStop(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def exact_projection(actual, expected):
    return type(actual) is dict and canonical({k: actual.get(k) for k in expected}) == canonical(expected)


def load_lock():
    scope = (HERE / "LOCK_E351.json").read_bytes()
    protocol = (HERE / "PROSPECTIVE_E351.md").read_bytes()
    need(digest(scope) == LOCK_SHA and digest(protocol) == PLAN_SHA, "E351_frozen_design_changed")
    lock = json.loads(scope)
    need((lock["origin"], lock["path_prefix"], lock["port"]) == (HOST, PREFIX, 443)
         and tuple(tuple(row) for row in lock["windows"]) == EXPECTED_WINDOWS,
         "E351_authority_or_original_scope_changed")
    return lock


@dataclass(frozen=True)
class Member:
    window: str
    role: str
    sequence: int
    state_timestamp: str
    state_sha256: str
    encoded_bytes: int

    @property
    def path(self):
        millions, remainder = divmod(self.sequence, 1_000_000)
        thousands, ones = divmod(remainder, 1000)
        return PREFIX + "{:03d}/{:03d}/{:03d}.osc.gz".format(millions, thousands, ones)


@dataclass(frozen=True)
class AdmittedScope:
    members: tuple
    e348_safe_sha256: str
    e348_inventory_sha256: str


def parse_admitted_state(raw, expected_sequence=None):
    need(type(raw) is dict and set(raw) == {"sequence", "timestamp", "sha256"}, "E348_state_schema")
    seq, stamp, pin = raw["sequence"], raw["timestamp"], raw["sha256"]
    need(type(seq) is int and 0 <= seq <= 999999999
         and (expected_sequence is None or expected_sequence == seq)
         and type(stamp) is str and wall_reference(stamp) == stamp and bool(stamp)
         and type(pin) is str and SHA256_TEXT.fullmatch(pin) is not None,
         "E348_named_state_sequence_time_or_hash_changed")
    return seq, stamp, pin


def authenticate(lock, e348_safe, e348_inventory, authorization):
    need(authorization == AUTH, "E351_exact_separate_owner_authorization_required")
    need(digest(e348_safe) == lock["E348_aggregate_sha256"]
         and digest(e348_inventory) == lock["E348_inventory_sha256"], "E348_exact_admission_commitment_changed")
    safe, inv = json.loads(e348_safe), json.loads(e348_inventory)
    shared = {
        "study": "kam-e348-osm-direct-archive-metadata-v1",
        "E347_exact_passed_HEAD_sha256": lock["E348_head_admission_sha256"],
        "source_design_sha256": lock["E344_source_scope_sha256"],
        "prospective_sha256": lock["E344_prospective_sha256"],
        "body_requests_authorized": False, "first_public_web_time_verified": False,
    }
    expected_safe = {**shared, "status": "metadata_eligible",
                     "owner_only_exact_metadata_inventory_sha256": lock["E348_inventory_sha256"],
                     "archive_direct_route_only": True, "completed_upper_bound_verified": True,
                     "state_window_gate_passes": True, "complete_size_window_gate_passes": True,
                     "encoded_aggregate_size_gate_passes": True,
                     "eligible_for_separate_body_protocol_review": True,
                     "phase_a_counts": {"diff_head": 64, "latest_states": 1, "numbered_states": 64},
                     "event_status_counts": {"200": 129},
                     "parser_attestation": {"joint_state_acceptance": 65, "joint_state_rejections": 0,
                                            "states_parsed_by_both": 65},
                     "body_requests": 0, "native_OSM_diff_body_reads": 0,
                     "redirects_followed": 0, "rerouting_or_retries": 0,
                     "encoded_bytes_in_size_qualified_windows": lock["exact_observed_encoded_bytes"]}
    need(exact_projection(safe, expected_safe), "E348_exact_complete_metadata_pass_required")
    need(exact_projection(inv, {**shared, "publisher_authority": HOST, "metadata_eligibility_only": True}),
         "E348_original_authority_and_inventory_policy_required")
    newest_seq, newest_stamp, newest_hash = parse_admitted_state(inv.get("newest"))
    need(newest_seq >= EXPECTED_WINDOWS[-1][-1], "E348_newest_bound_no_longer_matches")
    groups, receipts = inv.get("windows"), safe.get("windows")
    need(type(groups) is list and type(receipts) is list and len(groups) == len(receipts) == len(EXPECTED_WINDOWS),
         "E348_exact_four_complete_windows_required")
    members = []
    seen_hashes, seen_days = {newest_hash}, set()
    for region, census, plan in zip(groups, receipts, EXPECTED_WINDOWS):
        name, role, low, high = plan
        expected_common = {"name": name, "role": role}
        expected_census = {**expected_common, "registered_states": 16, "valid_states": 16,
                           "valid_diff_lengths": 16, "diff_heads_attempted": 16,
                           "size_qualified": True, "state_qualified": True,
                           "state_exclusions": {}, "diff_head_exclusions": {}}
        need(exact_projection(region, expected_common) and exact_projection(census, expected_census)
             and type(region.get("members")) is list and len(region["members"]) == high - low + 1,
             "E348_complete_ordered_window_schema_changed")
        window_stamps, window_sizes = [], []
        for number, entry in zip(range(low, high + 1), region["members"]):
            need(type(entry) is dict and set(entry) == {"state", "diff_encoded_bytes"},
                 "E348_named_archive_member_schema_changed")
            seq, stamp, state_pin = parse_admitted_state(entry["state"], number)
            size = entry["diff_encoded_bytes"]
            need(type(size) is int and 0 < size <= lock["compressed_per_object_max"]
                 and state_pin not in seen_hashes and stamp <= newest_stamp,
                 "E348_named_state_clock_or_declared_size_changed")
            seen_hashes.add(state_pin)
            window_stamps.append(stamp)
            window_sizes.append(size)
            members.append(Member(name, role, seq, stamp, state_pin, size))
        days = {stamp[:10] for stamp in window_stamps}
        need(all(a < b for a, b in zip(window_stamps, window_stamps[1:])) and not seen_days & days
             and type(census.get("encoded_bytes")) is int and sum(window_sizes) == census["encoded_bytes"],
             "E348_window_clock_or_sizing_inconsistent")
        seen_days |= days
    need(len({m.path for m in members}) == len(members) == lock["objects"]
         and sum(m.encoded_bytes for m in members) == lock["exact_observed_encoded_bytes"]
         <= lock["compressed_total_max"], "E348_object_or_aggregate_caps_changed")
    return AdmittedScope(tuple(members), lock["E348_aggregate_sha256"], lock["E348_inventory_sha256"])


@dataclass
class CaptureBudget:
    compressed: int = 0
    decoded: int = 0
    node_rows: int = 0


def verified_object(member, chunks, lock, budget):
    """Do not release any typed records until gzip EOF, CRC and both validations pass."""
    compressed = decoded = 0
    both_rows = []
    sha = sha256()
    packet = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    parser = CheckedProjection(member.state_timestamp, lock["node_rows_max"] - budget.node_rows, both_rows.append)
    try:
        for part in chunks:
            need(type(part) is bytes and 0 < len(part) <= STREAM_CHUNK, "diff_chunk_type_or_size_invalid")
            compressed += len(part)
            need(compressed <= member.encoded_bytes <= lock["compressed_per_object_max"]
                 and budget.compressed + compressed <= lock["compressed_total_max"],
                 "compressed_diff_byte_budget")
            sha.update(part)
            need(not packet.eof, "gzip_extra_member_or_trailing_bytes")
            while part:
                ceiling = min(lock["decoded_per_object_max"] - decoded,
                              lock["decoded_total_max"] - budget.decoded - decoded)
                need(ceiling >= 0, "decoded_diff_byte_budget")
                out = packet.decompress(part, min(STREAM_CHUNK, ceiling + 1))
                need(len(out) <= ceiling, "decoded_diff_byte_budget")
                decoded += len(out)
                if out:
                    parser.feed(out)
                need(not packet.unused_data, "gzip_extra_member_or_trailing_bytes")
                part = packet.unconsumed_tail
        need(compressed == member.encoded_bytes, "exact_compressed_content_length_differs")
        need(packet.eof, "incomplete_gzip_member_or_CRC")
        parser.feed(b"", final=True)
    except zlib.error:
        raise CaptureStop("gzip_or_CRC_invalid") from None
    except ProjectionStop as exc:
        raise CaptureStop(str(exc)) from None
    projection = sha256()
    for row in both_rows:
        projection.update(canonical(tuple(row)))
    budget.compressed += compressed
    budget.decoded += decoded
    budget.node_rows += parser.row_count
    return both_rows, {
        "sequence": member.sequence, "state_sha256": member.state_sha256,
        "compressed_object_sha256": sha.hexdigest(), "compressed_bytes": compressed, "decoded_bytes": decoded,
        "node_rows": parser.row_count, "valid_identity_node_rows": len(both_rows),
        "typed_projection_sha256": projection.hexdigest(),
        "action_counts": dict(parser.actions), "projection_exclusions": dict(parser.exclusions),
    }


class HeaderBudgetReader:
    def __init__(self, raw, cap):
        self.raw, self.cap = raw, cap
        self.header_mode, self.header_bytes, self.last_header = True, 0, None

    def readline(self, size=-1):
        need(self.header_mode, "unexpected_archive_body_line_read")
        remaining = self.cap - self.header_bytes
        need(remaining > 0, "archive_header_budget_exhausted")
        bound = remaining if size < 0 else min(remaining, size)
        data = self.raw.readline(bound)
        self.header_bytes += len(data)
        self.last_header = data
        need(len(data) < bound or data.endswith(b"\n"), "archive_header_line_overrun")
        return data

    def read(self, size=-1):
        need(not self.header_mode and 0 <= size <= STREAM_CHUNK, "archive_unbounded_body_read_forbidden")
        return self.raw.read(size)

    def readinto(self, target):
        need(not self.header_mode and len(target) <= STREAM_CHUNK, "archive_unbounded_body_read_forbidden")
        return self.raw.readinto(target)

    def close(self):
        self.raw.close()

    def flush(self):
        self.raw.flush()


class ArchiveResponse(HTTPResponse):
    def __init__(self, sock, *args, header_cap, **kwargs):
        super().__init__(sock, *args, **kwargs)
        self.meter = HeaderBudgetReader(self.fp, header_cap)
        self.fp = self.meter

    def begin(self):
        super().begin()
        need(self.meter.last_header in (b"\r\n", b"\n") and not self.headers.defects,
             "archive_malformed_or_incomplete_headers")
        self.meter.header_mode = False


@contextmanager
def deadline(seconds):
    def expired(*_):
        raise WallStop

    old = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def require_wire_header(response, expected):
    need(response.status == 200, "publisher_diff_status_outside_exact_200")
    values = response.headers.get_all("Content-Length", [])
    transfer = response.headers.get_all("Transfer-Encoding", [])
    content_ranges = response.headers.get_all("Content-Range", [])
    encodings = [value.strip().lower() for value in response.headers.get_all("Content-Encoding", [])]
    need(not transfer and not content_ranges and encodings in ([], ["identity"], ["gzip"], ["x-gzip"]),
         "publisher_diff_encoded_or_partial_wire")
    need(len(values) == 1 and BODY_LENGTH.fullmatch(values[0].strip()) is not None
         and int(values[0].strip()) == expected, "publisher_diff_header_length_changed")


def encoded_chunks(response, nbytes):
    remaining = nbytes
    while remaining > 0:
        chunk = response.read(min(STREAM_CHUNK, remaining))
        need(0 < len(chunk) <= remaining, "publisher_diff_truncated_wire")
        remaining -= len(chunk)
        yield chunk


class DirectCapture:
    def __init__(self, lock, admitted, *, connection=HTTPSConnection, now=monotonic, pause=sleep):
        need(admitted.e348_safe_sha256 == lock["E348_aggregate_sha256"]
             and admitted.e348_inventory_sha256 == lock["E348_inventory_sha256"]
             and len(admitted.members) == lock["objects"], "E348_scope_not_admitted")
        self.scope, self.lock = admitted, lock
        self.connection, self.now, self.pause = connection, now, pause
        self.census, self.last_start, self.next, self.failed = Counter(), None, 0, False
        self.budget = CaptureBudget()
        self.context = ssl.create_default_context()
        need(self.context.check_hostname and self.context.verify_mode == ssl.CERT_REQUIRED,
             "TLS_peer_verification_required")

    def collect(self, member):
        lock = self.lock
        need(not self.failed and self.next < len(self.scope.members) and self.scope.members[self.next] == member,
             "duplicate_or_out_of_order_or_unregistered_diff")
        if self.last_start is not None:
            self.pause(max(0, lock["seconds_min_between_starts"] - (self.now() - self.last_start)))
        self.last_start = self.now()
        self.next += 1
        response_status, client = None, None
        self.census["exact_GET_attempts"] += 1
        try:
            with deadline(lock["seconds_per_request_max"]):
                client = self.connection(HOST, 443, timeout=lock["seconds_per_request_max"], context=self.context)

                def factory(sock, *args, **kwargs):
                    return ArchiveResponse(sock, *args, header_cap=lock["headers_per_response_max"], **kwargs)

                client.response_class = factory
                client.request("GET", member.path, headers={
                    "Host": HOST, "User-Agent": AGENT, "Accept": "application/gzip, */*",
                    "Accept-Encoding": "identity", "Connection": "close",
                })
                with client.getresponse() as response:
                    response_status = response.status
                    require_wire_header(response, member.encoded_bytes)
                    rows, receipt = verified_object(member, encoded_chunks(response, member.encoded_bytes),
                                                    lock, self.budget)
            self.census["verified_diff_objects"] += 1
            return rows, receipt
        except (HTTPException, OSError, WallStop):
            self.failed = True
            raise CaptureStop("TLS_HTTP_or_per_request_wall_stop") from None
        except CaptureStop:
            self.failed = True
            raise
        finally:
            self.census["status_" + str(response_status)] += 1
            if client is not None:
                client.close()
