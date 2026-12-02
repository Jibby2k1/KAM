"""E348 direct OSM Foundation archive Phase A. No native diff body path."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
PROSPECTIVE_PIN = "7be0ba2cd82e96789c5a81805b581bc6eefd64a173acdc8c982d067bab4a6372"
LOCK_PIN = "449456d3d39c1ae59c9037f89156c3f44b467dd37b82e5438e6221e1ec63bce9"
AUTHORIZATION = "owner-authorized-e348-direct-osm-metadata-only"
EXPECTED_WINDOWS = (
    ("A", "commissioning", 4100000, 4100015),
    ("B", "commissioning", 4310000, 4310015),
    ("C", "replication_feasibility", 4520000, 4520015),
    ("D", "replication_feasibility", 4730000, 4730015),
)


class ScopeStop(Exception):
    pass


class ReferenceReject(Exception):
    pass


def need(ok, reason):
    if not ok:
        raise ScopeStop(reason)


def digest(data):
    return sha256(data).hexdigest()


def pinned(path, expected_sha256):
    data = path.read_bytes()
    need(digest(data) == expected_sha256, "sha256_pin_changed")
    return data


def load_design():
    lock = json.loads(pinned(HERE / "LOCK_E348.json", LOCK_PIN))
    pinned(HERE / "PROSPECTIVE_E348.md", PROSPECTIVE_PIN)
    original = json.loads(pinned(HERE / "SOURCE_LOCK_E344.json", lock["E344_source_lock_sha256"]))
    windows = tuple(tuple(w[k] for k in ("name", "role", "first", "last")) for w in original["fixed_windows"])
    need(windows == EXPECTED_WINDOWS, "original_registered_windows_changed")
    original_metadata = original["future_metadata_caps"]
    original_bodies = original["future_body_caps"]
    need(original_metadata == {"latest_states": lock["latest_states_max"],
         "numbered_states": lock["numbered_states_max"], "diff_head": lock["diff_head_max"],
         "state_and_headers_bytes": lock["state_and_headers_bytes_total_max"]},
         "original_metadata_limits_changed")
    need(original_bodies["encoded_bytes_per_object"] == lock["diff_encoded_bytes_per_object_max"]
         and original_bodies["encoded_bytes_total"] == lock["diff_encoded_bytes_total_max"]
         and original["source_gates"]["qualified_windows_minimum"] == 3
         and original["source_gates"]["requires_one_window_in_each_source_only_role"] is True,
         "original_source_gates_changed")
    return lock, original


def authenticate_e347(path, lock):
    raw = pinned(path, lock["E347_safe_admission_sha256"])
    d = json.loads(raw)
    required = {
        "study": "kam-e347-osm-replication-route-head-v1",
        "protocol_sha256": lock["E347_protocol_sha256"],
        "source_lock_sha256": lock["E347_source_lock_sha256"],
        "E344_immutable_stop_sha256": lock["E344_stop_sha256"],
        "status": "documented_redirect_matched", "scope": "one original-host HEAD",
        "request_attempts": 1, "response_status": 302, "redirects_followed": 0,
        "response_body_reads": 0, "retries": 0, "numbered_or_diff_requests": 0,
        "original_E344_stop_changed": False,
        "documented_redirect_consistent_for_separate_review": True,
        "next_acquisition_authorized_here": False,
        "location_binning": {
            "authority": "documented_eu_replication_bucket", "count": "one",
            "exact_documented_destination": True, "fragment_delimiter_present": False,
            "path": "documented_rewrite_latest_state", "query_delimiter_present": False, "scheme": "https",
        },
    }
    projection = {k: d.get(k) for k in required}
    need(json.dumps(projection, sort_keys=True) == json.dumps(required, sort_keys=True)
         and type(d.get("parsed_header_bytes")) is int and 0 < d["parsed_header_bytes"] <= 16384,
         "E347_exact_HEAD_admission_required")
    return digest(raw)


def is_ascii_digit(s):
    return s and all("0" <= c <= "9" for c in s)


def reference_parse_state(data, expected=None):
    """Independent tokenizer and wall-calendar check, deliberately not the regex parser."""
    if type(data) is not bytes or not 0 < len(data) <= 4096:
        raise ReferenceReject
    try:
        text = data.decode("ascii")
    except UnicodeError:
        raise ReferenceReject from None
    values = {}
    for row in text.split("\n"):
        if row.endswith("\r"):
            row = row[:-1]
        row = row.strip(" \t")
        if not row or row.startswith(("#", "!")):
            continue
        attribute, sep, value = row.partition("=")
        attribute = attribute.rstrip(" \t")
        allowed = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        if (not sep or not attribute or len(attribute) > 64 or attribute[0] not in allowed
                or any(c not in allowed + "0123456789_.-" for c in attribute)
                or attribute in values):
            raise ReferenceReject
        values[attribute] = value.lstrip(" \t")
    sequence = values.get("sequenceNumber", "")
    if not is_ascii_digit(sequence) or len(sequence) > 9:
        raise ReferenceReject
    number = int(sequence)
    if expected is not None and expected != number:
        raise ReferenceReject
    wall = values.get("timestamp", "")
    if "\\:" in wall:
        first, sep, rest = wall.partition("\\:")
        second, next_sep, tail = rest.partition("\\:")
        if not sep or not next_sep or "\\" in first + second + tail or ":" in first + second + tail:
            raise ReferenceReject
        wall = ":".join((first, second, tail))
    if (len(wall) != 20 or wall[4] != "-" or wall[7] != "-" or wall[10] != "T"
            or wall[13] != ":" or wall[16] != ":" or wall[19] != "Z"):
        raise ReferenceReject
    numbers = [wall[start:end] for start, end in ((0,4), (5,7), (8,10), (11,13), (14,16), (17,19))]
    if not all(is_ascii_digit(s) for s in numbers):
        raise ReferenceReject
    year, month, day, hour, minute, second = map(int, numbers)
    try:
        date(year, month, day)
    except ValueError:
        raise ReferenceReject from None
    if hour > 23 or minute > 59 or second > 59:
        raise ReferenceReject
    return number, wall


def audited_parser(engine, primary, tally):
    def compare(raw, expected=None):
        tally["states_parsed_by_both"] += 1
        try:
            actual = primary(raw, expected)
        except engine.LaneStop as error:
            try:
                reference_parse_state(raw, expected)
            except ReferenceReject:
                tally["joint_state_rejections"] += 1
                raise error from None
            raise engine.HardStop("independent_state_parser_disagreement") from None
        try:
            reference = reference_parse_state(raw, expected)
        except ReferenceReject:
            raise engine.HardStop("independent_state_parser_disagreement") from None
        engine.need((actual.sequence, actual.timestamp) == reference, "independent_state_parser_disagreement")
        tally["joint_state_acceptance"] += 1
        return actual
    return compare


def load_engine(lock, audit_counts):
    path = HERE / "frozen_e344_engine.py"
    raw = pinned(path, lock["E344_engine_sha256"])
    module = ModuleType("_isolated_e348_e344_controller")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    need((module.HOST, module.PREFIX, module.HEADER_LIMIT, module.STATE_LIMIT) ==
         ("planet.openstreetmap.org", "/replication/minute/",
          lock["header_bytes_per_response_max"], lock["state_bytes_per_object_max"])
         and module.MIN_START_SPACING_SECONDS == lock["request_spacing_seconds"]
         and module.TIMEOUT_SECONDS == lock["request_wall_seconds_max"]
         and lock["archive_port"] == 443 and module.SOURCE_LOCK_PIN == lock["E344_source_lock_sha256"]
         and module.PROSPECTIVE_PIN == lock["E344_prospective_sha256"], "inherited_transport_limits_changed")
    module.HOST, module.PREFIX = lock["archive_authority"], lock["archive_prefix"]
    module.parse_state = audited_parser(module, module.parse_state, audit_counts)

    class StrictReader(module.LimitedReader):
        isolated_head = False

        def read(self, size=-1):
            module.need(not self.isolated_head, "diff_HEAD_body_path_forbidden")
            return super().read(size)

        def readinto(self, target):
            module.need(not self.isolated_head, "diff_HEAD_body_path_forbidden")
            return super().readinto(target)

    class StrictResponse(module.BoundedResponse):
        def __init__(self, *args, method=None, **kwargs):
            super().__init__(*args, method=method, **kwargs)
            self.reader.isolated_head = method == "HEAD"

        def begin(self):
            super().begin()
            module.need(not self.headers.defects, "archive_malformed_HTTP_headers")

    class DirectTransport(module.Transport):
        def request(self, role, sequence=None):
            try:
                return super().request(role, sequence)
            except module.LaneStop as exc:
                if str(exc) == "publisher_redirect_not_followed":
                    raise module.HardStop("direct_archive_redirect_not_followed") from None
                raise

    module.LimitedReader = StrictReader
    module.BoundedResponse = StrictResponse
    module.Transport = DirectTransport
    return module


def empty_report(engine, original, lock, e347_pin):
    return {**engine.empty_report(original), "study": lock["study"], "status": "stop",
            "E344_immutable_stop_sha256": lock["E344_stop_sha256"],
            "E347_exact_passed_HEAD_sha256": e347_pin,
            "E348_protocol_sha256": PROSPECTIVE_PIN, "E348_source_lock_sha256": LOCK_PIN,
            "archive_direct_route_only": True, "E344_or_E347_artifacts_changed": False,
            "body_requests_authorized": False, "native_state_requests_are_phase_A_metadata": True}


def observe(engine, original, transport, report, audit_counts):
    """Return aggregate effects and, only upon gate success, an owner-only exact inventory."""
    private = None
    try:
        private = engine.sealed_phase(transport, original, report)
    except engine.HardStop as error:
        report["stop_code"] = str(error)
        report["status"] = "stop"
        report["eligible_for_separate_body_protocol_review"] = False
    report.pop("latest_state_response_sha256", None)
    report["phase_a_counts"] = dict(transport.calls)
    report["event_status_counts"] = dict(Counter(str(event["http"]) for event in transport.events))
    report["parsed_metadata_bytes"] = transport.budget.total
    report["parser_attestation"] = {
        key: audit_counts[key]
        for key in ("states_parsed_by_both", "joint_state_rejections", "joint_state_acceptance")
    }
    return private


def run(output, e347_safe):
    lock, original = load_design()
    e347_pin = authenticate_e347(e347_safe, lock)
    output.mkdir(mode=0o700)
    audit_counts = Counter()
    engine = load_engine(lock, audit_counts)
    numbers = [n for _, _, first, last in EXPECTED_WINDOWS for n in range(first, last + 1)]
    transport = engine.Transport(original, numbers)
    report = empty_report(engine, original, lock, e347_pin)
    private = observe(engine, original, transport, report, audit_counts)
    if private is not None:
        private.update({"study": lock["study"], "E347_exact_passed_HEAD_sha256": e347_pin,
                        "E348_protocol_sha256": PROSPECTIVE_PIN, "E348_source_lock_sha256": LOCK_PIN})
        report["owner_only_exact_metadata_inventory_sha256"] = engine.write(
            output / "eligible-inventory.owner-only.json", private)
    result_pin = engine.write(output / "aggregate.safe.json", report)
    print(json.dumps({"status": report["status"], "aggregate_sha256": result_pin}, sort_keys=True))
    return 0 if report["status"] == "metadata_eligible" else 2


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--e347-safe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        need(args.authorization == AUTHORIZATION, "owner_metadata_scope_not_authorized")
        return run(args.output, args.e347_safe)
    except (ScopeStop, ValueError, KeyError, OSError):
        raise SystemExit("E348_archive_metadata_setup_stopped") from None


if __name__ == "__main__":
    raise SystemExit(main())
