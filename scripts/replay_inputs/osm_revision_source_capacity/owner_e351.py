"""Complete owner-only Phase B. Generated fixtures use the injected transport."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
from tempfile import TemporaryDirectory

import capture_e351 as cap
import matching_e351 as match
from projection_e351 import Observation

SPOOL_COLUMNS = ("window", "sequence", *Observation._fields)
SPOOL_SQL = ", ".join(SPOOL_COLUMNS)
SPOOL_DEFS = (
    "window TEXT", "sequence INTEGER", "node INTEGER", "version INTEGER", "action TEXT", "edit_utc TEXT",
    "changeset INTEGER", "visible INTEGER", "lat INTEGER", "lon INTEGER", "semantic_class TEXT",
    "name TEXT", "ref TEXT", "tags_sha256 TEXT", "nonidentity_sha256 TEXT", "exclusion TEXT",
)


def write_private(path, doc):
    raw = cap.canonical(doc)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return cap.digest(raw)


def input_at_most(path, count):
    with path.open("rb") as file:
        raw = file.read(count + 1)
    cap.need(len(raw) <= count, "E348_pinned_input_size_cap")
    return raw


def to_spool(connection, member, rows):
    values = ((member.window, member.sequence, *r) for r in rows)
    with connection:
        connection.executemany(
            f"INSERT INTO observations ({SPOOL_SQL}) VALUES ({','.join('?' for _ in SPOOL_COLUMNS)})", values)


def read_spool(connection):
    for window, sequence, *raw in connection.execute(
            f"SELECT {SPOOL_SQL} FROM observations ORDER BY node, version, sequence, rowid"):
        raw[Observation._fields.index("visible")] = bool(raw[Observation._fields.index("visible")])
        yield match.Occurrence(window, sequence, Observation(*raw))


def safe_shell(lock):
    return {
        "study": lock["study"], "E351_protocol_sha256": cap.PLAN_SHA, "E351_source_lock_sha256": cap.LOCK_SHA,
        "E348_safe_sha256": lock["E348_aggregate_sha256"], "E348_metadata_inventory_sha256": lock["E348_inventory_sha256"],
        "native_diff_route": "original windows on exact documented direct archive", "body_capture_complete": False,
        "E344_E347_E348_left_unchanged": True, "real_world_location_claim": False,
        "status": "capture_hard_stop", "typed_pairs_measured": False, "source_gate_passed": False,
        "redirects_followed": 0, "retries": 0, "outside_registered_diff_windows": 0, "state_refetch_requests": 0,
        "raw_diff_objects_persisted": 0, "first_public_web_time_verified": False,
        "prompt_or_model_access": False, "publication_authorized_here": False,
    }


def chosen_witness(edges, members):
    pin = {(i.window, i.sequence): i.state_sha256 for i in members}

    def node_phase(pair):
        a, b = pair.earlier.row, pair.later.row
        return {"role": pair.role, "node": pair.node, "class": a.semantic_class, "name_normalized": a.name,
                "ref": a.ref, "endpoints": [
                    {"version": event.row.version, "archive_sequence": event.sequence,
                     "matched_state_sha256": pin[event.window, event.sequence], "edit_utc": event.row.edit_utc,
                     "latitude_e7": event.row.lat, "longitude_e7": event.row.lon}
                    for event in (pair.earlier, pair.later)]}

    return [{"window": e.changed.earlier.window, "pair_witness_digest": e.key,
             "changed": node_phase(e.changed), "stable": node_phase(e.stable)} for e in edges]


def collect_and_grade(output, lock, scope, *, factory=cap.DirectCapture):
    match.checked_networkx()  # Provision exact matching before any data request.
    output.mkdir(mode=0o700)
    result = safe_shell(lock)
    client = factory(lock, scope)
    observed, action_counts, exclusion_counts = [], Counter(), Counter()
    accepted = []

    with TemporaryDirectory(prefix=".projection-work-", dir=output) as scratch:
        db = Path(scratch) / "temporary-owner-projection.sqlite"
        with closing(sqlite3.connect(db)) as segments:
            segments.execute(f"CREATE TABLE observations ({', '.join(SPOOL_DEFS)})")
            try:
                for member in scope.members:
                    rows, receipt = client.collect(member)
                    to_spool(segments, member, rows)
                    observed.append(receipt)
                    action_counts.update(receipt["action_counts"])
                    exclusion_counts.update(receipt["projection_exclusions"])
                cap.need(len(observed) == len(scope.members) == lock["objects"]
                         and client.budget.compressed == lock["exact_observed_encoded_bytes"],
                         "incomplete_registered_body_capture")
                result["body_capture_complete"] = True
                result["object_receipts_owner_only_sha256"] = write_private(output / "objects.owner-only.json", {
                    "E348_metadata_inventory_sha256": scope.e348_inventory_sha256,
                    "source_scope": lock["study"], "verified_objects": observed})
                segments.execute("CREATE INDEX version_order ON observations (node, version, sequence)")
                window_roles = {w: role for w, role, _, _ in cap.EXPECTED_WINDOWS}
                matches = match.qualify(read_spool(segments), scope.members, window_roles, witness=accepted.extend)
                result["matching"] = matches
                result["typed_pairs_measured"] = True
                gate = matches["window_and_role_gate_passed"] and matches["both_clocks_in_independently_verified_matches"]
                if gate:
                    result["matched_witness_owner_only_sha256"] = write_private(output / "qualified-matches.owner-only.json", {
                        "source_scope": lock["study"], "metadata_inventory_sha256": scope.e348_inventory_sha256,
                        "source_match_witness": chosen_witness(accepted, scope.members),
                    })
                    result["status"] = "source_eligible"
                    result["source_gate_passed"] = True
                else:
                    cap.need(not accepted, "no_private_rows_on_source_capacity_stop")
                    result["status"] = "source_capacity_stop"
            except (cap.CaptureStop, match.MatchStop) as exc:
                result["stop_code"] = str(exc)
            except (sqlite3.Error, OSError):
                result["stop_code"] = "owner_projection_IO_or_store_stop"

    result["wire_and_object_census"] = dict(client.census)
    result["accepted_compressed_bytes"] = client.budget.compressed
    result["accepted_decoded_bytes"] = client.budget.decoded
    result["accepted_node_rows"] = client.budget.node_rows
    result["accepted_action_counts"] = dict(action_counts)
    result["accepted_projection_exclusions"] = dict(exclusion_counts)
    pin = write_private(output / "aggregate.safe.json", result)
    return result, pin


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--e348-safe", type=Path, required=True)
    cli.add_argument("--e348-inventory", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--authorization", required=True)
    args = cli.parse_args()
    os.umask(0o077)
    try:
        cap.need(args.authorization == cap.AUTH, "E351_exact_separate_owner_authorization_required")
        lock = cap.load_lock()
        scope = cap.authenticate(lock, input_at_most(args.e348_safe, 1 << 20),
                                 input_at_most(args.e348_inventory, 1 << 20), args.authorization)
        result, pin = collect_and_grade(args.output, lock, scope)
        print(json.dumps({"status": result["status"], "aggregate_sha256": pin}, sort_keys=True))
        return 0 if result["source_gate_passed"] else 2
    except (cap.CaptureStop, match.MatchStop, sqlite3.Error, OSError, ValueError, KeyError, TypeError):
        raise SystemExit("E351_owner_metadata_or_output_setup_stopped") from None


if __name__ == "__main__":
    raise SystemExit(main())
