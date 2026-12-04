"""Replay one separately registered prefix-27 role into blinded source artifacts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import materialize_fresh_spans as legacy
import prefix27_role_issuer as issuer


prefix = issuer.prefix
census, graph, parquet, geometry = issuer.census, issuer.graph, issuer.parquet, prefix.geometry
require = issuer.require
REGISTRATION = "kam-nq-prefix27-materializer-registration-v1"
MATERIAL_ROLE = "prefix27_blinded_source_geometry"
MATERIAL_STUDY = "kam-nq-prefix27-blind-source-materialization-v1"
TOKEN_STUDY = "kam-nq-prefix27-blind-source-token-wire-v1"
RANGE_STUDY = "kam-nq-prefix27-blind-source-range-wire-v1"
OWNER_STUDY = "kam-nq-prefix27-owner-grading-orientation-v1"
ISSUER_PIN = "51677ad600875e531be1ad71ebf67f1cb0408169b9409df2008b910169758e5b"
RESERVATION_PROTOCOL = "689277e64f06b603eaa96fd6f931324fca84bf9f47116c6622d8ae52c4ca94ca"
LEGACY_PIN = "97247b34e6cdaf7c2e5445db05e91a5ec82a38e25b7025558e31f0e0328221fd"
COUNTS = dict.fromkeys(graph.BANDS, 48)
ARTICLE_COUNT = sum(COUNTS.values())
ID_DOMAIN = b"kam:nq:prefix27:materializer:v1:blind-case:"
VIEW_DOMAIN = b"kam:nq:prefix27:materializer:v1:blind-view-order:"
ROW_FIELDS = ("case_hmac", "component_hmac", "band", "source_member", "line_ordinal", "geometry_sha256")
FALSE = ("worker_tokens_materialized", "answer_labels_issued", "model_run", "held_scores_opened",
         "scoring_authorized")


def exact(value, keys):
    return type(value) is dict and set(value) == set(keys)


def data_digest(value):
    return sha256(census.json_bytes(value)).hexdigest()


def sealed_json(path, pin, *, private=True, max_bytes=1_048_576):
    require(issuer.pin(pin), "a full independently committed document SHA is required")
    with census.ordinary_file(path, private=private) as stream:
        start = census.snapshot(stream)
        require(0 < start[2] <= max_bytes, "sealed source document has an invalid extent")
        if private:
            require(stat.S_IMODE(os.fstat(stream.fileno()).st_mode) == 0o600, "owner document is not mode 0600")
        raw = stream.read(start[2]+1)
        require(len(raw) == start[2] and hmac.compare_digest(sha256(raw).hexdigest(), pin)
                and census.snapshot(stream) == start, "sealed source document changed its exact bytes")
    decoded = census.decode_json(raw)
    require(census.json_bytes(decoded) == raw, "sealed source document is not canonical JSON")
    return decoded


def admit_registration(registration, *, protocol_sha256, reservation_sha256):
    require(issuer.pin(protocol_sha256) and issuer.pin(reservation_sha256)
            and protocol_sha256 not in (RESERVATION_PROTOCOL, prefix.PROSPECT),
            "materialization needs its own prospect after the source reservation")
    expected = {
        "study": REGISTRATION, "role": MATERIAL_ROLE, "source_role": issuer.ROLE,
        "protocol_sha256": protocol_sha256, "reservation_sha256": reservation_sha256,
        "articles_by_width": COUNTS, "model_run_authorized": False, "scoring_authorized": False,
    }
    require(exact(registration, (*expected, "membership_sha256"))
            and census.json_bytes({key: registration[key] for key in expected}) == census.json_bytes(expected)
            and issuer.pin(registration["membership_sha256"]),
            "independent materialization registration does not authorize this exact source-only roster")


def source_counts(capacity, registered, metadata):
    order = [member[0] for member in registered]
    require(type(capacity) is dict and capacity.get("study") == prefix.STUDY
            and capacity.get("prospect_sha256") == prefix.PROSPECT
            and capacity.get("metadata_authority_sha256") == prefix.AUTHORITY
            and capacity.get("supplemental_history_sha256") == prefix.LEDGER
            and capacity.get("implementation_sha256") == issuer.OLD_PREFIX_IMPLEMENTATION
            and capacity.get("old_source_seal_sha256") == prefix.OLD_SEAL
            and capacity.get("predecessor_expanded_distinct_components") == 112
            and capacity.get("tokenizer_sha256") == census.TOKENIZER_PIN
            and capacity.get("tokenizer_config_sha256") == census.TOKENIZER_CONFIG_PIN
            and capacity.get("overlap_scope") == issuer.SCOPE
            and capacity.get("old_final_24_subtree_exact") is capacity.get("old_memberships_replayed_exact") is True
            and all(capacity.get(flag) is False for flag in
                    ("new_role_issued", "worker_tokens_materialized", "model_run", "held_scores_opened")),
            "the original exact prefix-27 source capacity did not authorize this registry")
    subtree = capacity["prefix27"]
    require(subtree["prefix"] == 27 and len(order) == len(set(order)) == 27 and subtree["shards"] == order
            and subtree["known_scope_independent_candidates_by_width"] == issuer.EXPECTED_CAPACITY
            and capacity["additional_train_metadata"] == [metadata[name] for name in order[24:]]
            and set(subtree["by_shard"]) == set(order), "the exact archived publisher row roster differs")
    counts = {}
    for name in order:
        audit = subtree["by_shard"][name]
        count = audit["rows_first_pass"]
        require(type(count) is int and count > 0 and count == audit["rows_second_pass"],
                "no original counted publisher rows for this member")
        counts[name] = count
    require(sum(counts.values()) == subtree["candidate_rows"], "recorded whole-prefix row count differs")
    return counts


def admit_membership(reservation, membership, registration, key, counts, scope_limits):
    lineage = {
        "role_protocol_sha256": RESERVATION_PROTOCOL, "prefix27_capacity_sha256": issuer.CAPACITY_PIN,
        "publisher_registry_sha256": prefix.AUTHORITY, "history_ledger_sha256": prefix.LEDGER,
        "prior_membership_seal_sha256": prefix.OLD_SEAL, "role": issuer.ROLE, "overlap_scope": issuer.SCOPE,
    }
    require(type(key) is bytes and len(key) == 32, "a valid independently issued owner key is required")
    key_digest = sha256(issuer.KEY_DOMAIN+key).hexdigest()
    expected = {
        "study": issuer.STUDY, **lineage, "prefix": 27, "minimum_by_width": COUNTS,
        "membership_key_sha256": key_digest, "source_capacity_by_width": issuer.EXPECTED_CAPACITY,
        "sealed_by_width": COUNTS, "remaining_by_width": {"2k-4k": 19, "4k-8k": 48},
        "source_capacity_passed": True, "capacity_replayed_exactly": True,
        "previous_memberships_replayed_exactly": True, "membership_issued": True,
        "complete_original_capacity_receipt_reproduced": True, "scope_limits": scope_limits,
        "role_issuer_sha256": ISSUER_PIN, "capacity_implementation_sha256": issuer.OLD_PREFIX_IMPLEMENTATION,
        "predecessor_reserved_components": 112, **dict.fromkeys(FALSE, False),
    }
    membership_pin = registration["membership_sha256"]
    require(exact(reservation, (*expected, "membership_sha256"))
            and census.json_bytes({name: reservation[name] for name in expected}) == census.json_bytes(expected)
            and reservation["membership_sha256"] == membership_pin
            and data_digest(membership) == membership_pin,
            "the reservation or exact opaque pointer bytes differ from their frozen source role")
    member_header = {"study": issuer.MEMBERSHIP_STUDY, **lineage, "membership_key_sha256": key_digest, "prefix": 27}
    require(exact(membership, (*member_header, "rows"))
            and census.json_bytes({name: membership[name] for name in member_header}) == census.json_bytes(member_header)
            and type(membership["rows"]) is list and len(membership["rows"]) == ARTICLE_COUNT,
            "the pointer tape does not belong to the authorized 48+48 reservation")
    seen_ids, seen_refs = set(), set()
    for index, row in enumerate(membership["rows"]):
        require(exact(row, ROW_FIELDS) and all(issuer.pin(row[name]) for name in
                                             ("case_hmac", "component_hmac", "geometry_sha256"))
                and row["case_hmac"] != row["component_hmac"] and row["case_hmac"] not in seen_ids
                and row["component_hmac"] not in seen_ids and row["band"] == graph.BANDS[index//48]
                and type(row["source_member"]) is str and row["source_member"] in counts
                and type(row["line_ordinal"]) is int and 1 <= row["line_ordinal"] <= counts[row["source_member"]],
                "invalid or duplicated opaque source pointer")
        ref = row["source_member"], row["line_ordinal"]
        require(ref not in seen_refs, "selected publisher pointer is repeated")
        seen_refs.add(ref)
        seen_ids.update((row["case_hmac"], row["component_hmac"]))
    return membership["rows"]


def replay_member(raw, row, key, render, protocol_sha256):
    publisher_id = graph.canonical_id(raw["example_id"]).encode("ascii")
    previous_id = hmac.digest(key, issuer.CASE_DOMAIN+publisher_id, "sha256").hex()
    require(hmac.compare_digest(previous_id, row["case_hmac"]), "publisher row does not replay its exact case handle")
    status, payload = render(raw)
    require(status == "eligible" and type(payload) is dict, "sealed candidate could not replay original geometry")
    descriptor = census.capture_geometry(payload, raw, row["source_member"], row["line_ordinal"])
    require(descriptor.band == row["band"] and hmac.compare_digest(descriptor.pitch, row["geometry_sha256"]),
            "candidate could not replay its exact original geometry commitment")
    sites = legacy.represented_span_geometry(payload)
    question = payload["geometry"]["question_first_prompt_token"]
    require(type(question) is int and 0 <= question <= payload["receiver"]
            and all(span[1] <= question for span in sites.values()), "native witness reaches the question")

    context = protocol_sha256.encode("ascii") + bytes.fromhex(previous_id)
    identifier = hmac.digest(key, ID_DOMAIN+context, "sha256").hex()
    view_roles = sorted(legacy.WORLDS, key=lambda view: hmac.digest(key, VIEW_DOMAIN+context+view.encode("ascii"), "sha256"))
    span_roles = sorted(sites, key=sites.__getitem__)
    common = {"id": identifier, "prompt_width": payload["prompt_width"]}
    blind_tokens = {**common, "views": [payload["views"][role] for role in view_roles]}
    blind_ranges = {**common, "receiver": payload["receiver"], "spans": [sites[role] for role in span_roles]}
    owner = {"id": identifier, "case_hmac": previous_id, "component_hmac": row["component_hmac"],
             "band": row["band"], "view_roles": view_roles, "span_roles": span_roles,
             "target": payload["target"], "target_sha256": payload["target_sha256"],
             "geometry_sha256": row["geometry_sha256"]}
    return blind_tokens, blind_ranges, owner


def materialize(rows, *, source_reader, render, key, lineage):
    require(type(rows) is list and len(rows) == ARTICLE_COUNT, "no partial prefix-27 materialization")
    wanted = defaultdict(list)
    for row in rows:
        wanted[row["source_member"]].append(row["line_ordinal"])
    originals = {}
    for name, ordinals in wanted.items():
        restored = source_reader(name, tuple(ordinals))
        require(type(restored) is dict and set(restored) == set(ordinals),
                "selected publisher rows did not reproduce their exact ordinals")
        originals.update({(name, i): raw for i, raw in restored.items()})
    tokens, ranges, owner = [], [], []
    for row in rows:
        key_ref = row["source_member"], row["line_ordinal"]
        token_row, range_row, owner_row = replay_member(originals.pop(key_ref), row, key, render, lineage["protocol_sha256"])
        tokens.append(token_row)
        ranges.append(range_row)
        owner.append(owner_row)
    require(not originals and len({row["id"] for row in tokens}) == ARTICLE_COUNT
            and Counter(row["band"] for row in owner) == COUNTS, "materialized role no longer has 96 distinct articles")
    wire = {"study": TOKEN_STUDY, **lineage, "rows": tokens}
    wire_digest = data_digest(wire)
    geometry_wire = {"study": RANGE_STUDY, **lineage, "wire_sha256": wire_digest, "rows": ranges}
    geometry_digest = data_digest(geometry_wire)
    orientation = {"study": OWNER_STUDY, **lineage, "wire_sha256": wire_digest,
                   "geometry_wire_sha256": geometry_digest, "rows": owner}
    safe = {
        "study": MATERIAL_STUDY, **lineage, "articles": ARTICLE_COUNT, "articles_by_width": COUNTS,
        "selected_publisher_members": len(wanted), "exact_geometry_commitments_replayed": ARTICLE_COUNT,
        "exact_represented_same_donor_triples": ARTICLE_COUNT,
        "wire_sha256": wire_digest, "geometry_wire_sha256": geometry_digest,
        "owner_orientation_sha256": data_digest(orientation),
        "raw_publisher_records_exported": False, "unselected_source_rows_rendered": False,
        "target_labels_in_worker_wire": False, "held_scores_opened": False, "model_run": False,
        "scoring_authorized": False,
    }
    return wire, geometry_wire, orientation, safe


def publish(out, wire, geometry_wire, orientation, safe):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out) and safe["scoring_authorized"] is False,
            "an unused source-only materialization directory is required")
    with TemporaryDirectory(prefix=".nq-prefix27-source-", dir=out.parent) as scratch:
        bundle = Path(scratch)/"materialized"
        bundle.mkdir(0o700)
        for name in ("owner", "worker"):
            (bundle/name).mkdir(0o700)
        for name, value, expected in (
            ("worker/token-wire.private.json", wire, safe["wire_sha256"]),
            ("worker/source-ranges.private.json", geometry_wire, safe["geometry_wire_sha256"]),
            ("owner/orientation.private.json", orientation, safe["owner_orientation_sha256"]),
        ):
            require(census.write_private(bundle/name, value) == expected, "protected source artifact changed before publication")
        digest = census.write_private(bundle/"materialization.safe.json", safe)
        require(not os.path.lexists(out), "protected source output appeared during publication")
        os.rename(bundle, out)
    return digest


def run(args):
    for path in (args.reservation_dir, args.old_shards, args.new_shards, args.out.parent):
        census.owner_directory(path)
    old_root, extension, reserved, out = (path.resolve() for path in
                                         (args.old_shards, args.new_shards, args.reservation_dir, args.out))
    require(old_root != extension and not os.path.lexists(args.out)
            and all(not out.is_relative_to(root) for root in (old_root, extension, reserved)),
            "materialization and immutable owner source roots must be distinct")
    census.pinned_bytes(args.protocol, args.protocol_sha256, check_only=True)
    registration = sealed_json(args.registration, args.registration_sha256, private=False)
    admit_registration(registration, protocol_sha256=args.protocol_sha256, reservation_sha256=args.reservation_sha256)
    for module, digest in ((legacy, LEGACY_PIN), (issuer, ISSUER_PIN), (prefix, issuer.OLD_PREFIX_IMPLEMENTATION),
                           *prefix.MODULES.values()):
        census.pinned_bytes(Path(module.__file__), digest, check_only=True)
    capacity = sealed_json(args.capacity_receipt, issuer.CAPACITY_PIN, private=False)
    registered, metadata = prefix.load_member_metadata(args.authority)
    counts = source_counts(capacity, registered, metadata)
    reservation = sealed_json(args.reservation_dir/"reservation.safe.json", args.reservation_sha256)
    membership = sealed_json(args.reservation_dir/"membership.private.json", registration["membership_sha256"])
    key = census.owner_key(args.membership_key)
    rows = admit_membership(reservation, membership, registration, key, counts, capacity["scope_limits"])
    codec = census.tokenizer_at(args.tokenizer_root)
    helpers = geometry.load_archived_helpers()
    package = {
        "protocol_sha256": args.protocol_sha256, "registration_sha256": args.registration_sha256,
        "reservation_sha256": args.reservation_sha256, "membership_sha256": registration["membership_sha256"],
        "source_registry_sha256": prefix.AUTHORITY, "source_capacity_sha256": issuer.CAPACITY_PIN,
        "role": MATERIAL_ROLE, "known_source_overlap_scope": issuer.SCOPE,
    }
    previous_members = {name for name, _, _ in registered[:24]}
    with ExitStack() as stack:
        def read(name, ordinals):
            root = args.old_shards if name in previous_members else args.new_shards
            member = parquet.open_train_shard(stack, root, name, metadata[name])
            info = os.fstat(member.source.fileno())
            require(info.st_uid == os.geteuid() and not info.st_mode & 0o077, "publisher file owner custody differs")
            return legacy.selected_parquet_rows(member, ordinals, counts[name])

        wire, ranges, orientation, safe = materialize(rows, source_reader=read,
                   render=lambda raw: geometry.render_candidate(raw, codec, helpers), key=key, lineage=package)
    safe.update(materializer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                original_role_issuer_sha256=ISSUER_PIN, reused_selected_reader_sha256=LEGACY_PIN,
                tokenizer_sha256=census.TOKENIZER_PIN, tokenizer_config_sha256=census.TOKENIZER_CONFIG_PIN,
                scope_limits=capacity["scope_limits"], prior_component_closure_reused_from_authenticated_reservation=True)
    return publish(args.out, wire, ranges, orientation, safe)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "registration", "reservation-dir", "capacity-receipt", "authority", "old-shards",
                 "new-shards", "membership-key", "tokenizer-root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("protocol-sha256", "registration-sha256", "reservation-sha256"):
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    try:
        digest = run(args)
    except (OSError, ValueError, IndexError, TypeError, KeyError, UnicodeError) as error:
        raise SystemExit(f"Prefix-27 source materialization stopped before release ({type(error).__name__}).") from None
    print(digest, "materialization.safe.json")


if __name__ == "__main__":
    main()
