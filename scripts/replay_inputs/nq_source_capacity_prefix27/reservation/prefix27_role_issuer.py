"""Replay fixed Natural Questions capacity and optionally seal one unscored 48+48 role."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import prefix27_capacity as prefix


STUDY = "kam-nq-publisher-train-prefix27-roster-v1"
MEMBERSHIP_STUDY = "kam-nq-publisher-train-prefix27-opaque-membership-v1"
ROLE = "prefix27_unscored_confirmation"
SCOPE = "authenticated_known_roles_only"
CAPACITY_PIN = "4fd99dab15ece1db7e4c44987913b63bf07d9cbb6a9f08e0f1c2a6ebf15cd47c"
OLD_PREFIX_IMPLEMENTATION = "3608a6b2e1364ac36e43eb797c84851d224d6cb42fac668fa795ac1b783be775"
REQUIRED_PER_BAND = 48
KEY_DOMAIN = b"kam:nq:publisher-train:prefix27-roster:v1:membership-key:"
CASE_DOMAIN = b"kam:nq:publisher-train:prefix27-roster:v1:case:"
COMP_DOMAIN = b"kam:nq:publisher-train:prefix27-roster:v1:component:"
RANK_DOMAIN = "kam:nq:publisher-train:prefix27-roster:v1:rank:"
census, graph, parquet, require = prefix.census, prefix.graph, prefix.parquet, prefix.require
EXPECTED_CAPACITY = dict(zip(graph.BANDS, (67, 96), strict=True))


@dataclass(frozen=True)
class Replay:
    aggregate: dict
    ranked: dict = field(repr=False)
    qualified: dict = field(repr=False)
    by_ref: dict = field(repr=False)


def digest(payload):
    return sha256(payload).hexdigest()


def pin(value):
    return type(value) is str and graph.DIGEST.fullmatch(value) is not None


def membership_key_secret(key, expected, previous_key):
    require(type(key) is type(previous_key) is bytes and len(key) == len(previous_key) == 32
            and pin(expected) and not hmac.compare_digest(key, previous_key)
            and hmac.compare_digest(digest(KEY_DOMAIN + key), expected),
            "new membership key must be distinct and independently committed")


def replay_with_inventory(shards, original, memberships, key, key_commitment, known, render):
    """Recompute the exact old window summaries and retain only the already-ranked source pointers."""
    require(len(shards) == 27 and len({shard.name for shard in shards}) == 27, "exactly 27 ordered source members")
    names = [shard.name for shard in shards]
    old_names = names[:24]
    require(original["prefixes"][-1]["shards"] == old_names, "the old 24-member prefix is not intact")
    projections, audits = prefix.first_projection(shards)
    rows_old = [row for name in old_names for row in projections[name]]
    all_rows = [row for name in names for row in projections[name]]
    old_components = graph.build_components(rows_old, known)
    old_reservations, previous = prefix.reserve_roles(old_components, original, memberships, key, key_commitment)
    expanded = graph.build_components(all_rows, known + old_reservations)
    old_candidate_refs = {row.ref for component in old_components if not component.roles for row in component.members}
    new_candidate_refs = {row.ref for component in expanded if not component.roles for row in component.members}
    require(new_candidate_refs.intersection(row.ref for row in rows_old) <= old_candidate_refs,
            "an originally blocked component became available")
    lookup = prefix.keys_by_ref(expanded)
    expected_refs = old_candidate_refs | new_candidate_refs
    rendered, scans = {}, Counter()
    for shard in shards:
        for ordinal, raw in shard.rows():
            scans[shard.name] += 1
            ref = census.source_reference(shard.name, ordinal)
            require(ref in lookup and lookup[ref][0].publisher_id == graph.canonical_id(raw["example_id"]),
                    "the projection and rendering source ordinals differ")
            if ref in expected_refs:
                status, payload = render(raw)
                require(status in prefix.geometry.REASONS and (status == "eligible") == (payload is not None)
                        and ref not in rendered, "the original source-only geometry contract differs")
                rendered[ref] = status, (census.capture_geometry(payload, raw, shard.name, ordinal)
                                         if payload is not None else None)
                del payload
    require(set(rendered) == expected_refs, "shared exact rendering did not cover all expected refs")
    old_result, old_ranked, old_subset = prefix.window_summary(
        old_names, old_components, old_candidate_refs, rendered, audits, scans, legacy=True)
    require(census.json_bytes(old_result) == census.json_bytes(original["prefixes"][-1]),
            "the final 24-member capacity subtree did not replay")
    prefix.verify_old_memberships(original, memberships, old_ranked, old_subset, key, key_commitment)
    capacity, ranks, new_subset = prefix.window_summary(
        names, expanded, new_candidate_refs, rendered, audits, scans, legacy=False)

    before_after = {}
    for role, refs in previous.items():
        marked = [lookup[ref][1] for ref in refs]
        require(all(prefix.HISTORY_ROLE_NAMES[role] in component.roles for component in marked),
                "the expanded graph lost an exact predecessor reservation")
        before_after[role] = {"original_components": len(refs),
                              "expanded_components": len({component.minimum_publisher_id for component in marked})}
    prior_labels = set(prefix.HISTORY_ROLE_NAMES.values())
    expanded_prior = [component for component in expanded if component.roles & prior_labels]
    appended = set(names[24:])
    measurements = {
        "prefix27": capacity, "prefix24_replayed_subtree_sha256": prefix.canon_digest(old_result),
        "geometry_rows_rendered_once_shared": len(rendered),
        "old24_geometry_rows": len(old_candidate_refs), "prefix27_geometry_rows": len(new_candidate_refs),
        "predecessor_reservation_components_by_role": before_after,
        "predecessor_expanded_distinct_components": len(expanded_prior),
        "expanded_components_bridging_both_prior_roles": sum(prior_labels <= comp.roles for comp in expanded_prior),
        "expanded_prior_role_components_touching_appended_members": sum(
            any(row.ref.rsplit(":", 1)[0] in appended for row in comp.members) for comp in expanded_prior),
    }
    representative_refs = {ref for refs in ranks.values() for ref in refs}
    return Replay(measurements, ranks, {ref: new_subset[ref][1] for ref in representative_refs},
                  {ref: lookup[ref] for ref in representative_refs})


def original_receipt(replay, original, metadata, key_commitment):
    """Reconstruct the complete canonical predecessor receipt, including its original code identity."""
    return replay.aggregate | {
        "study": prefix.STUDY, "prospect_sha256": prefix.PROSPECT, "old_capacity_sha256": prefix.OLD_CAPACITY,
        "old_source_seal_sha256": prefix.OLD_SEAL, "old_membership_sha256_by_role": prefix.MEMBERSHIPS,
        "old_key_commitment_sha256": key_commitment, "metadata_authority_sha256": prefix.AUTHORITY,
        "supplemental_history_sha256": prefix.LEDGER, "tokenizer_sha256": census.TOKENIZER_PIN,
        "tokenizer_config_sha256": census.TOKENIZER_CONFIG_PIN,
        "module_sha256": {key: expected for key, (_, expected) in prefix.MODULES.items()},
        "implementation_sha256": OLD_PREFIX_IMPLEMENTATION, "archived_helper_sha256": prefix.geometry.ARCHIVED_MODULES,
        "hf_revision": parquet.REVISION, "additional_train_metadata": [metadata[name] for name, _, _ in prefix.TAIL],
        "original_compressed_bytes": prefix.OLD_BYTES, "additional_compressed_bytes": prefix.ADD_BYTES,
        "total_compressed_bytes": prefix.PREFIX_BYTES, "original_compressed_byte_ceiling": prefix.BYTE_CAP,
        "authenticated_original_prefixes": [6, 12, 24], "independently_recomputed_original_prefixes": [24],
        "old_capacity_receipt_reissued": False, "old_final_24_subtree_exact": True,
        "old_memberships_replayed_exact": True, "overlap_scope": SCOPE, "scope_limits": original["scope_limits"],
        "history_coverage": original["additional_known_history"],
        "old_public_nq_manifest_role_names": sorted(original["historical_nq"]["roles"]),
        "new_role_issued": False, "worker_tokens_materialized": False, "model_run": False, "held_scores_opened": False,
    }


def verify_replay(reconstructed, canonical_bytes):
    require(type(canonical_bytes) is bytes and hmac.compare_digest(digest(canonical_bytes), CAPACITY_PIN)
            and hmac.compare_digest(census.json_bytes(reconstructed), canonical_bytes),
            "whole canonical prefix-27 capacity receipt did not reproduce")
    require(reconstructed["prefix27"]["known_scope_independent_candidates_by_width"] == EXPECTED_CAPACITY,
            "the original 67/96 capacity did not reproduce")


def rank_roster(replay):
    capacities = replay.aggregate["prefix27"]["known_scope_independent_candidates_by_width"]
    require(set(replay.ranked) == set(graph.BANDS)
            and set(replay.qualified) == set(replay.by_ref)
            and set(replay.qualified) == {ref for refs in replay.ranked.values() for ref in refs}
            and {band: len(replay.ranked[band]) for band in graph.BANDS} == capacities
            and sum(capacities.values()) == len(replay.qualified), "the fixed ranked inventory is incomplete")
    source_components, source_ids = set(), set()
    ranked = {}
    for band in graph.BANDS:
        bucket = []
        for ref in replay.ranked[band]:
            source, component = replay.by_ref[ref]
            row = replay.qualified[ref]
            root = component.minimum_publisher_id
            require(source.ref == ref == census.source_reference(row.shard, row.ordinal)
                    and source.publisher_id == row.publisher_id and row.band == band and pin(row.pitch)
                    and not component.roles and component.minimum_publisher_id == graph.canonical_id(root)
                    and source in component.members and root not in source_components
                    and source.publisher_id not in source_ids, "a representative crosses a band or reserved component")
            source_components.add(root)
            source_ids.add(source.publisher_id)
            bucket.append((graph.digest(RANK_DOMAIN + root), int(root), ref))
        ranked[band] = tuple(ref for _, _, ref in sorted(bucket))
    return ranked


def make_role(replay, key, key_commitment, protocol_pin, *, issue):
    require(type(key) is bytes and len(key) == 32 and pin(key_commitment) and pin(protocol_pin)
            and hmac.compare_digest(digest(KEY_DOMAIN+key), key_commitment) and type(issue) is bool,
            "role requires a prospectively committed key")
    ranked = rank_roster(replay)
    capacity = {band: len(refs) for band, refs in ranked.items()}
    minima = dict.fromkeys(graph.BANDS, REQUIRED_PER_BAND)
    passes = all(capacity[band] >= minima[band] for band in graph.BANDS)
    should_issue = issue and passes
    lineage = {"role_protocol_sha256": protocol_pin, "prefix27_capacity_sha256": CAPACITY_PIN,
               "publisher_registry_sha256": prefix.AUTHORITY, "history_ledger_sha256": prefix.LEDGER,
               "prior_membership_seal_sha256": prefix.OLD_SEAL, "membership_key_sha256": key_commitment,
               "role": ROLE, "overlap_scope": SCOPE}
    safe = {"study": STUDY, **lineage, "prefix": 27, "minimum_by_width": minima,
            "source_capacity_by_width": capacity, "source_capacity_passed": passes,
            "capacity_replayed_exactly": True, "previous_memberships_replayed_exactly": True,
            "sealed_by_width": minima if should_issue else dict.fromkeys(graph.BANDS, 0),
            "remaining_by_width": {band: capacity[band]-(minima[band] if should_issue else 0) for band in graph.BANDS},
            "membership_issued": should_issue, "worker_tokens_materialized": False, "answer_labels_issued": False,
            "model_run": False, "held_scores_opened": False, "scoring_authorized": False}
    if not should_issue:
        return safe, None

    members = []
    for band in graph.BANDS:
        for ref in ranked[band][:REQUIRED_PER_BAND]:
            item = replay.qualified[ref]
            source, component = replay.by_ref[ref]
            case = hmac.digest(key, CASE_DOMAIN + source.publisher_id.encode("ascii"), "sha256").hex()
            comp = hmac.digest(key, COMP_DOMAIN + component.minimum_publisher_id.encode("ascii"), "sha256").hex()
            members.append({"case_hmac": case, "component_hmac": comp, "band": band, "source_member": item.shard,
                            "line_ordinal": item.ordinal, "geometry_sha256": item.pitch})
    require(len(members) == 2*REQUIRED_PER_BAND
            and len({row[key] for row in members for key in ("case_hmac", "component_hmac")}) == 2*len(members),
            "the newly blinded case or component IDs collide")
    payload = {"study": MEMBERSHIP_STUDY, **lineage, "prefix": 27, "rows": members}
    safe["membership_sha256"] = digest(census.json_bytes(payload))
    return safe, payload


def write_outputs(out, safe, membership):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out) and safe["membership_issued"] is (membership is not None),
            "fresh owner output and the exact release scope are required")
    with TemporaryDirectory(prefix=".nq-prefix27-role-", dir=out.parent) as temp:
        next_dir = Path(temp)/"sealed"
        next_dir.mkdir(mode=0o700)
        receipt = census.write_private(next_dir/"reservation.safe.json", safe)
        if membership is not None:
            committed = census.write_private(next_dir/"membership.private.json", membership)
            require(committed == safe["membership_sha256"], "private roster changed its byte commitment")
        require(not os.path.lexists(out), "role output appeared during owner publication")
        os.rename(next_dir, out)
    return receipt


def run(args):
    census.pinned_bytes(args.role_protocol, args.role_protocol_sha256, check_only=True)
    census.pinned_bytes(args.capacity_protocol, prefix.PROSPECT, check_only=True)
    census.pinned_bytes(Path(prefix.__file__), OLD_PREFIX_IMPLEMENTATION, check_only=True)
    capacity_raw = census.pinned_bytes(args.capacity_receipt, CAPACITY_PIN)
    for path in (args.old_shards, args.new_shards, args.out.parent):
        census.owner_directory(path)
    require(args.old_shards.resolve() != args.new_shards.resolve() and not os.path.lexists(args.out),
            "fixed publisher roots and a fresh owner output are required")
    registered, metadata = prefix.load_member_metadata(args.authority)
    original, old_memberships, old_key, old_commitment, known = prefix.load_before_rows(args, registered, metadata)
    key = census.owner_key(args.role_key)
    membership_key_secret(key, args.role_key_sha256, old_key)
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = prefix.geometry.load_archived_helpers()
    with ExitStack() as stack:
        shards = []
        for index, (name, _, _) in enumerate(registered):
            root = args.old_shards if index < 24 else args.new_shards
            shard = parquet.open_train_shard(stack, root, name, metadata[name])
            info = os.fstat(shard.source.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                    "publisher member owner custody differs")
            shards.append(shard)
        replay = replay_with_inventory(shards, original, old_memberships, old_key, old_commitment, known,
                                       lambda row: prefix.geometry.render_candidate(row, tokenizer, helpers))
    original_replay = original_receipt(replay, original, metadata, old_commitment)
    verify_replay(original_replay, capacity_raw)
    safe, members = make_role(replay, key, args.role_key_sha256, args.role_protocol_sha256,
                              issue=args.seal_membership)
    safe.update(role_issuer_sha256=digest(Path(__file__).read_bytes()),
                capacity_implementation_sha256=OLD_PREFIX_IMPLEMENTATION,
                complete_original_capacity_receipt_reproduced=True, scope_limits=original_replay["scope_limits"],
                predecessor_reserved_components=replay.aggregate["predecessor_expanded_distinct_components"])
    return write_outputs(args.out, safe, members)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("role-protocol", "capacity-protocol", "capacity-receipt", "authority", "old-shards", "new-shards",
                 "nq-manifests", "extra-ledger", "old-capacity", "old-seal-dir", "old-key", "role-key",
                 "tokenizer-root", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    for name in ("role-protocol-sha256", "role-key-sha256"):
        cli.add_argument("--"+name, required=True)
    cli.add_argument("--seal-membership", action="store_true")
    args = cli.parse_args()
    try:
        receipt = run(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as failure:
        raise SystemExit(f"Prefix-27 roster stopped before release ({type(failure).__name__}).") from None
    print(receipt, "reservation.safe.json")


if __name__ == "__main__":
    main()
