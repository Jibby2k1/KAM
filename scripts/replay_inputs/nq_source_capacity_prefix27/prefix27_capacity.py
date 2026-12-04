"""Count a fixed Natural Questions 27-member prefix with exact prior-role exclusions."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat

import fresh_nq_geometry as geometry
import history_inventory as history
import nq_parquet_source as parquet
import run_source_census as census
import source_components as graph
import train_annotation as annotation


STUDY = "kam-nq-publisher-train-prefix27-known-scope-capacity-v1"
PROSPECT = "bf7bbab06c8d0a24ddcd00601988d4e6566b851407d628e54f7e95df72a134be"
OLD_PROTOCOL = "afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68"
AUTHORITY = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
OLD_CAPACITY = "46807215fad368efa05cb27ad4eb0ecfa25202a46ad53ab0dc5549619f56ad8f"
OLD_SEAL = "812816c563c8aa5073065ab31638759f6741886254c166584dc1f17f045e3261"
LEDGER = "15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b"
MEMBERSHIPS = {"engineering": "0023f59e3e9eab83dcd78997abb2da787ed4e7f8b3d228fd149fc615c5080c44",
               "confirmation": "ae216b42f0bd25453a2aa624d5ca258a004d0bd947d82bdfe9ba788ef5987045"}
PREVIOUS_COUNTS = {"engineering": 8, "confirmation": 48}
SOURCE_STUDY = "kam-nq-fresh-publisher-train-hf-parquet-source-v1"
HISTORY_ROLE_NAMES = {"engineering": "prior_train_engineering", "confirmation": "prior_train_confirmation"}
LINEAGE = ("protocol_sha256", "metadata_sha256", "history_ledger_sha256", "tokenizer_sha256",
           "tokenizer_config_sha256", "graph_sha256", "geometry_sha256", "annotation_sha256")
KEY_DOMAIN = b"kam-nq-fresh-source:v1:membership-key:"
CASE_DOMAIN = b"kam-nq-fresh-source:v1:case:"
OLD_BYTES, ADD_BYTES, PREFIX_BYTES, BYTE_CAP = 4_672_587_793, 587_689_544, 5_260_277_337, 5_274_645_444
TAIL = (
    ("train-00015-of-00287.parquet", 201_122_547, "dcc4cba8453bb5f76488d71cbc4e02ccf3bb4d9bc53d3a0ee7c377fc6598e4a0"),
    ("train-00006-of-00287.parquet", 194_645_414, "13bee3f8fef60800a3af412c5872458e9ae1f2f52a9a2602581085e1fb151674"),
    ("train-00037-of-00287.parquet", 191_921_583, "31f8abe213f1ed9d2b476828bd4dd4e8f7ab5447c0c63150ed63e56e747c6e5a"),
)
MODULES = {
    "base_driver_sha256": (census, "0b588a70c90f983014b13e17c053c9a52847ecb0f1f5ca3eb5f7e1f4c8c833f7"),
    "container_restoration_sha256": (parquet, "f956530c3c33df2aa064cad004f30efa72398ff17a208ee08742e616f69dbdee"),
    "graph_sha256": (graph, "6dc2d2f6927230ff716f0348a178605231ac5f0e38de68bc27b0de2e6816ac82"),
    "history_projector_sha256": (history, "5f996586ac478c7aabb86b181b2af0353fb54073550b1eb8d1637edac9d20665"),
    "geometry_sha256": (geometry, "95f79484f13584eb969b9de7312ddb839d927693b32047782594f404f8661fa3"),
    "annotation_sha256": (annotation, "814168755919447e43728316e6b733d1ec0d805d5849aebceee236b44f50531a"),
}
require = census.require


def canon_digest(value):
    return sha256(census.json_bytes(value)).hexdigest()


def load_member_metadata(path):
    require(parquet.AUTHORITY_SHA256 == AUTHORITY and parquet.PREFIX_PLAN == (6, 12, 24),
            "the immutable original archive authority changed")
    authority = census.decode_json(census.pinned_bytes(path, AUTHORITY))
    old, _ = parquet.validate_registry(authority)
    domain = authority["rank_domain"]
    sorted_members = sorted(authority["files"], key=lambda row: sha256(
        (domain + Path(row["path"]).name).encode("ascii")).digest())
    metadata = {Path(row["path"]).name: row for row in sorted_members[:27]}
    registered = tuple((name, row["bytes"], row["sha256"]) for name, row in metadata.items())
    require(len(registered) == 27 and registered[:24] == old and registered[24:] == TAIL
            and sum(x[1] for x in old) == OLD_BYTES and sum(x[1] for x in TAIL) == ADD_BYTES
            and OLD_BYTES + ADD_BYTES == PREFIX_BYTES <= BYTE_CAP
            and PREFIX_BYTES + sorted_members[27]["bytes"] > BYTE_CAP,
            "the fixed prefix contains unexpected official members or byte accounting")
    return registered, metadata


def load_before_rows(args, registered, metadata):
    prior_capacity_raw = census.pinned_bytes(args.old_capacity, OLD_CAPACITY)
    original = census.decode_json(prior_capacity_raw)
    modules = {key: census.module_hash(module) for key, (module, _) in MODULES.items()}
    require(all(modules[key] == expected == original[key] for key, (_, expected) in MODULES.items()),
            "loaded original parsing, source or qualification code escaped its archival authority")
    require(original["study"] == SOURCE_STUDY and original["protocol_sha256"] == OLD_PROTOCOL
            and original["metadata_sha256"] == AUTHORITY and original["history_ledger_sha256"] == LEDGER
            and original["hf_revision"] == parquet.REVISION and original["tokenizer_sha256"] == census.TOKENIZER_PIN
            and original["tokenizer_config_sha256"] == census.TOKENIZER_CONFIG_PIN
            and original["first_passing_prefix"] == 24 and original["registered_prefix_plan"] == [6, 12, 24]
            and original["status"] == "provisional_capacity_pass"
            and original["overlap_scope"] == "authenticated_known_roles_only"
            and original["scope_limits"] == list(census.BASELINE_LIMITS)
            and [row["prefix"] for row in original["prefixes"]] == [6, 12, 24]
            and [row["provisional_gate_passed"] for row in original["prefixes"]] == [False, False, True]
            and original["model_run"] is original["mechanism_or_score_used"] is original["worker_tokens_materialized"] is False
            and original["provisional_membership_sealed"] is False,
            "the old capacity receipt does not establish the original 24-member source baseline")
    require(original["source_metadata"] == [metadata[name] for name, _, _ in registered[:24]]
            and original["prefixes"][-1]["known_scope_independent_candidates_by_width"] == {"2k-4k": 110, "4k-8k": 139},
            "original capacity asset lost its committed member order or counts")
    census.owner_directory(args.old_seal_dir)
    seal_raw = census.pinned_bytes(args.old_seal_dir / "source-capacity.safe.json", OLD_SEAL, private=True)
    sealed = census.decode_json(seal_raw)
    reconstructed = dict(sealed)
    require(reconstructed.pop("provisional_membership_sealed") is True, "the exact old source seal is missing")
    key_digest = reconstructed.pop("membership_key_sha256")
    require(reconstructed.pop("membership_files_sha256") == MEMBERSHIPS, "older role commitment changed")
    reconstructed["provisional_membership_sealed"] = False
    require(census.json_bytes(reconstructed) == prior_capacity_raw,
            "old sealed source capacity does not project to the pinned unsealed result")
    key = census.owner_key(args.old_key)
    require(hmac.compare_digest(sha256(KEY_DOMAIN + key).hexdigest(), key_digest), "old role HMAC key failed its pin")
    role_bytes = {role: census.pinned_bytes(args.old_seal_dir / f"{role}.private.json", pin, private=True)
                  for role, pin in MEMBERSHIPS.items()}
    ledger = census.pinned_bytes(args.extra_ledger, LEDGER, private=True)
    known, _, nq_report = history.trusted_reservations(args.nq_manifests)
    named, coverage = census.parse_extra(census.decode_json(ledger))
    require(nq_report == original["historical_nq"] and coverage == original["additional_known_history"],
            "the named historical graph or its unresolved scopes differ from the original")
    return original, role_bytes, key, key_digest, known + tuple(named)


def keys_by_ref(components):
    return {item.ref: (item, component) for component in components for item in component.members}


def reserve_roles(components, source, role_bytes, key, key_digest):
    references = keys_by_ref(components)
    reserved, selected, seen_components, case_ids = [], {}, set(), set()
    require(set(role_bytes) == set(PREVIOUS_COUNTS), "both original source roles are required before closure")
    for role, count in PREVIOUS_COUNTS.items():
        body = census.decode_json(role_bytes[role])
        expected = {"study": census.MEMBERSHIP_STUDY, **{field: source[field] for field in LINEAGE}, "role": role,
                    "candidate_scope": "provisional_known_overlap_only", "first_passing_prefix": 24,
                    "membership_key_sha256": key_digest}
        require(set(body) == {*expected, "rows"} and all(body[key] == value for key, value in expected.items())
                and type(body["rows"]) is list and len(body["rows"]) == 2 * count,
                "a committed original role header or width count differs")
        selected[role] = []
        for i, row in enumerate(body["rows"]):
            require(type(row) is dict and set(row) == {"case_hmac", "band", "source_member", "line_ordinal",
                                                       "geometry_sha256"} and type(row["source_member"]) is str
                    and type(row["line_ordinal"]) is int and row["line_ordinal"] > 0
                    and row["band"] == graph.BANDS[i // count] and type(row["case_hmac"]) is str
                    and type(row["geometry_sha256"]) is str and graph.DIGEST.fullmatch(row["geometry_sha256"]),
                    "a committed source row lost its prescribed width/order/geometry")
            ref = census.source_reference(row["source_member"], row["line_ordinal"])
            require(ref in references, "a committed predecessor source row is missing in the old graph")
            source_row, comp = references[ref]
            address = hmac.digest(key, CASE_DOMAIN + source_row.publisher_id.encode("ascii"), "sha256").hex()
            require(hmac.compare_digest(address, row["case_hmac"]) and address not in case_ids
                    and comp.minimum_publisher_id not in seen_components and not comp.roles,
                    "a predecessor role failed HMAC or original independent-component replay")
            case_ids.add(address)
            seen_components.add(comp.minimum_publisher_id)
            selected[role].append(ref)
            reserved.append(graph.Reservation(HISTORY_ROLE_NAMES[role],
                                             frozenset(key for member in comp.members for key in member.keys)))
    return tuple(reserved), selected


def first_projection(shards):
    projected, audit = {}, {}
    for shard in shards:
        current, numbers = [], Counter()
        for ordinal, raw in shard.rows():
            row, counts = census.project(shard.name, ordinal, raw)
            current.append(row)
            numbers.update(counts)
            numbers["rows_first_pass"] += 1
        require(current and shard.name not in projected, "a verified publisher member is empty or repeated")
        projected[shard.name], audit[shard.name] = current, dict(numbers)
    return projected, audit


def window_summary(names, components, refs, rendered, projection_audit, scan_counts, *, legacy):
    decisions, counts_per_shard = Counter(), Counter()
    subset = {ref: rendered[ref] for ref in refs}
    qualified = {}
    for ref, (status, value) in subset.items():
        decisions[status] += 1
        counts_per_shard[ref.rsplit(":", 1)[0]] += 1
        if value is not None:
            qualified[ref] = value.band
    capacity, ranked = graph.provisional_counts(components, qualified)
    require(sum(scan_counts[name] for name in names) == capacity["candidate_rows"]
            and sum(decisions.values()) == len(refs)
            and all(scan_counts[name] == projection_audit[name]["rows_first_pass"] for name in names),
            "source graph and two-pass row denominators do not close")
    summary = {"prefix": len(names), "shards": names, **capacity,
               "by_shard": {name: {"rows_second_pass": scan_counts[name],
                                   "unreserved_rows_geometry_candidate": counts_per_shard[name], **projection_audit[name]}
                            for name in names},
               "geometry_decisions": dict(sorted(decisions.items()))}
    if legacy:
        summary["provisional_gate_passed"] = all(len(ranked[band]) >= 56 for band in graph.BANDS)
    return summary, ranked, subset


def verify_old_memberships(source, original_bytes, ranked, qualified, key, key_digest):
    same_commitment, replayed = census.sealed_roles(ranked, qualified, key)
    require(same_commitment == key_digest, "old HMAC scope did not reproduce after source qualification")
    for role, rows in replayed.items():
        value = {"study": census.MEMBERSHIP_STUDY, **{field: source[field] for field in LINEAGE}, "role": role, "rows": rows,
                 "first_passing_prefix": 24, "candidate_scope": "provisional_known_overlap_only",
                 "membership_key_sha256": key_digest}
        require(census.json_bytes(value) == original_bytes[role], "old membership geometry or ranking changed")


def execute(shards, original, role_bytes, key, key_digest, known, render):
    require(len(shards) == 27 and len({shard.name for shard in shards}) == 27, "exactly 27 distinct members are required")
    names = [shard.name for shard in shards]
    old_names = names[:24]
    require(original["prefixes"][-1]["shards"] == old_names, "the original 24 members are not the leading members")
    projections, first_audit = first_projection(shards)
    rows_old = [row for name in old_names for row in projections[name]]
    rows = [row for name in names for row in projections[name]]
    old_components = graph.build_components(rows_old, known)
    extra_reservations, old_selected = reserve_roles(old_components, original, role_bytes, key, key_digest)
    extended = graph.build_components(rows, known + extra_reservations)
    original_candidates = {row.ref for comp in old_components if not comp.roles for row in comp.members}
    extended_candidates = {row.ref for comp in extended if not comp.roles for row in comp.members}
    require(extended_candidates.intersection(row.ref for row in rows_old) <= original_candidates,
            "an original blocked component became unreserved in the expanded graph")
    new_lookup = keys_by_ref(extended)
    expected = original_candidates | extended_candidates
    rendered, scan_counts = {}, Counter()
    for shard in shards:
        for ordinal, raw in shard.rows():
            scan_counts[shard.name] += 1
            ref = census.source_reference(shard.name, ordinal)
            require(ref in new_lookup and new_lookup[ref][0].publisher_id == graph.canonical_id(raw["example_id"]),
                    "a two-pass source reference changed its publisher identity")
            if ref in expected:
                status, payload = render(raw)
                require(status in geometry.REASONS and (status == "eligible") == (payload is not None)
                        and ref not in rendered, "the exact published geometry renderer contract changed")
                rendered[ref] = status, (census.capture_geometry(payload, raw, shard.name, ordinal)
                                         if payload is not None else None)
    require(set(rendered) == expected, "shared geometry projection did not cover all required source rows")
    old_result, old_ranked, old_subset = window_summary(
        old_names, old_components, original_candidates, rendered, first_audit, scan_counts, legacy=True)
    require(census.json_bytes(old_result) == census.json_bytes(original["prefixes"][-1]),
            "the independently reconstructed final 24-member subtree differs from the original")
    verify_old_memberships(original, role_bytes, old_ranked, old_subset, key, key_digest)
    capacity, _, _ = window_summary(
        names, extended, extended_candidates, rendered, first_audit, scan_counts, legacy=False)
    predecessor_components = {}
    for role, refs in old_selected.items():
        marked = [new_lookup[ref][1] for ref in refs]
        require(all(HISTORY_ROLE_NAMES[role] in comp.roles for comp in marked),
                "a member's expanded component lost its predecessor reservation")
        predecessor_components[role] = {"original_components": len(refs),
                                        "expanded_components": len({comp.minimum_publisher_id for comp in marked})}
    prior_labels = set(HISTORY_ROLE_NAMES.values())
    prior_expanded = [comp for comp in extended if comp.roles & prior_labels]
    appended = set(names[24:])
    return {
        "prefix27": capacity, "prefix24_replayed_subtree_sha256": canon_digest(old_result),
        "geometry_rows_rendered_once_shared": len(rendered),
        "old24_geometry_rows": len(original_candidates),
        "prefix27_geometry_rows": len(extended_candidates),
        "predecessor_reservation_components_by_role": predecessor_components,
        "predecessor_expanded_distinct_components": len(prior_expanded),
        "expanded_components_bridging_both_prior_roles": sum(prior_labels <= comp.roles for comp in prior_expanded),
        "expanded_prior_role_components_touching_appended_members": sum(
            any(row.ref.rsplit(":", 1)[0] in appended for row in comp.members) for comp in prior_expanded),
    }


def run(args, registered, metadata):
    census.pinned_bytes(args.prospect, args.prospect_sha256, check_only=True)
    require(args.prospect_sha256 == PROSPECT, "only the fixed prefix-27 prospect is authorized")
    for path in (args.old_shards, args.new_shards, args.out.parent):
        census.owner_directory(path)
    require(args.old_shards.resolve() != args.new_shards.resolve() and not os.path.lexists(args.out),
            "the extension requires a separate source root and an unused output")
    original, role_bytes, key, key_digest, known = load_before_rows(args, registered, metadata)
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = geometry.load_archived_helpers()
    with ExitStack() as stack:
        shards = []
        for i, (name, _, _) in enumerate(registered):
            root = args.old_shards if i < 24 else args.new_shards
            shard = parquet.open_train_shard(stack, root, name, metadata[name])
            custody = os.fstat(shard.source.fileno())
            require(stat.S_ISREG(custody.st_mode) and custody.st_uid == os.geteuid() and not custody.st_mode & 0o077,
                    "verified publisher file owner custody differs")
            shards.append(shard)
        measured = execute(shards, original, role_bytes, key, key_digest, known,
                           lambda row: geometry.render_candidate(row, tokenizer, helpers))
    receipt = measured | {
        "study": STUDY, "prospect_sha256": PROSPECT, "old_capacity_sha256": OLD_CAPACITY, "old_source_seal_sha256": OLD_SEAL,
        "old_membership_sha256_by_role": MEMBERSHIPS, "old_key_commitment_sha256": key_digest,
        "metadata_authority_sha256": AUTHORITY, "supplemental_history_sha256": LEDGER,
        "tokenizer_sha256": census.TOKENIZER_PIN, "tokenizer_config_sha256": census.TOKENIZER_CONFIG_PIN,
        "module_sha256": {key: pin for key, (_, pin) in MODULES.items()},
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "archived_helper_sha256": geometry.ARCHIVED_MODULES, "hf_revision": parquet.REVISION,
        "additional_train_metadata": [metadata[name] for name, _, _ in TAIL],
        "original_compressed_bytes": OLD_BYTES, "additional_compressed_bytes": ADD_BYTES,
        "total_compressed_bytes": PREFIX_BYTES, "original_compressed_byte_ceiling": BYTE_CAP,
        "authenticated_original_prefixes": [6, 12, 24], "independently_recomputed_original_prefixes": [24],
        "old_capacity_receipt_reissued": False, "old_final_24_subtree_exact": True,
        "old_memberships_replayed_exact": True, "overlap_scope": "authenticated_known_roles_only",
        "scope_limits": original["scope_limits"], "history_coverage": original["additional_known_history"],
        "old_public_nq_manifest_role_names": sorted(original["historical_nq"]["roles"]),
        "new_role_issued": False, "worker_tokens_materialized": False, "model_run": False, "held_scores_opened": False,
    }
    return census.write_private(args.out, receipt)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--authority", type=Path, required=True)
    cli.add_argument("--list-next-members", action="store_true")
    for name in ("prospect", "old-shards", "new-shards", "nq-manifests", "extra-ledger", "old-capacity", "old-seal-dir",
                 "old-key", "tokenizer-root", "out"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--prospect-sha256")
    args = cli.parse_args()
    registered, metadata = load_member_metadata(args.authority)
    if args.list_next_members:
        require(all(value is None for key, value in vars(args).items() if key not in {"authority", "list_next_members"}),
                "metadata-only mode cannot receive any source paths")
        for name, size, pin in TAIL:
            print(f"{name}\t{size}\t{pin}\t{metadata[name]['path']}")
        return
    require(all(value is not None for key, value in vars(args).items() if key != "list_next_members"),
            "the complete source-only capacity authorities are required")
    print(run(args, registered, metadata), args.out.name)


if __name__ == "__main__":
    main()
