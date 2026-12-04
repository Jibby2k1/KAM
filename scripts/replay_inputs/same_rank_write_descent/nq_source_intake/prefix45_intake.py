"""Source-only eligibility and sealed source pointers for a fixed 45-member NQ prefix."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import acquire_members as acquired
import prefix27_role_issuer as prior


prefix, census, graph, parquet = prior.prefix, prior.census, prior.graph, prior.parquet
require = prior.require
PROTOCOL = "f6b3ee9859d8fafa1c7473300caa60638cde7425fd68a4d1bc804eff7646b974"
PRIOR_PROTOCOL = "689277e64f06b603eaa96fd6f931324fca84bf9f47116c6622d8ae52c4ca94ca"
PRIOR_ISSUER = "51677ad600875e531be1ad71ebf67f1cb0408169b9409df2008b910169758e5b"
ACQUIRE_IMPL = "313ed7f5cd32ebd90d725fa1327a75c1c6c86a570eedc906ff12fec333e905d7"
STUDY = "kam-nq-publisher-train-prefix45-write-learning-source-v1"
POINTER_STUDY = "kam-nq-publisher-train-prefix45-write-learning-pointers-v1"
PRIOR_ROLE = "prefix27_unscored_confirmation"
KEY_DOMAIN = b"kam:nq:write-learning-intake:v1:membership-key:"
CASE_DOMAIN = b"kam:nq:write-learning-intake:v1:case:"
COMPONENT_DOMAIN = b"kam:nq:write-learning-intake:v1:component-id:"
PRIORITY_DOMAIN = "kam:nq:write-learning-intake:v1:component:"
ROLE_COUNTS = {"basis": 8, "optimizer": 16, "development": 8}
MINIMUM = sum(ROLE_COUNTS.values())
FLAGS = dict.fromkeys(("worker_tokens_materialized", "answer_labels_issued", "model_run",
                      "held_scores_opened", "scoring_authorized"), False)


def strict_json(payload):
    value = census.decode_json(payload)
    require(census.json_bytes(value) == payload, "a source authority was not canonical JSON")
    return value


def admit_predecessor(capacity, receipt, membership, membership_sha256, key_old, key, *, scope_limits):
    """Bind the actual sealed prefix27 reservation before reading any publisher record."""
    require(type(key) is type(key_old) is bytes and len(key) == len(key_old) == 32
            and not hmac.compare_digest(key, key_old), "prefix27 and original HMAC keys must be distinct")
    lineage = {
        "role_protocol_sha256": PRIOR_PROTOCOL, "prefix27_capacity_sha256": prior.CAPACITY_PIN,
        "publisher_registry_sha256": prefix.AUTHORITY, "history_ledger_sha256": prefix.LEDGER,
        "prior_membership_seal_sha256": prefix.OLD_SEAL, "role": prior.ROLE, "overlap_scope": prior.SCOPE,
        "membership_key_sha256": sha256(prior.KEY_DOMAIN + key).hexdigest(),
    }
    expected_counts = dict.fromkeys(graph.BANDS, prior.REQUIRED_PER_BAND)
    committed_capacity = capacity["prefix27"]["known_scope_independent_candidates_by_width"]
    expected = {"study": prior.STUDY, **lineage, "prefix": 27, "minimum_by_width": expected_counts,
                "source_capacity_by_width": committed_capacity, "sealed_by_width": expected_counts,
                "remaining_by_width": {band: committed_capacity[band] - expected_counts[band]
                                       for band in graph.BANDS},
                "source_capacity_passed": True, "capacity_replayed_exactly": True,
                "previous_memberships_replayed_exactly": True, "membership_issued": True,
                "complete_original_capacity_receipt_reproduced": True, "scope_limits": scope_limits,
                "role_issuer_sha256": PRIOR_ISSUER, "capacity_implementation_sha256": prior.OLD_PREFIX_IMPLEMENTATION,
                "predecessor_reserved_components": capacity["predecessor_expanded_distinct_components"],
                "membership_sha256": membership_sha256, **FLAGS}
    require(census.json_bytes(receipt) == census.json_bytes(expected)
            and capacity["scope_limits"] == scope_limits, "completed prefix27 reservation lineage or scope differs")
    require(prior.pin(membership_sha256) and prefix.canon_digest(membership) == membership_sha256,
            "prefix27 protected pointer bytes differ")
    header = {"study": prior.MEMBERSHIP_STUDY, **lineage, "prefix": 27}
    require(type(membership) is dict and set(membership) == {*header, "rows"}
            and census.json_bytes({k: membership[k] for k in header}) == census.json_bytes(header)
            and type(membership["rows"]) is list and len(membership["rows"]) == sum(expected_counts.values()),
            "independent prefix27 protected role has unexpected header or size")
    return membership["rows"]


def active_refs(components):
    return {row.ref for component in components if not component.roles for row in component.members}


def compare_projection(summary, names, components, first_pass):
    stats,_ = graph.provisional_counts(components, {})
    geometry_independent = ("candidate_rows", "candidate_components", "blocked_components",
                            "blocked_components_by_known_role")
    require(summary["prefix"] == len(names) and summary["shards"] == names
            and set(summary["by_shard"]) == set(names)
            and all(summary[name] == stats[name] for name in geometry_independent)
            and all(all(summary["by_shard"][name][field] == value
                        for field,value in first_pass[name].items()) for name in names),
            "reconstructed publisher identity graph differs from predecessor source receipt")
    require(len(active_refs(components)) == sum(summary["geometry_decisions"].values()),
            "predecessor source eligibility denominator changed")


def resolve_prefix27(components, membership, key, first_pass):
    sources = prefix.keys_by_ref(components)
    fields = {"case_hmac", "component_hmac", "band", "source_member", "line_ordinal", "geometry_sha256"}
    require(len(membership) == len(graph.BANDS)*prior.REQUIRED_PER_BAND, "prefix27 requires 96 protected pointers")
    protected, hashes, seen_components, order = [], set(), set(), defaultdict(list)
    for index, item in enumerate(membership):
        require(type(item) is dict and set(item) == fields
                and all(prior.pin(item[name]) for name in ("case_hmac", "component_hmac", "geometry_sha256"))
                and item["band"] == graph.BANDS[index//prior.REQUIRED_PER_BAND]
                and type(item["source_member"]) is str and item["source_member"] in first_pass
                and type(item["line_ordinal"]) is int
                and 0 < item["line_ordinal"] <= first_pass[item["source_member"]]["rows_first_pass"],
                "prefix27 protected pointer coordinates or width order differ")
        ref = census.source_reference(item["source_member"], item["line_ordinal"])
        require(ref in sources, "prefix27 prior source pointer is absent after identity replay")
        row, component = sources[ref]
        root = component.minimum_publisher_id
        opaque_case = hmac.digest(key, prior.CASE_DOMAIN + row.publisher_id.encode("ascii"), "sha256").hex()
        opaque_component = hmac.digest(key, prior.COMP_DOMAIN + root.encode("ascii"), "sha256").hex()
        require(hmac.compare_digest(opaque_case, item["case_hmac"])
                and hmac.compare_digest(opaque_component, item["component_hmac"])
                and opaque_case != opaque_component and not hashes.intersection((opaque_case, opaque_component))
                and root not in seen_components and not component.roles,
                "prefix27 prior pointer failed key or disjoint-component replay")
        hashes.update((opaque_case, opaque_component))
        seen_components.add(root)
        order[item["band"]].append((graph.digest(prior.RANK_DOMAIN + root), int(root), ref))
        protected.append(ref)
    require(all(lane == sorted(lane) for lane in order.values()), "prefix27 old priority order drifted")
    return tuple(protected)


def reservations_for(components, refs, role):
    lookup = prefix.keys_by_ref(components)
    return tuple(graph.Reservation(role, frozenset(key for row in lookup[ref][1].members for key in row.keys))
                 for ref in refs)


def bridge_counts(older, expanded, refs_by_role, past_names):
    """Compare immutable prefix27 roots, not pair scores or new representative ranks."""
    older_lookup, expanded_lookup = (prefix.keys_by_ref(components) for components in (older, expanded))
    old_roots, by_final = defaultdict(set), defaultdict(set)
    final_roots, final_roles = defaultdict(set), defaultdict(set)
    for role, refs in refs_by_role.items():
        for ref in refs:
            previous = older_lookup[ref][1]
            final = expanded_lookup[ref][1]
            require(role in final.roles and (role in previous.roles or role == PRIOR_ROLE),
                    "a protected source role escaped its transitive reservation")
            source_root, new_root = previous.minimum_publisher_id, final.minimum_publisher_id
            old_roots[role].add(source_root)
            final_roots[role].add(new_root)
            by_final[new_root].add(source_root)
            final_roles[new_root].add(role)
    merged = {root for root, left in by_final.items() if len(left) > 1}
    require(all(any(row.ref.rsplit(":", 1)[0] not in past_names for row in component.members)
                for component in expanded if component.minimum_publisher_id in merged),
            "an apparent new bridge omitted every appended shard")
    return {"old_independent_reserved_components": len(set().union(*old_roots.values())),
            "expanded_distinct_reserved_components": len(by_final),
            "expanded_components_merging_any_independent_reserved_pair": len(merged),
            "merged_prior_component_pairs": sum(len(x)*(len(x)-1)//2 for x in by_final.values()),
            "expanded_components_merging_independent_prefix27_confirmations":
                len({root for root in merged if len(by_final[root] & old_roots[PRIOR_ROLE]) > 1}),
            "expanded_components_merging_prefix27_confirmation_with_original_role":
                sum(PRIOR_ROLE in final_roles[root] and len(final_roles[root]) > 1 for root in merged),
            "by_role": {role: {"prefix27_components": len(old_roots[role]),
                              "prefix45_components": len(final_roots[role])} for role in refs_by_role}}


def new_intake(shards, first_pass, expanded, render):
    by_ref = prefix.keys_by_ref(expanded)
    appended_names = {shard.name for shard in shards}
    allowed = {ref for ref in active_refs(expanded) if ref.rsplit(":", 1)[0] in appended_names}
    scans, decisions, examined, qualified = Counter(), Counter(), set(), {}
    for shard in shards:
        for ordinal, raw in shard.rows():
            scans[shard.name] += 1
            ref = census.source_reference(shard.name, ordinal)
            require(ref in by_ref and by_ref[ref][0].publisher_id == graph.canonical_id(raw["example_id"]),
                    "second-pass publisher identity differs")
            if ref in allowed:
                status, payload = render(raw)
                require(ref not in examined and status in prefix.geometry.REASONS
                        and (status == "eligible") == (payload is not None), "renderer role or source replay differs")
                examined.add(ref)
                decisions[status] += 1
                if payload is not None:
                    qualified[ref] = census.capture_geometry(payload, raw, shard.name, ordinal)
                del payload
        require(scans[shard.name] == first_pass[shard.name]["rows_first_pass"],
                "appended shard row count changed in geometry replay")
    require(examined == allowed, "some unreserved appended rows escaped the registered renderer")
    ranked = {band: [] for band in graph.BANDS}
    spanning_bands = 0
    for comp in expanded:
        candidates = [row for row in comp.members if row.ref in qualified]
        if not candidates:
            continue
        require(not comp.roles, "a new candidate touched a reserved component")
        spanning_bands += len({qualified[row.ref].band for row in candidates}) > 1
        picked = min(candidates, key=lambda row: (graph.digest(graph.ROW_DOMAIN + row.publisher_id),
                                                  int(row.publisher_id), row.ref))
        root = comp.minimum_publisher_id
        ranked[qualified[picked.ref].band].append((graph.digest(PRIORITY_DOMAIN + root), int(root), picked.ref))
    return {band: [by_ref[ref][1].minimum_publisher_id for _,_,ref in sorted(choices)]
            for band,choices in ranked.items()}, {
                ref: qualified[ref] for choices in ranked.values() for _,_,ref in choices
            }, {root: ref for choices in ranked.values() for _,root,ref in choices}, {
                "new_rank_source_rows": sum(scans.values()), "new_rank_rows_rendered": len(examined),
                "new_rank_rows_skipped_reserved": sum(scans.values()) - len(examined),
                "geometry_decisions": dict(sorted(decisions.items())),
                "eligible_rows_before_global_representative_choice": len(qualified),
                "eligible_components_with_candidates_in_both_bands": int(spanning_bands),
            }


def make_roles(ranked, qualified, by_root, key, *, issue, lineage):
    counts = {band: len(ranked[band]) for band in graph.BANDS}
    admitted = all(count >= MINIMUM for count in counts.values())
    payloads = {}
    if admitted and issue:
        offset = 0
        seen = set()
        for role,count in ROLE_COUNTS.items():
            pointers = []
            for band in graph.BANDS:
                for root in ranked[band][offset:offset+count]:
                    item = qualified[by_root[int(root)]]
                    case = hmac.digest(key, CASE_DOMAIN + item.publisher_id.encode("ascii"), "sha256").hex()
                    component = hmac.digest(key, COMPONENT_DOMAIN + root.encode("ascii"), "sha256").hex()
                    require(case != component and not seen.intersection((case, component))
                            and item.band == band and prior.pin(item.pitch), "phase pointer overlaps or is malformed")
                    seen.update((case, component))
                    pointers.append({"case_hmac":case,"component_hmac":component,"band":band,"source_member":item.shard,
                                     "line_ordinal":item.ordinal,"geometry_sha256":item.pitch})
            require(len(pointers) == len(graph.BANDS)*count, "incomplete fixed source role")
            payloads[role] = {"study": POINTER_STUDY, **lineage, "prefix":45, "role":role, "rows":pointers}
            offset += count
    return payloads, {"eligible_components_by_width": counts,
                      "required_components_by_width": dict.fromkeys(graph.BANDS, MINIMUM),
                      "source_capacity_passed": admitted, "membership_issued": bool(payloads),
                      "sealed_by_role_and_width": {role: dict.fromkeys(graph.BANDS, count if payloads else 0)
                                                   for role,count in ROLE_COUNTS.items()},
                      "remaining_by_width": {band: count-(MINIMUM if payloads else 0) for band,count in counts.items()},
                      "membership_sha256_by_role": {role: prefix.canon_digest(value) for role,value in payloads.items()}}


def execute(shards, original, original_members, key24, key24_pin, known, capacity27, members27, key27, render):
    names = [entry.name for entry in shards]
    require(len(names) == len(set(names)) == 45, "only the fixed 45-member registry prefix is accepted")
    projected, first_pass = prefix.first_projection(shards)
    names24, names27 = names[:24], names[:27]
    rows24 = [row for name in names24 for row in projected[name]]
    graph24 = graph.build_components(rows24, known)
    compare_projection(original["prefixes"][-1], names24, graph24, first_pass)
    lineage24, refs24 = prefix.reserve_roles(graph24, original, original_members, key24, key24_pin)

    rows27 = [row for name in names27 for row in projected[name]]
    graph27 = graph.build_components(rows27, known + lineage24)
    compare_projection(capacity27["prefix27"], names27, graph27, first_pass)
    older = prefix.keys_by_ref(graph27)
    expected_roles = capacity27["predecessor_reservation_components_by_role"]
    for role, refs in refs24.items():
        marked = [older[ref][1] for ref in refs]
        require(all(prefix.HISTORY_ROLE_NAMES[role] in comp.roles for comp in marked)
                and expected_roles[role] == {"original_components":len(refs),
                    "expanded_components":len({comp.minimum_publisher_id for comp in marked})},
                "an original 24-member role no longer resolves as in the authenticated prefix27 result")
    prior_names = set(prefix.HISTORY_ROLE_NAMES.values())
    prior_components = [component for component in graph27 if component.roles & prior_names]
    require(len(prior_components) == capacity27["predecessor_expanded_distinct_components"]
            and sum(prior_names <= component.roles for component in prior_components) ==
            capacity27["expanded_components_bridging_both_prior_roles"]
            and sum(any(row.ref.rsplit(":",1)[0] in set(names[24:27]) for row in component.members)
                    for component in prior_components) ==
            capacity27["expanded_prior_role_components_touching_appended_members"],
            "prefix27 predecessor identity bridges do not reproduce")
    refs27 = resolve_prefix27(graph27, members27, key27, first_pass)
    lineage27 = reservations_for(graph27, refs27, PRIOR_ROLE)
    all_refs = {prefix.HISTORY_ROLE_NAMES[role]: refs for role, refs in refs24.items()} | {PRIOR_ROLE: refs27}
    rows_all = [row for name in names for row in projected[name]]
    graph45 = graph.build_components(rows_all, known + lineage24 + lineage27)
    require(active_refs(graph45).intersection(older) <= active_refs(graph27),
            "a prior reserved family became available after appending more members")
    bridges = bridge_counts(graph27, graph45, all_refs, set(names27))
    require(bridges["old_independent_reserved_components"]
                == capacity27["predecessor_expanded_distinct_components"] + len(refs27),
            "the original and prefix27 reserved families are not disjoint before expansion")
    ranked, qualified, roots, new_counts = new_intake(shards[27:], first_pass, graph45, render)
    counts,_ = graph.provisional_counts(graph45, {})
    audit = {"prefix45_total_rows": counts["candidate_rows"],
             "prefix45_total_components": counts["candidate_components"],
             "prefix45_reserved_components": counts["blocked_components"],
             "prefix45_reserved_components_by_known_role": counts["blocked_components_by_known_role"],
             "prefix27_role_pointers_resolved": len(refs27), "original_role_pointers_resolved": sum(map(len,refs24.values())),
             "all_45_graph_rows_projected_before_geometry": True, "predecessor_geometry_regenerated": False,
             "predecessor_graph_exact": True, "reserved_component_bridges": bridges, **new_counts}
    return ranked, qualified, roots, audit


def write_results(out, safe, payloads):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out), "unused owner-protected output is required")
    with TemporaryDirectory(prefix=".nq-prefix45-intake-", dir=out.parent) as scratch:
        stage = Path(scratch)/"sealed"
        stage.mkdir(mode=0o700)
        for role, payload in payloads.items():
            actual = census.write_private(stage/f"{role}.private.json", payload)
            require(actual == safe["membership_sha256_by_role"][role], "protected source pointer commitment changed")
        digest = census.write_private(stage/"source-intake.safe.json", safe)
        require(not os.path.lexists(out), "source intake output appeared during publication")
        os.rename(stage, out)
    return digest


def run(args):
    census.pinned_bytes(args.protocol, PROTOCOL, check_only=True)
    for module, pin in ((acquired, ACQUIRE_IMPL), (prior, PRIOR_ISSUER),
                        (prefix, prior.OLD_PREFIX_IMPLEMENTATION)):
        census.pinned_bytes(Path(module.__file__), pin, check_only=True)
    registered, metadata = prefix.load_member_metadata(args.authority)
    all_members = acquired.member_registry(args.authority)
    require(tuple((Path(r["path"]).name, r["bytes"], r["sha256"]) for r in all_members[:27]) == registered,
            "the two authenticated publisher snapshots differ in their common 27 members")
    roots = (args.old_shards, args.extension27_shards, args.extension45_shards)
    for directory in (*roots, args.reservation27_dir, args.out.parent):
        census.owner_directory(directory)
    require(len({directory.resolve() for directory in roots}) == 3 and not os.path.lexists(args.out),
            "source roots must stay distinct and output must be unused")
    original, old_members, key24, key24_pin, known = prefix.load_before_rows(args, registered, metadata)
    capacity27 = strict_json(census.pinned_bytes(args.capacity27, prior.CAPACITY_PIN))
    require(capacity27["study"] == prefix.STUDY and capacity27["prospect_sha256"] == prefix.PROSPECT
            and capacity27["old_key_commitment_sha256"] == key24_pin
            and capacity27["old_final_24_subtree_exact"] is True and capacity27["old_memberships_replayed_exact"] is True
            and capacity27["prefix24_replayed_subtree_sha256"] == prefix.canon_digest(original["prefixes"][-1])
            and capacity27["old_source_seal_sha256"] == prefix.OLD_SEAL
            and capacity27["prefix27"]["known_scope_independent_candidates_by_width"] == prior.EXPECTED_CAPACITY,
            "exact matched predecessor capacity receipt is absent")
    reservation = strict_json(census.pinned_bytes(args.reservation27_dir/"reservation.safe.json",
                                                  args.reservation27_sha256, private=True))
    membership = strict_json(census.pinned_bytes(args.reservation27_dir/"membership.private.json",
                                                args.membership27_sha256, private=True))
    key27 = census.owner_key(args.key27)
    members27 = admit_predecessor(capacity27, reservation, membership, args.membership27_sha256,
                                  key24, key27, scope_limits=original["scope_limits"])
    key = census.owner_key(args.intake_key)
    key_pin = sha256(KEY_DOMAIN + key).hexdigest()
    require(all(not hmac.compare_digest(key,k) for k in (key24,key27))
            and hmac.compare_digest(key_pin, args.intake_key_sha256),
            "independent intake key commitment or distinctness failed")
    tokenizer = census.tokenizer_at(args.tokenizer_root)
    helpers = prefix.geometry.load_archived_helpers()
    with ExitStack() as stack:
        shards = []
        for index, member in enumerate(all_members):
            name = Path(member["path"]).name
            base = roots[0] if index < 24 else roots[1] if index < 27 else roots[2]
            shard = parquet.open_train_shard(stack, base, name, member)
            info = os.fstat(shard.source.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and info.st_nlink == 1
                    and not info.st_mode & 0o077, "authenticated compressed source lost owner custody")
            shards.append(shard)
        results = execute(shards, original, old_members, key24, key24_pin, known, capacity27, members27, key27,
                          lambda raw: prefix.geometry.render_candidate(raw, tokenizer, helpers))

    lineage = {"protocol_sha256":PROTOCOL,"publisher_registry_sha256":prefix.AUTHORITY,
               "original_source_seal_sha256":prefix.OLD_SEAL,"prefix27_capacity_sha256":prior.CAPACITY_PIN,
               "prefix27_reservation_sha256":args.reservation27_sha256,"prefix27_membership_sha256":args.membership27_sha256,
               "history_ledger_sha256":prefix.LEDGER,"tokenizer_sha256":census.TOKENIZER_PIN,
               "tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN,"intake_key_sha256":key_pin,
               "expanded_source_roster_sha256":prefix.canon_digest(list(all_members)),
               "implementation_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    payloads, role_summary = make_roles(*results[:3], key, issue=args.seal_roles, lineage=lineage)
    safe = {"study": STUDY, **lineage, "prefix": 45, "new_member_first_rank": 28, "new_member_last_rank": 45,
            "compressed_bytes":acquired.TOTAL_BYTES,"new_member_compressed_bytes":acquired.NEW_BYTES,
            "scope_limits":original["scope_limits"],"overlap_scope":prior.SCOPE,
            "predecessor_held_membership_changed":False, "predecessor_geometry_authority":"authenticated_existing_exact_replay",
            "priority_domain":PRIORITY_DOMAIN, **FLAGS, **results[3], **role_summary}
    return write_results(args.out, safe, payloads)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("protocol","authority","old-shards","extension27-shards","extension45-shards","nq-manifests",
                 "extra-ledger","old-capacity","old-seal-dir","old-key","capacity27","reservation27-dir","key27",
                 "intake-key","tokenizer-root","out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("reservation27-sha256","membership27-sha256","intake-key-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--seal-roles",action="store_true")
    args = cli.parse_args()
    print(run(args), "source-intake.safe.json")


if __name__ == "__main__":
    main()
