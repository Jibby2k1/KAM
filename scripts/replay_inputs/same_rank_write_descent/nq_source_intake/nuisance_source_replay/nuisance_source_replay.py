"""Reissue only untouched prefix45 source families for a prospective nuisance test."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import materialize_learning_roles as source_membership


intake = source_membership.intake
prefix, census, graph, parquet, prior = intake.prefix, intake.census, intake.graph, intake.parquet, intake.prior
require, digest = intake.require, prefix.canon_digest
PROTOCOL = "2bb3bb89ce28aad0fc04d044897ae5c1ca1ea9177f9c088d26a29a98d450dccc"
STUDY = "kam-nq-prefix45-fresh-nuisance-source-v1"
ROLE_STUDY = "kam-nq-prefix45-fresh-nuisance-pointers-v1"
SOURCE45 = "4b3f8988af36859b261b313acd29c2d38066df5cf1f7799fdb783577daf4b129"
RECORD27 = "d3ef911f01228be64ce0c41b5dd554aef7b00e7f7730c673fbc3ab7c1fad83c0"
POINTER27 = "c41e098be7dd98b47e9459e840914adad74d12bf37b98444024d8090c684434a"
CURRENT_MATERIALIZATION = "5c024611f5c169157d93b3b5ea0fbc522e95d1c585a2a3b2d770e77d1e6c1d90"
CURRENT_SOURCE_ROSTER = "d8788b6c176f225842cb7f0ff43a527af1a78bc8ce28d510ffd944a3c159717d"
MATERIALIZER = "7d2411c668249db1a39a66b130186761049b32e92b0c918237243f4ce98e50bf"
BASIS_REFERENCE = {
    "materialization_sha256":CURRENT_MATERIALIZATION,
    "basis_pointers_sha256":"f26a533aec347cb73b4260db3d0e40bd06a661d478259e44e5d9b8252aff4289",
    "basis_tokens_sha256":"0fdde284f9b7e8286b1ca9dfbbc7cb0e8362d8b544574fd3bc8306e10792be46",
    "basis_ranges_sha256":"0269d698dbefbe3a102260b47aaf7d10d13348fc28d2d21a03cae8cd20472455",
    "cases_by_width":{"2k-4k":8,"4k-8k":8},
}
BEFORE = {"2k-4k":84,"4k-8k":86}
REMAINDER = {"2k-4k":52,"4k-8k":54}
COUNTS = {"engineering":4,"evaluation":12}
KEY_DOMAIN = b"kam:nq:write-nuisance-fresh:v1:membership-key:"
CASE_DOMAIN = b"kam:nq:write-nuisance-fresh:v1:case:"
COMPONENT_DOMAIN = b"kam:nq:write-nuisance-fresh:v1:component:"
NAMED_ROLES = {"basis":"prior_prefix45_basis", "optimizer":"prior_prefix45_optimizer",
               "development":"prior_prefix45_development"}


def check_basis_reference(material, prior_safe):
    expected = BASIS_REFERENCE
    require(material["study"] == "kam-nq-write-learning-role-materialization-v1"
            and material["source_seal_sha256"] == SOURCE45
            and material["source_roster_sha256"] == CURRENT_SOURCE_ROSTER
            and material["materializer_sha256"] == MATERIALIZER
            and material["materialized_by_role"]["basis"]["cases"] == 16
            and material["materialized_by_role"]["basis"]["sealed_by_width"] == expected["cases_by_width"]
            and prior_safe["membership_sha256_by_role"]["basis"] == expected["basis_pointers_sha256"]
            and material["artifact_sha256"]["basis/tokens.private.json"] == expected["basis_tokens_sha256"]
            and material["artifact_sha256"]["basis/ranges.private.json"] == expected["basis_ranges_sha256"]
            and material["model_run"] is material["scoring_authorized"] is False
            and material["predecessor_source_or_membership_opened"] is False,
            "prior source-only basis digest lineage differs")


def resolve_today(base_graph, pointers, key):
    """Pseudonyms are reversibly audited only by owner side using known source identity."""
    lookup = prefix.keys_by_ref(base_graph)
    refs, seen_roots, by_width = {}, set(), defaultdict(list)
    for role, rows in pointers.items():
        items = []
        for pointer in rows:
            address = census.source_reference(pointer["source_member"],pointer["line_ordinal"])
            require(address in lookup, "previously issued NQ pointer is missing after graph replay")
            row,component = lookup[address]
            root = component.minimum_publisher_id
            case_hmac = hmac.digest(key,intake.CASE_DOMAIN + row.publisher_id.encode("ascii"),"sha256").hex()
            comp_hmac = hmac.digest(key,intake.COMPONENT_DOMAIN + root.encode("ascii"),"sha256").hex()
            require(hmac.compare_digest(case_hmac,pointer["case_hmac"])
                    and hmac.compare_digest(comp_hmac,pointer["component_hmac"])
                    and root not in seen_roots and not component.roles,
                    "prior prefix45 pointer failed old case, component, or exclusion parity")
            seen_roots.add(root)
            items.append(address)
            by_width[pointer["band"]].append((graph.digest(intake.PRIORITY_DOMAIN+root),int(root)))
        refs[NAMED_ROLES[role]] = tuple(items)
    require(len(seen_roots)==64 and all(len(rows)==32 and rows==sorted(rows) for rows in by_width.values())
            and set(by_width)==set(graph.BANDS), "the original disjoint priority slices did not replay")
    return refs


def replay_graph(shards, original, old_bytes, key24, pin24, known, cap27, closed27, key27, old45, closed45, key45):
    require(len(shards)==45 and len({shard.name for shard in shards})==45,
            "the exact expanded source prefix is required")
    projection, first_pass = prefix.first_projection(shards)
    names = [shard.name for shard in shards]
    names24,names27 = names[:24],names[:27]
    rows = [row for name in names for row in projection[name]]
    rows27 = [row for name in names27 for row in projection[name]]
    rows24 = [row for name in names24 for row in projection[name]]

    graph24 = graph.build_components(rows24,known)
    intake.compare_projection(original["prefixes"][-1],names24,graph24,first_pass)
    keys24, refs24 = prefix.reserve_roles(graph24,original,old_bytes,key24,pin24)
    graph27 = graph.build_components(rows27,known+keys24)
    intake.compare_projection(cap27["prefix27"],names27,graph27,first_pass)
    refs27 = intake.resolve_prefix27(graph27,closed27,key27,first_pass)
    keys27 = intake.reservations_for(graph27,refs27,intake.PRIOR_ROLE)
    protected = {prefix.HISTORY_ROLE_NAMES[role]:refs for role,refs in refs24.items()}
    protected[intake.PRIOR_ROLE] = refs27
    earlier = known+keys24+keys27

    base_graph = graph.build_components(rows,earlier)
    graph_counts,_ = graph.provisional_counts(base_graph,{})
    check_map = {"prefix45_total_rows":"candidate_rows","prefix45_total_components":"candidate_components",
                 "prefix45_reserved_components":"blocked_components",
                 "prefix45_reserved_components_by_known_role":"blocked_components_by_known_role"}
    reconnected = intake.bridge_counts(graph27,base_graph,protected,set(names27))
    require(all(old45[prior_name]==graph_counts[current_name] for prior_name,current_name in check_map.items())
            and old45["reserved_component_bridges"]==reconnected
            and reconnected["old_independent_reserved_components"] == 208
            and reconnected["expanded_distinct_reserved_components"] == 208
            and len(refs27)==96 and sum(map(len,refs24.values()))==112,
            "past 208 source components or their already authenticated graph changed")

    today = resolve_today(base_graph,closed45,key45)
    keys45 = tuple(item for role,refs in today.items() for item in intake.reservations_for(base_graph,refs,role))
    expanded = graph.build_components(rows,earlier+keys45)
    expanded_counts,_ = graph.provisional_counts(expanded,{})
    lookup = prefix.keys_by_ref(expanded)
    require(expanded_counts["candidate_rows"]==graph_counts["candidate_rows"]
            and expanded_counts["candidate_components"]==graph_counts["candidate_components"]
            and expanded_counts["blocked_components"]==graph_counts["blocked_components"]+64,
            "current role closure changed the immutable component partition")
    all_protected = protected | today
    protected_roots = {}
    for role,refs in all_protected.items():
        marked=[lookup[ref][1] for ref in refs]
        require(all(role in component.roles for component in marked),"a protected component escaped owner-side closure")
        protected_roots[role]={component.minimum_publisher_id for component in marked}
        require(len(protected_roots[role])==len(refs),"protected component identities collapsed unexpectedly")
    require(len(set().union(*protected_roots.values()))==272,"earlier and current protected roots overlap")
    aggregate = {"publisher_rows":graph_counts["candidate_rows"],"publisher_components":graph_counts["candidate_components"],
                 "protected_explicit_components":272,"older_protected_explicit_components":208,
                 "prefix27_confirmation_components_protected":len(refs27),
                 "prefix45_current_components_protected":64,"protected_components_by_role":{k:len(v) for k,v in protected_roots.items()},
                 "additional_known_history_and_old_role_blocked_components":graph_counts["blocked_components"],
                 "total_blocked_after_current_closure":expanded_counts["blocked_components"],
                 "prefix24_prefix27_prefix45_replayed":True,"explicit_component_partition_changed":False}
    return expanded,first_pass,aggregate


def form_roles(ranked, qualified, key, *, issue, lineage):
    require(type(key) is bytes and len(key)==32 and type(issue) is bool and set(ranked)==set(graph.BANDS),
            "an owner role key or the complete width restatement is missing")
    counts = {band:len(ranked[band]) for band in graph.BANDS}
    parity = counts==REMAINDER and all(n>=sum(COUNTS.values()) for n in counts.values())
    roles = {}
    if parity and issue:
        seen=set()
        offset=0
        for role,n in COUNTS.items():
            records=[]
            for band in graph.BANDS:
                for root in ranked[band][offset:offset+n]:
                    row = qualified[int(root)]
                    require(row.band==band and prior.pin(row.pitch),"candidate no longer reproduces its exact width")
                    case = hmac.digest(key,CASE_DOMAIN + row.publisher_id.encode("ascii"),"sha256").hex()
                    component = hmac.digest(key,COMPONENT_DOMAIN + root.encode("ascii"),"sha256").hex()
                    require(case != component and not seen.intersection((case,component)),
                            "new role pseudonyms unexpectedly share a component or source case")
                    seen.update((case,component))
                    records.append({"case_hmac":case,"component_hmac":component,"band":band,"source_member":row.shard,
                                    "line_ordinal":row.ordinal,"geometry_sha256":row.pitch})
            require(len(records)==2*n,"partial engineering or evaluation reservation is prohibited")
            roles[role]={"study":ROLE_STUDY,**lineage,"role":role,"prefix":45,"rows":records}
            offset+=n
    return roles,{"eligible_unused_components_by_width":counts,"expected_unused_components_by_width":REMAINDER,
                  "exact_unused_capacity_replayed":parity,"membership_issued":bool(roles),
                  "sealed_counts_by_role_and_width":{role:dict.fromkeys(graph.BANDS,n if roles else 0) for role,n in COUNTS.items()},
                  "memberships_sha256":{role:digest(value) for role,value in roles.items()}}


def publish(out, safe, members):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out) and set(members) == set(safe["memberships_sha256"]),
            "a fresh owner-only output directory is required")
    with TemporaryDirectory(prefix=".nq-nuisance-source-seal-",dir=out.parent) as scratch:
        stage=Path(scratch)/"sealed"
        stage.mkdir(mode=0o700)
        for role, rows in members.items():
            require(census.write_private(stage/f"{role}.private.json",rows)==safe["memberships_sha256"][role],
                    "new protected source pointer bytes changed")
        result=census.write_private(stage/"fresh-source.safe.json",safe)
        require(not os.path.lexists(out),"protected output appeared during publication")
        os.rename(stage,out)
    return result


def run(args):
    census.pinned_bytes(args.protocol,PROTOCOL,check_only=True)
    for module,pin in ((source_membership,MATERIALIZER),(intake,source_membership.INTAKE_PIN),
                       (intake.acquired,intake.ACQUIRE_IMPL),(prior,intake.PRIOR_ISSUER),
                       (prefix,prior.OLD_PREFIX_IMPLEMENTATION),
                       (source_membership.custody,source_membership.CUSTODY_PIN),*prefix.MODULES.values()):
        census.pinned_bytes(Path(module.__file__),pin,check_only=True)
    registered,metadata=prefix.load_member_metadata(args.authority)
    publisher=intake.acquired.member_registry(args.authority)
    require(tuple((Path(row["path"]).name,row["bytes"],row["sha256"]) for row in publisher[:27])==registered
            and digest(list(publisher))==CURRENT_SOURCE_ROSTER,"immutable publisher accession or new ranks changed")
    roots=(args.old_shards,args.extension27_shards,args.extension45_shards)
    for directory in (*roots,args.reservation27_dir,args.source45_dir,args.out.parent):
        census.owner_directory(directory)
    require(len({root.resolve() for root in roots})==3 and not os.path.lexists(args.out)
            and all(not args.out.resolve().is_relative_to(path.resolve())
                    for path in (*roots,args.reservation27_dir,args.source45_dir,args.old_seal_dir)),
            "intake source roots and new role destination must keep their independent custody")
    custody=source_membership.custody
    original,old_bytes,key24,pin24,known=prefix.load_before_rows(args,registered,metadata)
    cap27=custody.sealed_json(args.capacity27,prior.CAPACITY_PIN,private=False)
    require(cap27["study"]==prefix.STUDY and cap27["prospect_sha256"]==prefix.PROSPECT
            and cap27["old_key_commitment_sha256"]==pin24
            and cap27["old_final_24_subtree_exact"] is cap27["old_memberships_replayed_exact"] is True
            and cap27["prefix24_replayed_subtree_sha256"]==digest(original["prefixes"][-1])
            and cap27["old_source_seal_sha256"]==prefix.OLD_SEAL
            and cap27["prefix27"]["known_scope_independent_candidates_by_width"]==prior.EXPECTED_CAPACITY,
            "prior 24/27-member source capacity no longer binds its measured scopes")
    key27=census.owner_key(args.key27)
    safe27=custody.sealed_json(args.reservation27_dir/"reservation.safe.json",RECORD27)
    pointers27=custody.sealed_json(args.reservation27_dir/"membership.private.json",POINTER27)
    closed27=intake.admit_predecessor(cap27,safe27,pointers27,POINTER27,key24,key27,scope_limits=original["scope_limits"])
    key45=census.owner_key(args.key45)
    safe45=custody.sealed_json(args.source45_dir/"source-intake.safe.json",SOURCE45)
    appended=source_membership.admit_source(publisher,safe45,SOURCE45,key45)
    require(safe45["eligible_components_by_width"] == BEFORE and safe45["remaining_by_width"]==REMAINDER
            and safe45["prefix27_reservation_sha256"]==RECORD27 and safe45["prefix27_membership_sha256"]==POINTER27
            and safe45["scope_limits"]==original["scope_limits"],
            "exact prior capacity or previously closed scope differs")
    active_pointer_files={role:custody.sealed_json(args.source45_dir/f"{role}.private.json",pin)
                          for role,pin in safe45["membership_sha256_by_role"].items()}
    closed45=source_membership.admit_pointers(active_pointer_files,safe45,appended)
    check_basis_reference(custody.sealed_json(args.materialization_safe,CURRENT_MATERIALIZATION),safe45)
    key=census.owner_key(args.fresh_key)
    key_pin=sha256(KEY_DOMAIN+key).hexdigest()
    require(prior.pin(args.fresh_key_sha256) and hmac.compare_digest(key_pin,args.fresh_key_sha256)
            and all(not hmac.compare_digest(key,x) for x in (key24,key27,key45)),"fresh owner key must be independently committed")
    tokenizer=census.tokenizer_at(args.tokenizer_root)
    helpers=prefix.geometry.load_archived_helpers()

    with ExitStack() as stack:
        shards=[]
        for index, member in enumerate(publisher):
            name=Path(member["path"]).name
            root=roots[0] if index<24 else roots[1] if index<27 else roots[2]
            shard=parquet.open_train_shard(stack,root,name,member)
            info=os.fstat(shard.source.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_uid==os.geteuid() and info.st_nlink==1
                    and not info.st_mode & 0o077,"publisher member lost owner custody")
            shards.append(shard)
        expanded,first,graph_audit=replay_graph(shards,original,old_bytes,key24,pin24,known,cap27,closed27,key27,
                                                 safe45,closed45,key45)
        ranked,pickers,refs,amounts=intake.new_intake(shards[27:],first,expanded,
                                    lambda raw: prefix.geometry.render_candidate(raw,tokenizer,helpers))

    lineage={"protocol_sha256":PROTOCOL,"publisher_registry_sha256":prefix.AUTHORITY,"prefix45_source_roster_sha256":CURRENT_SOURCE_ROSTER,
             "prefix45_intake_sha256":SOURCE45,"prefix45_intake_implementation_sha256":source_membership.INTAKE_PIN,
             "prefix27_reservation_sha256":RECORD27,"prefix27_membership_sha256":POINTER27,
             "prior_original_seal_sha256":prefix.OLD_SEAL,"history_ledger_sha256":prefix.LEDGER,
             "tokenizer_sha256":census.TOKENIZER_PIN,"tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN,
             "fresh_key_sha256":key_pin,"implementation_sha256":sha256(Path(__file__).read_bytes()).hexdigest()}
    roles,quota=form_roles(ranked,{root:pickers[ref] for root,ref in refs.items()},key,issue=args.seal_roles,lineage=lineage)
    safe={"study":STUDY,**lineage,**graph_audit,**amounts,**quota,**intake.FLAGS,"prefix":45,
          "new_member_first_rank":28,"new_member_last_rank":45,"publisher_compressed_bytes":intake.acquired.TOTAL_BYTES,
          "previous_basis_reference":BASIS_REFERENCE,"prior_basis_token_or_range_opened":False,
          "independent_confirmation_rendered":False,"prior_outcomes_opened":False,
          "prior_workers_or_orientation_opened":False,"independent_membership_changed":False,
          "protected_groups_geometry_rendered":False,"native_data_materialization_authorized":False,
          "priority_domain":intake.PRIORITY_DOMAIN,"overlap_scope":prior.SCOPE,"scope_limits":original["scope_limits"]}
    return publish(args.out,safe,roles)


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    for name in ("protocol","authority","old-shards","extension27-shards","extension45-shards","nq-manifests","extra-ledger",
                 "old-capacity","old-seal-dir","old-key","capacity27","reservation27-dir","key27","source45-dir","key45",
                 "materialization-safe","fresh-key","tokenizer-root","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--fresh-key-sha256",required=True)
    parser.add_argument("--seal-roles",action="store_true")
    args=parser.parse_args()
    try:
        result=run(args)
    except (OSError,ValueError,TypeError,IndexError,KeyError,UnicodeError) as error:
        raise SystemExit(f"Fresh nuisance source replay stopped before release ({type(error).__name__}).") from None
    print(result,"fresh-source.safe.json")


if __name__=="__main__":
    main()
