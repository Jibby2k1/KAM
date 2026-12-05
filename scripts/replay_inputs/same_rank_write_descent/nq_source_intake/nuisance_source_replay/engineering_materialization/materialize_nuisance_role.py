"""Selectively reproduce one authorized nuisance role with separate owner labels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import hmac
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nuisance_source_replay as intake


previous = intake.source_membership
census,graph,parquet,prefix = intake.census,intake.graph,intake.parquet,intake.prefix
require,digest,pin = intake.require,intake.digest,intake.prior.pin
SOURCE_CODE = "c261991bb7393eb0d5c7f20be04b1905dd9c1f8c294932590f66f15476a1ff86"
FRESH_KEY_SHA = "211c6bcd4dabb694e18004b0c827d7594ed85ac99d3754ddcdccb123043fa801"
REGISTRATION = "kam-nq-nuisance-source-materialization-registration-v1"
STUDY = "kam-nq-nuisance-source-role-materialization-v1"
TOKENS = "kam-nq-nuisance-source-token-wire-v1"
RANGES = "kam-nq-nuisance-source-range-wire-v1"
ORIENTATION = "kam-nq-nuisance-source-owner-orientation-v1"
ROLE_COUNTS = {role:dict.fromkeys(graph.BANDS,count) for role,count in intake.COUNTS.items()}
LINEAGE = ("protocol_sha256","publisher_registry_sha256","prefix45_source_roster_sha256","prefix45_intake_sha256",
           "prefix45_intake_implementation_sha256","prefix27_reservation_sha256","prefix27_membership_sha256",
           "prior_original_seal_sha256","history_ledger_sha256","tokenizer_sha256","tokenizer_config_sha256",
           "fresh_key_sha256","implementation_sha256")
POINTER_FIELDS = {"case_hmac","component_hmac","band","source_member","line_ordinal","geometry_sha256"}
CASE_DOMAIN = b"kam:nq:write-nuisance-materialization:v1:case:"
VIEW_DOMAIN = b"kam:nq:write-nuisance-materialization:v1:views:"
CLOSURE = dict.fromkeys(("prior_basis_token_or_range_opened","independent_confirmation_rendered","prior_outcomes_opened",
                        "prior_workers_or_orientation_opened","independent_membership_changed",
                        "protected_groups_geometry_rendered","native_data_materialization_authorized"),False)


def admit_source(safe, expected_sha, registered, key):
    require(pin(expected_sha) and digest(safe)==expected_sha and type(key) is bytes and len(key)==32
            and len(registered)==len({row["path"] for row in registered})==45,
            "materialization needs an independently authenticated source and roster")
    discovered = sha256(intake.KEY_DOMAIN+key).hexdigest()
    expected = {"study":intake.STUDY,"protocol_sha256":intake.PROTOCOL,
                "implementation_sha256":SOURCE_CODE,"publisher_registry_sha256":prefix.AUTHORITY,
                "prefix45_source_roster_sha256":intake.CURRENT_SOURCE_ROSTER,"prefix45_intake_sha256":intake.SOURCE45,
                "prefix45_intake_implementation_sha256":previous.INTAKE_PIN,
                "prefix27_reservation_sha256":intake.RECORD27,"prefix27_membership_sha256":intake.POINTER27,
                "prior_original_seal_sha256":prefix.OLD_SEAL,"history_ledger_sha256":prefix.LEDGER,
                "tokenizer_sha256":census.TOKENIZER_PIN,"tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN,
                "fresh_key_sha256":FRESH_KEY_SHA,"prefix":45,"new_member_first_rank":28,"new_member_last_rank":45,
                "protected_explicit_components":272,"older_protected_explicit_components":208,
                "prefix27_confirmation_components_protected":96,"prefix45_current_components_protected":64,
                "explicit_component_partition_changed":False,"prefix24_prefix27_prefix45_replayed":True,
                "eligible_unused_components_by_width":intake.REMAINDER,"expected_unused_components_by_width":intake.REMAINDER,
                "exact_unused_capacity_replayed":True,"membership_issued":True,"sealed_counts_by_role_and_width":ROLE_COUNTS,
                "previous_basis_reference":intake.BASIS_REFERENCE,**intake.intake.FLAGS,**CLOSURE}
    require(previous.exact_replay({name:safe.get(name) for name in expected},expected)
            and hmac.compare_digest(discovered,safe["fresh_key_sha256"])
            and digest(list(registered))==safe["prefix45_source_roster_sha256"],
            "source scope, roles, key or exact publisher authority changed")
    pins=safe["memberships_sha256"]
    require(set(pins)==set(ROLE_COUNTS) and all(pin(x) for x in pins.values())
            and len(set(pins.values()))==len(ROLE_COUNTS),"the two prospectively fixed role pointers must be distinct")
    return {Path(row["path"]).name:row for row in registered[27:]}


def registration_for(safe, role, *, protocol_sha256, safe_sha256):
    require(role in ROLE_COUNTS and pin(protocol_sha256) and pin(safe_sha256)
            and protocol_sha256 not in (intake.PROTOCOL,intake.intake.PROTOCOL,intake.intake.PRIOR_PROTOCOL,prefix.PROSPECT),
            "a distinct materialization prospect is required for the explicitly named role")
    return {"study":REGISTRATION,"role":role,"protocol_sha256":protocol_sha256,"source_seal_sha256":safe_sha256,
            "source_roster_sha256":safe["prefix45_source_roster_sha256"],
            "source_implementation_sha256":safe["implementation_sha256"],
            "membership_sha256":safe["memberships_sha256"][role],"articles_by_width":ROLE_COUNTS[role],
            "worker_targets_authorized":False,"owner_orientation_only":True,
            "model_execution_authorized":False,"scoring_authorized":False}


def admit_role(payload,safe,role,appended):
    require(role in ROLE_COUNTS,"only one separately registered nuisance role may be opened")
    expected={"study":intake.ROLE_STUDY,**{name:safe[name] for name in LINEAGE},"role":role,"prefix":45}
    n=intake.COUNTS[role]
    require(type(payload) is dict and set(payload)==set(expected)|{"rows"}
            and previous.exact_replay({name:payload[name] for name in expected},expected)
            and digest(payload)==safe["memberships_sha256"][role]
            and type(payload["rows"]) is list and len(payload["rows"])==2*n,
            "opened pointer tape does not match the selected exact source role")
    seen,refs=set(),set()
    for i,row in enumerate(payload["rows"]):
        require(type(row) is dict and set(row)==POINTER_FIELDS and row["band"]==graph.BANDS[i//n]
                and type(row["source_member"]) is str and row["source_member"] in appended
                and type(row["line_ordinal"]) is int and row["line_ordinal"]>0
                and all(pin(row[name]) for name in ("case_hmac","component_hmac","geometry_sha256")),
                "a selected source ordinal is outside appended fresh scope or ordered width bands")
        ident={row["case_hmac"],row["component_hmac"]}
        address=(row["source_member"],row["line_ordinal"])
        require(len(ident)==2 and not seen.intersection(ident) and address not in refs,
                "fresh materialization role repeats a protected case, component or source ordinal")
        seen.update(ident)
        refs.add(address)
    return tuple(payload["rows"])


def replay(raw,pointer,key,lineage,render):
    source_id=graph.canonical_id(raw["example_id"])
    old_case=hmac.digest(key,intake.CASE_DOMAIN+source_id.encode("ascii"),"sha256").hex()
    require(hmac.compare_digest(old_case,pointer["case_hmac"]),"exact source case HMAC failed")
    state,payload=render(raw)
    require(state=="eligible" and type(payload) is dict,"sealed source case no longer qualifies")
    restored=census.capture_geometry(payload,raw,pointer["source_member"],pointer["line_ordinal"])
    require(restored.band==pointer["band"] and hmac.compare_digest(restored.pitch,pointer["geometry_sha256"]),
            "frozen native geometry, target commitment or band differs from selected source")
    banks=previous.legacy.represented_span_geometry(payload)
    width,receiver,target=(payload[name] for name in ("prompt_width","receiver","target"))
    q0=payload["geometry"]["question_first_prompt_token"]
    full_width=width+len(target)-1
    require(type(q0) is int and 0<=q0<=receiver and full_width<=8192
            and all(span[1]<=q0 for span in banks.values()),
            "teacher-forced native width or evidence/control ranges changed")
    identity=(bytes.fromhex(lineage["protocol_sha256"])+lineage["role"].encode("ascii")+b"\0"+bytes.fromhex(old_case))
    blinded=hmac.digest(key,CASE_DOMAIN+identity,"sha256").hex()
    worlds=sorted(previous.SHORT_NAMES,key=lambda view:hmac.digest(key,VIEW_DOMAIN+identity+view.encode("ascii"),"sha256"))
    spans={short:banks[native] for short,native in previous.BANKS.items()}
    span_order=sorted(spans,key=spans.__getitem__)
    common={"id":blinded,"width_band":pointer["band"],"prompt_width":width}
    return ({**common,"views":[payload["views"][previous.SHORT_NAMES[view]] for view in worlds]},
            {**common,"receiver":receiver,"spans":[spans[name] for name in span_order]},
            {**common,"view_roles":worlds,"span_roles":span_order,"target":target,"target_sha256":payload["target_sha256"]},
            full_width)


def materialize(pointers,*,source_reader,render,key,lineage):
    wanted,source_rows=defaultdict(list),{}
    role=lineage["role"]
    require(role in ROLE_COUNTS and len(pointers)==sum(ROLE_COUNTS[role].values()),
            "complete role only")
    for row in pointers:
        wanted[row["source_member"]].append(row["line_ordinal"])
    for member,ordinals in wanted.items():
        recovered=source_reader(member,tuple(ordinals))
        require(type(recovered) is dict and set(recovered)==set(ordinals),"source reader returned a different ordinal set")
        source_rows.update({(member,ordinal):raw for ordinal,raw in recovered.items()})
    wire={"study":TOKENS,**lineage,"rows":[]}
    ranges={"study":RANGES,**lineage,"rows":[]}
    orientation={"study":ORIENTATION,**lineage,"rows":[]}
    lengths=[]
    for pointer in pointers:
        address=(pointer["source_member"],pointer["line_ordinal"])
        token_row,range_row,owner,length=replay(source_rows.pop(address),pointer,key,lineage,render)
        wire["rows"].append(token_row)
        ranges["rows"].append(range_row)
        orientation["rows"].append(owner)
        lengths.append(length)
    require(not source_rows and len({row["id"] for row in wire["rows"]})==len(lengths)
            and Counter(row["width_band"] for row in wire["rows"])==ROLE_COUNTS[role],
            "complete sealed nuisance role or blinded identity shape changed")
    ranges["wire_sha256"]=digest(wire)
    orientation.update(wire_sha256=digest(wire),ranges_sha256=digest(ranges))
    files={"worker/tokens.private.json":wire,"worker/ranges.private.json":ranges,"owner/orientation.private.json":orientation}
    return files,{"study":STUDY,**lineage,"articles":len(lengths),"articles_by_width":ROLE_COUNTS[role],
                  "exact_source_case_and_geometry_replayed":len(lengths),"exact_native_donor_ranges_replayed":len(lengths),
                  "max_native_input_length":max(lengths),"native_input_limit":8192,"technical_violations":0,
                  "only_selected_role_pointer_file_opened":True,"all_opened_shard_ranks_inside_28_to_45":True,
                  "component_hmac_recomputed":False,"predecessor_source_or_membership_opened":False,
                  "previous_basis_data_opened":False,"prior_outcomes_opened":False,
                  "target_labels_in_worker_wire":False,"source_labels_owner_only":True,
                  "model_run":False,"scoring_authorized":False,
                  "artifacts_sha256":{name:digest(value) for name,value in files.items()}}


def write(out,files,safe):
    census.owner_directory(out.parent)
    require(not os.path.lexists(out) and set(files)==set(safe["artifacts_sha256"])
            and safe["source_labels_owner_only"] is True and safe["target_labels_in_worker_wire"] is False,
            "fresh complete owner-only output is required")
    with TemporaryDirectory(prefix=".nq-nuisance-materialize-",dir=out.parent) as scratch:
        pending=Path(scratch)/"materialized"
        pending.mkdir(mode=0o700)
        (pending/"worker").mkdir(mode=0o700)
        (pending/"owner").mkdir(mode=0o700)
        for name,value in files.items():
            require(census.write_private(pending/name,value)==safe["artifacts_sha256"][name],
                    "exact source tape changed before release")
        pin=census.write_private(pending/"materialization.safe.json",safe)
        require(not os.path.lexists(out),"materialization output appeared during publication")
        os.rename(pending,out)
    return pin


def run(args):
    for directory in (args.source_dir,args.appended_shards,args.out.parent):
        census.owner_directory(directory)
    protected,shards,out=(path.resolve() for path in (args.source_dir,args.appended_shards,args.out))
    require(len({protected,shards,out})==3
            and not os.path.lexists(args.out) and all(not out.is_relative_to(root) for root in (protected,shards)),
            "a separately registered source materialization cannot alter its inputs")
    for module,expected in ((intake,SOURCE_CODE),(intake.intake,previous.INTAKE_PIN),
                            (intake.intake.acquired,intake.intake.ACQUIRE_IMPL),
                            (previous,intake.MATERIALIZER),(previous.legacy,previous.LEGACY_PIN),
                            (previous.custody,previous.CUSTODY_PIN),*prefix.MODULES.values()):
        census.pinned_bytes(Path(module.__file__),expected,check_only=True)
    census.pinned_bytes(args.protocol,args.protocol_sha256,check_only=True)
    registry=intake.intake.acquired.member_registry(args.authority)
    key=census.owner_key(args.fresh_key)
    safe=previous.custody.sealed_json(args.source_dir/"fresh-source.safe.json",args.source_seal_sha256)
    appended=admit_source(safe,args.source_seal_sha256,registry,key)
    registration=previous.custody.sealed_json(args.registration,args.registration_sha256,private=False)
    expected=registration_for(safe,args.role,protocol_sha256=args.protocol_sha256,safe_sha256=args.source_seal_sha256)
    require(previous.exact_replay(registration,expected),"separate protocol does not authorize this exact source role")
    selected=previous.custody.sealed_json(args.source_dir/f"{args.role}.private.json",registration["membership_sha256"])
    role=admit_role(selected,safe,args.role,appended)
    codec=census.tokenizer_at(args.tokenizer_root)
    helpers=prefix.geometry.load_archived_helpers()
    lineage={"role":args.role,"protocol_sha256":args.protocol_sha256,"registration_sha256":args.registration_sha256,
             "source_seal_sha256":args.source_seal_sha256,"source_roster_sha256":registration["source_roster_sha256"],
             "source_implementation_sha256":SOURCE_CODE,"membership_sha256":registration["membership_sha256"],
             "tokenizer_sha256":census.TOKENIZER_PIN,"tokenizer_config_sha256":census.TOKENIZER_CONFIG_PIN}
    with ExitStack() as stack:
        source=previous.selected_authenticated_reader(args.appended_shards,appended,stack)
        files,receipt=materialize(role,source_reader=source,key=key,lineage=lineage,
                                  render=lambda raw: prefix.geometry.render_candidate(raw,codec,helpers))
    receipt.update(materializer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   reused_selected_reader_sha256=intake.MATERIALIZER)
    return write(args.out,files,receipt)


def main():
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=tuple(ROLE_COUNTS),required=True)
    for name in ("protocol","registration","source-dir","authority","appended-shards","fresh-key","tokenizer-root","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name in ("protocol-sha256","registration-sha256","source-seal-sha256"):
        parser.add_argument(f"--{name}",required=True)
    args=parser.parse_args()
    try:
        result=run(args)
    except (OSError,ValueError,TypeError,IndexError,KeyError,UnicodeError) as error:
        raise SystemExit(f"Nuisance selective materialization stopped before release ({type(error).__name__}).") from None
    print(result,"materialization.safe.json")


if __name__=="__main__":
    main()
