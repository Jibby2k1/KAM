#!/usr/bin/env python3
"""Capture- and role-family-separated Debian development replication."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import importlib.util
import inspect
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIRST = ROOT.parent / "debian_metadata_augmented_scout"
SOURCE = ROOT.parent / "debian_translation_en_feasibility"
LAST = ("20251129T000000Z", "20251206T000000Z")
CUTOFFS = [3, 4]
PRIVATE = ROOT / "restricted"
LOCK = ROOT / "run-lock.json"
PINS = {
    "metadata_scout.py":"7d67e11ec6afeec00493c03c2ef745871a66da988615a92efb9576bf652bd28d",
    "run-lock.json":"c859903268ef93a2f5d7db2efdcc3e500c1ec695705f5503f9635ef79add142a",
    "aggregate-receipt.json":"d0d7a60e3a69737601dde3968c5372094e05b6f49058c5c6099c8128ba5b0c4f",
}
SIDECAR_SHA = "9d3ae7746283a236e595de61a97d80feb4ccd945d64d34981e45de5c8b4a621c"


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    out=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def apis():
    for filename,expected in PINS.items():
        assert sha256((FIRST/filename).read_bytes()).hexdigest()==expected
    base=load("registered_metadata_runner",FIRST/"metadata_scout.py")
    dense,lex=base.dependencies()
    source=load("registered_body_source",SOURCE/"probe.py")
    assert lex.digest(SOURCE/"probe.py")==base.PINNED["source/probe.py"]
    return base,dense,lex,source


def replace_once(program, old, new):
    assert program.count(old)==1
    return program.replace(old,new)


def bind_source(source):
    program=inspect.getsource(source.manifest)
    program=replace_once(program,'plan["plan_time_groups"]["development"][:2]','plan["plan_time_groups"]["development"][-2:]')
    program=replace_once(program,'and len(days) == 2 and not set(days).intersection','and tuple(days) == LAST and not set(days).intersection')
    program=replace_once(program,'first two registered development','last two registered development')
    source.ROOT=ROOT
    source.LOCK=ROOT/"source-lock.json"
    source.LAST=LAST
    exec(compile(program,"last-pair-signed-manifest","exec"),vars(source))
    return source


def freeze(base,dense,lex,source,assets):
    assert not LOCK.exists() and not PRIVATE.exists()
    first=lex.read(FIRST/"run-lock.json")
    assert dense.verify_assets(lex,assets)==first["encoder"]
    assert lex.digest(assets/"assets.json")==first["encoder_assets_manifest_sha256"]
    source=bind_source(source)
    registry=source.manifest()
    assert registry["compressed_transfer_cap_bytes"]==16_000_000
    assert tuple(a["development_capture"] for a in registry["assets"])==LAST
    source.write(source.LOCK,registry)
    lex.write_new(LOCK,{
        "protocol":"kam-ld06-debian-metadata-late-pair-development-replication-v1",
        "source_lock_sha256":lex.digest(source.LOCK),"probe_script_sha256":lex.digest(Path(__file__)),
        "discovery_dependencies":PINS,"registered_development_sidecar_sha256":SIDECAR_SHA,
        "candidate_requested_captures":list(LAST),"original_e040_cutoff_ordinals":CUTOFFS,
        "scope":"Only last registered Sid development pair. Independent effective captures and retained target/sham coalesced role families disjoint from the discovery block. Descriptive one-block replication.",
        "role_filter":"Exclude a late case if either of its registered coalesced roles belongs to either role from any of the 193 original discovery-block cases. Strict witnesses are the preregistered globally role-disjoint sidecar members in the retained late cohort.",
        "source_cues":"Exact original Development Translation-en qualification and first eligible body candidate. Reuse all eligibility thresholds and keep the same cue on both late cutoff views.",
        "original_case_counts_check":{"discovery_registered_first":193,"late_synopsis_eligible":263},
        "encoder":first["encoder"],"encoder_assets_manifest_sha256":first["encoder_assets_manifest_sha256"],
        "profile_contract":first["profile_contract"],"fields":first["fields"],"excluded":first["excluded"],
        "runtime":first["runtime"],"arm_contract":first["arm_contract"],"timing":first["timing"],
        "measurements":"Within-method paired rescue/loss, both-date recall at 16/32/64/128 on all retained cases and strict registered witnesses, same date and candidate IDs per arm, zero learning or evaluation rows. Fixed primary hybrid @64.",
    })


def check(lex):
    lock=lex.read(LOCK)
    assert lock["source_lock_sha256"]==lex.digest(ROOT/"source-lock.json")
    assert lock["probe_script_sha256"]==lex.digest(Path(__file__))
    assert lock["discovery_dependencies"]==PINS
    return lock


def source_qualification(source):
    source=bind_source(source)
    program=inspect.getsource(source.qualify)
    program=replace_once(program,"assert len(admitted) == 168","assert len(admitted) == 263\n    observe_roster(first, admitted)")
    program=replace_once(program,"            lengths.append(len(alternate))\n","            lengths.append(len(alternate))\n            observe_alternate(case, alternate)\n")
    accepted, info, evidence = {},{},{}
    def observe_roster(rows,eligible):
        assert not info and rows and eligible
        info.update(first=set(rows),eligible=set(eligible))
    def observe_alternate(case,words):
        assert case not in accepted
        accepted[case]=words
    ctx=dict(vars(source),observe_roster=observe_roster,observe_alternate=observe_alternate)
    def collect(path,data):
        assert path.name=="source-aggregate.json" and not evidence
        evidence.update(data)
    ctx["write"]=collect
    exec(compile(program,"late-pair-body-qualification-with-observer","exec"),ctx)
    ctx["qualify"]()
    assert len(info["eligible"])==263
    assert len(accepted)==evidence["source_join_counts"].get("one_published_alternate_qualified",0)
    assert set(accepted)<=info["eligible"]<=info["first"]
    return accepted,info,evidence


def role_filter(lex,source,source_late,eligible):
    api=source.source_module()
    receipt_path=lex.SIDECAR/"aggregate-receipt.json"
    plan=lex.read(source.ARCHIVE/"plan.json")
    time=plan["plan_time_groups"]["development"]
    assert tuple(time[-2:])==LAST
    receipt=lex.read(receipt_path)
    assert lex.digest(receipt_path)==api.SIDECAR_SHA and receipt["registered_group_witness_sha256"]==api.WITNESS_SHA
    assert lex.digest(lex.REPLAY/"replay-verification.json")==api.SIDECAR_REPLAY_SHA
    assert lex.digest(lex.REPLAY/"fit-development/aggregate-receipt.json")==receipt["replayed_materialization_receipt_sha256"]
    side_path=lex.SIDECAR/"development-scorer-sidecar.jsonl.gz"
    pinned=receipt["phases"]["development"]
    assert lex.digest(side_path)==pinned["sidecar_sha256"]==SIDECAR_SHA
    early_effective={value["effective_capture"] for value in lex.read(SOURCE/"run-lock.json")["assets"]}
    late_effective={value["effective_capture"] for value in lex.read(ROOT/"source-lock.json")["assets"]}
    assert len(early_effective)==len(late_effective)==2 and not early_effective.intersection(late_effective)
    def block(dates):
        return sha256(api.canonical_json(("development",*dates))).hexdigest()
    early_block, late_block=block(time[:2]),block(time[-2:])
    groups,witness_union,strict,seen, early=set(),set(),set(),set(),set()
    late={}
    with gzip.open(side_path,"rb") as stream:
        for raw in stream:
            row=json.loads(raw)
            qid=row["case_id"]
            assert qid not in seen
            seen.add(qid)
            roles={row["target_group_id"],row["sham_group_id"]}
            if row["registered_role_disjoint_witness_member"]:
                assert len(roles)==2 and not roles.intersection(witness_union)
                witness_union.update(roles)
                strict.add(qid)
            if row["publication_block_id"]==early_block:
                early.add(qid)
                groups.update(roles)
            if row["publication_block_id"]==late_block:
                late[qid]=roles
    assert len(early)==193 and len(seen)==pinned["joined_case_count"]
    assert len(strict)==pinned["joined_role_family_disjoint_witness_count"]==140
    assert len(witness_union)==pinned["role_family_disjoint_witness_group_count"]
    assert set(late)==source_late
    excluded={qid for qid,roles in late.items() if roles.intersection(groups)}
    retained=eligible-excluded
    strict_retained=strict.intersection(retained)
    assert not set.union(set(),*(late[qid] for qid in retained)).intersection(groups)
    return retained,strict_retained,{
        "discovery_registered_cases":len(early),"discovery_either_role_family_count":len(groups),
        "late_registered_cases":len(late),"late_registered_excluded_sharing_any_family":len(excluded),
        "late_source_alternate_cases":len(eligible),"late_source_alternates_excluded_sharing_any_family":len(eligible&excluded),
        "late_retained_family_purged_cases":len(retained),
        "late_strict_registered_witness_before_source_filter":len(set(late)&strict),
        "late_strict_registered_witness_after_source_filter_before_family_purge":len(eligible&strict),
        "late_strict_registered_witness_after_both_filters":len(strict_retained),
        "late_retained_distinct_role_families":len(set.union(set(),*(late[qid] for qid in retained))),
        "shared_role_families_after_purge":0,
        "capture_endpoints_disjoint":True,
    }


def prepare(base,dense,lex,source):
    lock=check(lex)
    body,info,summary=source_qualification(source)
    retained,witness,cohort=role_filter(lex,source,info["first"],set(body))
    assert retained, "no source- and role-family-qualified replication cases"
    original=lex.preparation(lex.verified_lock())
    blind=lex.projection(original,"blind.json.gz")
    typed=lex.projection(original,"typed-input.json.gz")
    labels=lex.projection(original,"labels.json.gz")["cases"]
    urls=lex.read(ROOT/"source-lock.json")["assets"]
    source_api=source.source_module()
    lookup={request:(capture,words) for request,capture,words in blind["queries"]}
    final,augmented,previous_stats=[],[],[]
    for ordinal,handle in enumerate(CUTOFFS):
        old_bank=blind["banks"][handle]
        old_keys=typed["banks"][handle]
        assert old_bank["ordinal"]==old_keys["ordinal"]==handle
        pin=urls[ordinal]["existing_binary_package_index"]
        path=source.ARCHIVE/"indexes"/(pin["sha256"]+".xz")
        assert path.stat().st_size==pin["bytes"] and lex.digest(path)==pin["sha256"]
        new,counts=base.augment_bank(old_bank["profiles"],old_keys["keys"],path,source_api)
        final.append({"profiles":old_bank["profiles"],"ordinal":ordinal})
        augmented.append({"profiles":new,"ordinal":ordinal})
        previous_stats.append({"ordinal":handle+1,"candidates":len(new),"retained_fields":counts})
    requests,truth={},{}
    for qid in sorted(retained):
        record=labels[qid]
        assert [view["capture"] for view in record["pair"]]==CUTOFFS
        assert record["known_singleton"]
        pair=[]
        for offset,view in enumerate(record["pair"]):
            verbatim=view["verbatim"]
            body_id=sha256(("late-replication-body-v1:"+verbatim).encode("ascii")).hexdigest()
            assert body_id not in requests and verbatim not in requests
            capture,synopsis=lookup[verbatim]
            assert capture==CUTOFFS[offset] and tuple(synopsis)!=tuple(body[qid])
            requests[body_id]=[offset,body[qid]]
            requests[verbatim]=[offset,synopsis]
            pair.append({"capture":offset,"target":view["target"],"verbatim":verbatim,"body":body_id})
        truth[qid]={"pair":pair,"registered_role_disjoint_witness":qid in witness}
    assert len(requests)==4*len(truth)
    PRIVATE.mkdir(mode=0o700)
    hashes={name:lex.write_new(PRIVATE/name,value,compressed=True) for name,value in (
        ("banks.json.gz",final),("augmented-banks.json.gz",augmented),("blind-queries.json.gz",requests),("paired-labels.json.gz",truth))}
    lex.write_new(ROOT/"source-qualification.json",summary)
    lex.write_new(ROOT/"preparation-receipt.json",{"lock_sha256":lex.digest(LOCK),"source_qualification_sha256":lex.digest(ROOT/"source-qualification.json"),
        "role_family_filters":cohort,"private_projection_sha256":hashes,"augmented_candidate_bytes_sha256":hashes["augmented-banks.json.gz"],
        "aggregate_candidate_profiles":previous_stats,"original_opaque_ids_and_synopses_verified":True})


def prepare_reference_runner(base,lex):
    lock=check(lex)
    prep=lex.read(ROOT/"preparation-receipt.json")
    assert prep["lock_sha256"]==lex.digest(LOCK)
    assert prep["source_qualification_sha256"]==lex.digest(ROOT/"source-qualification.json")
    for name in ("banks.json.gz","blind-queries.json.gz","augmented-banks.json.gz"):
        assert lex.digest(PRIVATE/name)==prep["private_projection_sha256"][name]
    def bind(lexical):
        return dict(check(lexical),same_blind_sha256s={name:prep["private_projection_sha256"][name] for name in ("banks.json.gz","blind-queries.json.gz")})
    base.ROOT,base.PRIVATE,base.LOCK=ROOT,PRIVATE,LOCK
    base.N=prep["role_family_filters"]["late_retained_family_purged_cases"]
    base.check=bind
    return base


def metrics(dense,labels,records):
    result={}
    n=len(labels)
    if not n:
        return {"pairs":0,"metrics":{}}
    for lane in ("body","verbatim"):
        arms={arm:{str(k):{"synopsis":Counter(),"metadata":Counter(),"paired":Counter()} for k in dense.DEPTHS} for arm in dense.ARMS}
        for row in labels:
            pairs=row["pair"]
            views=[records[view[lane]] for view in pairs]
            assert all(record["capture"]==label["capture"] and record["exact"]==([label["target"]] if lane=="verbatim" else [])
                       for record,label in zip(views,pairs,strict=True))
            for arm in dense.ARMS:
                for depth,res in arms[arm].items():
                    hits={}
                    for interface in ("synopsis","metadata"):
                        selected=[]
                        for record,label in zip(views,pairs,strict=True):
                            ranked=record[interface][arm]
                            assert len(ranked)==len(set(ranked))==128
                            selected.append(label["target"] in ranked[:int(depth)])
                        hits[interface]=all(selected)
                        res[interface].update({"early":selected[0],"late":selected[1],"joint":all(selected)})
                    old,new=hits["synopsis"],hits["metadata"]
                    cell=("both" if old else "rescue") if new else ("loss" if old else "neither")
                    res["paired"][cell]+=1
        result[lane]=arms
    return {"pairs":n,"metrics":result}


def score(dense,lex,out):
    lock=check(lex)
    prep_path=ROOT/"preparation-receipt.json"
    seal=lex.read(ROOT/"rank-seal.json")
    rank_path=PRIVATE/"ranks.json.gz"
    assert seal["rank_sha256"]==lex.digest(rank_path) and seal["lock_sha256"]==lex.digest(LOCK)
    assert seal["prepare_sha256"]==lex.digest(prep_path)
    prep=lex.read(prep_path)
    acquired=lex.read(ROOT/"acquisition-receipt.json")
    assert acquired["verified"] and len(acquired["attempts"])==2
    labels_file=PRIVATE/"paired-labels.json.gz"
    assert lex.digest(labels_file)==prep["private_projection_sha256"]["paired-labels.json.gz"]
    labels=lex.read_gzip(labels_file)
    ranked=lex.read_gzip(rank_path)
    rows=ranked["ranks"]
    assert {view[lane] for item in labels.values() for view in item["pair"] for lane in ("body","verbatim")}==set(rows)
    for capture in ranked["timing_by_capture"]:
        keys=sorted(view["body"] for label in labels.values() for view in label["pair"] if view["capture"]+1==capture["capture_ordinal"])
        assert len(keys)==len(labels) and sha256(lex.packed(keys)).hexdigest()==capture["timed_request_set_sha256"]
    strict=[item for item in labels.values() if item["registered_role_disjoint_witness"]]
    assert len(strict)==prep["role_family_filters"]["late_strict_registered_witness_after_both_filters"]
    assert len(labels)==prep["role_family_filters"]["late_retained_family_purged_cases"]
    lex.write_new(out,{"protocol":lock["protocol"],"rank_sha256":seal["rank_sha256"],"lock_sha256":seal["lock_sha256"],
        "source_qualification_sha256":prep["source_qualification_sha256"],
        "authenticated_acquisition_sha256":lex.digest(ROOT/"acquisition-receipt.json"),
        "verified_compressed_translation_bytes":sum(try_["actual_bytes"] for try_ in acquired["attempts"]),
        "role_family_filters":prep["role_family_filters"],"candidate_profile_counts":prep["aggregate_candidate_profiles"],
        "all_role_purged":metrics(dense,list(labels.values()),rows),
        "strict_registered_role_family_witness":metrics(dense,strict,rows),
        "cold_by_interface":ranked["cold_by_interface"],"shared_model_load_ms":ranked["shared_model_load_ms"],
        "timing_by_capture":ranked["timing_by_capture"],"exact_verbatim_registry_at_both_dates":len(labels),
        "scope":lock["scope"],"runtime":lock["runtime"],"natural_evaluation_opened":0,"models_trained":0,
        "unknown_or_ambiguous_enrolled":False,"independent_semantic_wording_validated":False})


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","freeze","acquire","prepare","rank","score"))
    parser.add_argument("--assets",type=Path,default=ROOT.parent/"gtr_base_assets")
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=parser.parse_args()
    base,dense,lex,source=apis()
    if args.stage=="fixture":
        base.fixture(dense,lex)
        signed=bind_source(source).manifest()
        assert tuple(row["development_capture"] for row in signed["assets"])==LAST
    elif args.stage=="freeze":
        freeze(base,dense,lex,source,args.assets)
    elif args.stage=="acquire":
        check(lex)
        if not bind_source(source).acquire():
            raise SystemExit(3)
    elif args.stage=="prepare":
        prepare(base,dense,lex,source)
    elif args.stage=="rank":
        prepare_reference_runner(base,lex).rank(dense,lex,args.assets)
    else:
        score(dense,lex,args.output)


if __name__=="__main__":
    main()
