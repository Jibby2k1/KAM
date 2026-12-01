#!/usr/bin/env python3
"""Strictly identical candidate projection merge for the frozen late replication."""
import argparse
from collections import Counter
import lzma
import os
from pathlib import Path


ROOT=Path(__file__).resolve().parent
ORIGINAL=ROOT.parent/"debian_metadata_last_pair"
LOCK=ROOT/"run-lock.json"
PRIVATE=ROOT/"restricted"
DIAGNOSIS_SHA="87cbe1c07e4293a2d5d69c2624b635f66205c4bbd8ef29335674117252a3d7b0"
LATE_SHA="4cfbc8dc2e0649bf37d835e876e0a8732ba06a77e10d1b05be7c7af404e200cd"
FAILURE_SHA="671d95f60f691e4bf680fdfb8db5ff2bf365d58935af2c5a7baf7e4e70e214ef"
LOCK_SHA="6280c1fb191c49a857c2e89a2dd4746b85006229138281b5c67bd3e78a8c19b1"
SOURCE_LOCK_SHA="01cb01bca7539a746f42b5ab502e53ccade0060f019e4bfc652063c376756234"
ACQ_SHA="c80029c06911783674b26b71a2c370cfa1c9570b0cecd55915e1f62a2978f3a8"


def load(name,path):
    import importlib.util

    package=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(package)
    package.loader.exec_module(module)
    return module


def bind():
    late=load("sealed_late_design",ORIGINAL/"replicate.py")
    base,dense,lex,source=late.apis()
    pins={"replicate.py":LATE_SHA,"run-lock.json":LOCK_SHA,"source-lock.json":SOURCE_LOCK_SHA,
          "acquisition-receipt.json":ACQ_SHA,"gate-stop.json":FAILURE_SHA,"source-gate-diagnosis.json":DIAGNOSIS_SHA}
    for file,expected in pins.items():
        assert lex.digest(ORIGINAL/file)==expected
    diag=lex.read(ORIGINAL/"source-gate-diagnosis.json")
    assert diag["authorized_identical_projection_merge"] and diag["no_ranks_or_targets_read"]
    assert diag["previous_gate_sha256"]==FAILURE_SHA
    diagnosis=load("authorized_catalog_diagnosis",ORIGINAL/"diagnose_stanzas.py")
    assert lex.digest(ORIGINAL/"diagnose_stanzas.py")==diag["diagnostic_script_sha256"]
    evidence={item["catalog_sha256"]:item for item in diag["catalogs"]}
    assert len(evidence)==2 and all(
        item["repeated_stanzas_beyond_first"]==item["repeated_stanzas_identical_full_projection"]
        and item["distinct_packages_with_allowed_conflict"]==0
        and item["first_projection_map_sha256"]==item["last_projection_map_sha256"]
        for item in evidence.values())
    return late,base,dense,lex,source,diagnosis,evidence,pins


def freeze(lex,pins):
    assert not PRIVATE.exists() and not LOCK.exists()
    first=lex.read(ORIGINAL/"run-lock.json")
    receipt=dict(first)
    receipt["identical_projection_merge"]={"protocol":"amd64-source-identical-allowed-projection-collapse-v1",
        "statement":"Collapse repeated same-Package stanzas only when normalized synopsis, raw Package, canonical Source name, raw Section, all canonical unversioned Provides, and final capped candidate text agree. Abort on any difference. Preserves the original exact opaque candidate map.",
        "merge_script_sha256":lex.digest(Path(__file__)),"rank_recipe_and_measurements_unchanged":True,
        "original_signed_development_files_or_receipts":pins}
    lex.write_new(LOCK,receipt)
    for name in ("source-lock.json","acquisition-receipt.json"):
        os.link(ORIGINAL/name,ROOT/name)
    (ROOT/"acquisition").mkdir(mode=0o700)
    assets=lex.read(ROOT/"source-lock.json")["assets"]
    for item in assets:
        pin=item["compressed"]
        name=pin["sha256"]+".bz2"
        original=ORIGINAL/"acquisition"/name
        assert original.stat().st_size==pin["bytes"] and lex.digest(original)==pin["sha256"]
        os.link(original,ROOT/"acquisition"/name)


def check(lex,pins):
    lock=lex.read(LOCK)
    change=lock["identical_projection_merge"]
    assert change["merge_script_sha256"]==lex.digest(Path(__file__))
    assert change["original_signed_development_files_or_receipts"]==pins
    assert {k:v for k,v in lock.items() if k!="identical_projection_merge"}==lex.read(ORIGINAL/"run-lock.json")
    assert lex.digest(ROOT/"source-lock.json")==SOURCE_LOCK_SHA
    assert lex.digest(ROOT/"acquisition-receipt.json")==ACQ_SHA
    return lock


def merge(original,typed,path,roster,base,lex,diagnosis,evidence):
    pin=lex.digest(path)
    verified=evidence[pin]
    profiles,complete,stats={},{},Counter()
    repeats=0
    with lzma.open(path,"rb") as stream:
        raw=stream.read()
    for stanza in raw.split(b"\n\n"):
        parsed=base.PACKAGES.findall(stanza)
        fields=dict(parsed)
        if fields.get(b"Architecture")!=b"amd64":
            continue
        assert len(fields)==len(parsed)
        package=fields[b"Package"]
        address=typed[package.decode("ascii")]
        projected=diagnosis.full_projection(fields,base,roster)
        source=original[address]
        assert len(source)==1 and tuple(source[0])==projected[0]
        if package in complete:
            assert complete[package]==projected
            assert profiles[address]==[list(projected[-1])]
            repeats+=1
            continue
        assert address not in profiles
        complete[package]=projected
        additions=base.fields_for_row(fields,roster)
        for name,tokens in zip(base.FIELDS,additions,strict=True):
            stats[f"{name}_nonempty"]+=bool(tokens)
        stats["total_truncation_events"]+=len(projected[0])+sum(len(tokens) for tokens in additions)>128
        profiles[address]=[list(projected[-1])]
    assert set(profiles)==set(original)==set(typed.values())
    assert len(profiles)==verified["distinct_package_count"]
    assert repeats==verified["repeated_stanzas_identical_full_projection"]
    assert diagnosis.digest_map(complete,lex)==verified["first_projection_map_sha256"]==verified["last_projection_map_sha256"]
    stats["verified_identical_stanzas_collapsed"]=repeats
    return dict(sorted(profiles.items())),stats


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","freeze","prepare","rank","score"))
    parser.add_argument("--assets",type=Path,default=ROOT.parent/"gtr_base_assets")
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=parser.parse_args()
    late,base,dense,lex,source,diagnosis,evidence,pins=bind()
    if args.stage=="fixture":
        base.fixture(dense,lex)
        roster=source.source_module()
        first={b"Architecture":b"amd64",b"Package":b"fixture-one",b"Source":b"sample (1.0)",b"Description":b"Fixed test cue",b"Section":b"utils"}
        excluded=dict(first)
        excluded[b"Source"]=b"sample (2.0)"
        conflict=dict(first)
        conflict[b"Section"]=b"devel"
        assert diagnosis.full_projection(first,base,roster)==diagnosis.full_projection(excluded,base,roster)
        assert diagnosis.full_projection(first,base,roster)!=diagnosis.full_projection(conflict,base,roster)
        return
    if args.stage=="freeze":
        freeze(lex,pins)
        return
    late.ROOT,late.PRIVATE,late.LOCK=ROOT,PRIVATE,LOCK
    late.check=lambda module:check(module,pins)
    if args.stage=="prepare":
        base.augment_bank=lambda old,keys,location,api:merge(old,keys,location,api,base,lex,diagnosis,evidence)
        late.prepare(base,dense,lex,source)
    elif args.stage=="rank":
        late.prepare_reference_runner(base,lex).rank(dense,lex,args.assets)
    else:
        late.score(dense,lex,args.output)


if __name__=="__main__":
    main()
