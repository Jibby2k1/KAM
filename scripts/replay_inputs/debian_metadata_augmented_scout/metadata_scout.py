#!/usr/bin/env python3
"""Same-cutoff signed metadata profile comparison with sealed ranking and separate scoring."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import lzma
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "debian_gtr_dense_scout"
SOURCE = ROOT.parent / "debian_translation_en_feasibility"
LOCK = ROOT / "run-lock.json"
PRIVATE = ROOT / "restricted"
N = 163
PACKAGES = re.compile(rb"(?m)^(Architecture|Package|Source|Description|Section|Provides):[ \t]([^\r\n]*)$")
BARE = re.compile(rb"[a-z0-9][a-z0-9.+-]+")
FIELDS = ("Package", "Source", "Section", "Provides")
PINNED = {
    "gtr/dense_scout.py": "7b7b52c23eb2c45f9997fcb4eee1eb07241a2e39d403d2d312c1da8daba20d65",
    "gtr/run-lock.json": "3691101a10a48bd290d5a9f13b5c2bc6850883503d25354d1ce7ea0a211a555a",
    "gtr/rank-seal.json": "908aa65161e6b5308a6fba34e09e02a19fec45d760928b029362eea743eb0f05",
    "gtr/aggregate-receipt.json": "ea9c273652be470e54de7bb2f9469a50947b5dfcdf238135d39df9e883e2a0a4",
    "source/probe.py": "bbfb90bc0556933042fec005e1b52b76b7f9a14498ef0363168f7dda7d651262",
    "source/run-lock.json": "60f0bc5ac9256fc1fdf056e528d108520d2d5a3c1f6e2478e6868c04c845f5fd",
}


def load(name, where):
    spec = importlib.util.spec_from_file_location(name, where)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    locations = {"gtr": PRIOR, "source": SOURCE}
    for logical, expected in PINNED.items():
        family, filename = logical.split("/", 1)
        assert sha256((locations[family] / filename).read_bytes()).hexdigest() == expected
    dense = load("frozen_dense_scout", PRIOR / "dense_scout.py")
    lexical = dense.load_lexical(dense.E040 / "scout.py")
    assert lexical.digest(dense.E040 / "scout.py") == dense.E040_SOURCE
    return dense, lexical


def freeze(dense, lexical, assetroot):
    assert not LOCK.exists() and not PRIVATE.exists()
    gtr_lock = lexical.read(PRIOR / "run-lock.json")
    assets = dense.verify_assets(lexical, assetroot)
    assert gtr_lock["encoder"] == assets
    assert lexical.digest(assetroot / "assets.json") == gtr_lock["assets_manifest_sha256"]
    source = load("sealed_source", SOURCE / "probe.py")
    registered = source.verify_lock()
    sealed = lexical.preparation(lexical.verified_lock())
    lock = {
        "protocol":"kam-ld06-debian-gtr-as-of-metadata-interface-v1",
        "scope":"All original 163 source-body development cases at their same two signed cutoff views.",
        "dependencies":PINNED, "script_sha256":lexical.digest(Path(__file__)),
        "original_typed_map_sha256":sealed["private_projection_sha256"]["typed-input.json.gz"],
        "same_blind_sha256s":gtr_lock["prepared_blind_files_sha256"],
        "signed_candidate_index_commitments":[row["existing_binary_package_index"] for row in registered["assets"]],
        "encoder":gtr_lock["encoder"], "encoder_assets_manifest_sha256":gtr_lock["assets_manifest_sha256"],
        "runtime":gtr_lock["runtime"],"arm_contract":gtr_lock["ranking"],
        "fields":list(FIELDS),
        "profile_contract":"Keep all original normalized synopsis tokens first, then Package, Source only when normalized-different from Package (missing falls back to Package and is skipped), Section, then sorted unique unversioned Provides names. Field caps 16,16,8,32 tokens, Provides at most 8 bare names, total cap 128 after append, T5 512 native tokens without truncation. Add no field labels; baseline and augmented input keep same candidate scopes, inventories and opaque IDs.",
        "excluded":"No Version, description body, label, future observation, component ID or query-derived field in either candidate profile. Do not add these fields at any stage. Source spelling before optional version parentheses only; skip all versioned/qualified Provides relations.",
        "eligibility":"All original 163 paired cases and both verbatim and body lanes. Registry retains original typed/exact synopsis behavior independent of profile augmentation.",
        "timing":"Same local process, pinned GTR, and matching full-batch body forms. Compute separate cold caches (baseline then metadata), then alternate interface and arm for paired steady-state batch 1/64, with synchronization. Score rerun reads sealed prior and new ranks afterward.",
        "comparison":"Within each lexical/dense/hybrid method compare original synopsis versus augmented recall at 16/32/64/128, with paired rescue and loss counts. One development block descriptives only. Primary diagnostic hybrid both-date @64.",
    }
    lexical.write_new(LOCK,lock)


def fields_for_row(fields,roster):
    name=fields[b"Package"]
    assert BARE.fullmatch(name)
    source=roster.SOURCE.fullmatch(fields.get(b"Source",name))
    assert source is not None
    source_name=source.group(1)
    named=tuple(roster.lexical_tokens(name))
    origin=tuple(roster.lexical_tokens(source_name))
    section=tuple(roster.lexical_tokens(fields.get(b"Section",b"")))
    raw_providers={p.strip() for p in fields.get(b"Provides",b"").split(b",") if p.strip()}
    provides=sorted(p for p in raw_providers if BARE.fullmatch(p))
    provides_tokens=tuple(word for provider in provides[:8] for word in roster.lexical_tokens(provider))
    return named[:16], origin[:16] if origin!=named else (), section[:8], provides_tokens[:32]


def augment_bank(existing, typed, path, roster):
    candidates, stats = {}, Counter()
    with lzma.open(path,"rb") as handle:
        raw=handle.read()
    for stanza in raw.split(b"\n\n"):
        occurrences=PACKAGES.findall(stanza)
        fields=dict(occurrences)
        if fields.get(b"Architecture")!=b"amd64":
            continue
        assert len(occurrences)==len(fields)
        name=fields[b"Package"].decode("ascii")
        opaque=typed[name]
        synopsis=roster.lexical_tokens(fields.get(b"Description",b""))
        profile=existing[opaque]
        assert len(profile)==1 and synopsis==tuple(profile[0]) and opaque not in candidates
        additions=fields_for_row(fields,roster)
        for label, part in zip(FIELDS,additions,strict=True):
            stats[f"{label}_nonempty"]+=bool(part)
        flat=list(synopsis)
        for part in additions:
            flat.extend(part)
        stats["total_truncation_events"]+=len(flat)>128
        candidates[opaque]=[flat[:128]]
    assert set(candidates)==set(existing)==set(typed.values())
    return dict(sorted(candidates.items())),stats


def fixture(dense,lexical):
    source=load("source_fixture",SOURCE/"probe.py")
    roster=source.source_module()
    one=fields_for_row({b"Package":b"test-pack",b"Source":b"different-source (9999)",b"Section":b"devel/tools",
                        b"Provides":b"zebra, versioned (= 123), bear, zebra, arch:any"},roster)
    assert one==(("test","pack"),("different","source"),("devel","tools"),("bear","zebra"))
    assert not fields_for_row({b"Package":b"same",b"Source":b"same (1234)"},roster)[1]
    dense.fixture(lexical)


def check(lexical):
    lock=lexical.read(LOCK)
    assert lock["script_sha256"]==lexical.digest(Path(__file__))
    assert lock["dependencies"]==PINNED
    return lock


def prepare(dense,lexical):
    lock=check(lexical)
    source=load("registered_packages_source",SOURCE/"probe.py")
    registered=source.verify_lock()
    roster=source.source_module()
    assert lock["signed_candidate_index_commitments"]==[r["existing_binary_package_index"] for r in registered["assets"]]
    PRIVATE.mkdir(mode=0o700)
    for name, pin in lock["same_blind_sha256s"].items():
        raw=(PRIOR/"restricted"/name).read_bytes()
        assert sha256(raw).hexdigest()==pin
        with (PRIVATE/name).open("xb") as handle:
            handle.write(raw)
    banks=lexical.read_gzip(PRIVATE/"banks.json.gz")
    old_typed=dense.E040/"restricted/typed-input.json.gz"
    assert lexical.digest(old_typed)==lock["original_typed_map_sha256"]
    typed=lexical.read_gzip(old_typed)["banks"][:2]
    changed, stats=[],[]
    for old_bank,key_bank,pin in zip(banks,typed,lock["signed_candidate_index_commitments"],strict=True):
        assert old_bank["ordinal"]==key_bank["ordinal"]
        path=source.ARCHIVE/"indexes"/(pin["sha256"]+".xz")
        assert path.stat().st_size==pin["bytes"] and lexical.digest(path)==pin["sha256"]
        profiles,counts=augment_bank(old_bank["profiles"],key_bank["keys"],path,roster)
        changed.append({"ordinal":old_bank["ordinal"],"profiles":profiles})
        stats.append({"capture_ordinal":old_bank["ordinal"]+1,"count":len(profiles),"fields_retained_counts":counts})
    payload_sha=lexical.write_new(PRIVATE/"augmented-banks.json.gz",changed,compressed=True)
    lexical.write_new(ROOT/"preparation-receipt.json",{"lock_sha256":lexical.digest(LOCK),
        "augmented_candidate_bytes_sha256":payload_sha,"static_profile_counts":stats,
        "original_candidate_ids_and_counts_verified":True,"qualification_catalogs_opened":2,
        "no_body_or_version_fields_encoded":True})


def prepare_searches(dense,lexical,banks_by_interface,gtr,runtime):
    timed={}
    builds={}
    for interface,banks in banks_by_interface.items():
        ((texts,mappings),planner)=dense.measured(None,lambda:dense.content_map(banks))
        ((pooled,rows),cold)=dense.measured(gtr,lambda:dense.candidate_cache(gtr,texts,mappings,runtime["candidate_batch"]))
        full=dense.full_ranker(lexical)
        stats={"model_forward_cold_ms":cold,"text_projection_ms":planner,"unique_candidate_texts":len(texts),"candidate_instances":sum(len(b["profiles"]) for b in banks)}
        outputs=[]
        for bank,(ids,hashes) in zip(banks,mappings,strict=True):
            index,lex_ms=dense.measured(None,lambda:lexical.Index(bank["profiles"]))
            vecs,vec_ms=dense.measured(gtr,lambda:pooled[gtr.torch.tensor([rows[h] for h in hashes],device=runtime["device"])])
            outputs.append(dense.Search(gtr,ids,vecs,index,full))
            timed[interface,bank["ordinal"]]={"lexical_index_ms":lex_ms,"dense_materialization_ms":vec_ms}
        builds[interface]=outputs
        stats["bank_profile_build_ms"]=[timed[interface,bank["ordinal"]] for bank in banks]
        timed[interface]=stats
    return builds,{key:value for key,value in timed.items() if isinstance(key,str)}


def paired_timing(dense,lexical,gtr,old,new,queries,runtime):
    order=[(name,interface) for name in dense.ARMS for interface in ("synopsis","metadata")]
    scans={"synopsis":old,"metadata":new}
    results={}
    for width in runtime["timing_batch"]:
        samples={key:[] for key in order}
        for repeat in range(runtime["warmups"]+runtime["repetitions"]):
            batch=[queries[(repeat*width+i)%len(queries)] for i in range(width)]
            cycle=repeat%len(order)
            for key in order[cycle:]+order[:cycle]:
                arm,interface=key
                _,ms=dense.measured(gtr,lambda:scans[interface].search(batch,[arm]))
                if repeat>=runtime["warmups"]:
                    samples[key].append(ms)
        results[str(width)]={arm:{interface:lexical.interval_ms(samples[arm,interface]) for interface in scans}
                             for arm in dense.ARMS}
        for arm in dense.ARMS:
            a,b=samples[arm,"synopsis"],samples[arm,"metadata"]
            results[str(width)][arm]["paired_metadata_over_synopsis_ratio"] = lexical.interval_ms([y/x for x,y in zip(a,b,strict=True)])
    return results


def rank(dense,lexical,assets):
    import torch
    import transformers
    lock=check(lexical)
    rt=lock["runtime"]
    assert rt["torch"]==torch.__version__ and rt["transformers"]==transformers.__version__
    assert rt["device"]=="mps"
    assert dense.verify_assets(lexical,assets)==lock["encoder"]
    assert lexical.digest(assets/"assets.json")==lock["encoder_assets_manifest_sha256"]
    prep_file=ROOT/"preparation-receipt.json"
    prep=lexical.read(prep_file)
    assert prep["lock_sha256"]==lexical.digest(LOCK)
    assert lexical.digest(PRIVATE/"augmented-banks.json.gz")==prep["augmented_candidate_bytes_sha256"]
    for name,pin in lock["same_blind_sha256s"].items():
        assert lexical.digest(PRIVATE/name)==pin
    original=lexical.read_gzip(PRIVATE/"banks.json.gz")
    augmented=lexical.read_gzip(PRIVATE/"augmented-banks.json.gz")
    inputs=lexical.read_gzip(PRIVATE/"blind-queries.json.gz")
    gtr,load_ms=dense.measured(None,lambda:dense.GTR(assets/"model",rt["device"]))
    gtr.sync()
    builds,cold=prepare_searches(dense,lexical,{"synopsis":original,"metadata":augmented},gtr,rt)
    outcomes,timing={},[]
    for capture,(base,treatment) in enumerate(zip(builds["synopsis"],builds["metadata"],strict=True)):
        assert base.ids==treatment.ids
        selected=[(qid,words) for qid,(ordinal,words) in inputs.items() if ordinal==capture]
        body=[(qid,words) for qid,words in selected if tuple(words) not in base.index.exact]
        assert len(selected)==2*N and len(body)==N
        data=paired_timing(dense,lexical,gtr,base,treatment,[words for _,words in body],rt)
        timing.append({"capture_ordinal":capture+1,"steady_state":data,
                       "timed_request_set_sha256":sha256(lexical.packed(sorted(qid for qid,_ in body))).hexdigest()})
        width=rt["accuracy_query_batch"]
        for start in range(0,len(selected),width):
            batch=selected[start:start+width]
            query=[words for _,words in batch]
            raw_base=base.search(query,dense.ARMS)
            raw_treatment=treatment.search(query,dense.ARMS)
            for i,(qid,words) in enumerate(batch):
                outcomes[qid]={"capture":capture,"exact":base.index.exact.get(tuple(words),[]),
                               "synopsis":{arm:raw_base[arm][i] for arm in dense.ARMS},
                               "metadata":{arm:raw_treatment[arm][i] for arm in dense.ARMS}}
    assert len(outcomes)==4*N
    summary={"cold_by_interface":cold,"shared_model_load_ms":load_ms,"timing_by_capture":timing,"ranks":outcomes}
    pin=lexical.write_new(PRIVATE/"ranks.json.gz",summary,compressed=True)
    lexical.write_new(ROOT/"rank-seal.json",{"rank_sha256":pin,"lock_sha256":lexical.digest(LOCK),
                                              "prepare_sha256":lexical.digest(prep_file)})


def score(dense,lexical,out):
    lock=check(lexical)
    seal=lexical.read(ROOT/"rank-seal.json")
    path=PRIVATE/"ranks.json.gz"
    prep_path=ROOT/"preparation-receipt.json"
    assert seal["rank_sha256"]==lexical.digest(path) and seal["lock_sha256"]==lexical.digest(LOCK)
    assert seal["prepare_sha256"]==lexical.digest(prep_path)
    got=lexical.read_gzip(path)
    old_path=PRIOR/"restricted/ranks.json.gz"
    assert lexical.digest(old_path)==lexical.read(PRIOR/"rank-seal.json")["sha256"]
    prior=lexical.read_gzip(old_path)["ranked"]
    labels=dense.BODY/"restricted/paired-labels.json.gz"
    assert lexical.digest(labels)==dense.prep_body_receipt(lexical)["private_projection_sha256"]["paired-labels.json.gz"]
    cases=lexical.read_gzip(labels)
    assert len(cases)==N
    ranks=got["ranks"]
    assert set(ranks)==set(prior)
    match=Counter()
    results={}
    for lane in ("body","verbatim"):
        limits={arm:{str(depth):{"baseline":Counter(),"metadata":Counter(),"contingency":Counter()} for depth in dense.DEPTHS}
                for arm in dense.ARMS}
        for record in cases.values():
            pair=record["pair"]
            for view in pair:
                qid=view[lane]
                assert ranks[qid]["exact"]==prior[qid]["exact"]==([view["target"]] if lane=="verbatim" else [])
                assert ranks[qid]["capture"]==prior[qid]["capture"]==view["capture"]
                for arm in dense.ARMS:
                    match[arm]+=ranks[qid]["synopsis"][arm]==prior[qid][arm]
                    assert len(set(ranks[qid]["metadata"][arm]))==max(dense.DEPTHS)
            for arm,by_depth in limits.items():
                for depth, counters in by_depth.items():
                    k=int(depth)
                    ref=[v["target"] in prior[v[lane]][arm][:k] for v in pair]
                    new=[v["target"] in ranks[v[lane]]["metadata"][arm][:k] for v in pair]
                    for value,key in [(ref,"baseline"),(new,"metadata")]:
                        counters[key].update({"early":value[0],"late":value[1],"joint":all(value)})
                    label=("both" if all(ref) else "rescue") if all(new) else ("loss" if all(ref) else "neither")
                    counters["contingency"][label]+=1
        results[lane]=limits
    assert match["lexical"]==4*N
    for timing in got["timing_by_capture"]:
        pool=sorted(view["body"] for record in cases.values() for view in record["pair"]
                    if view["capture"]+1==timing["capture_ordinal"])
        assert timing["timed_request_set_sha256"]==sha256(lexical.packed(pool)).hexdigest()
    prep=lexical.read(prep_path)
    lexical.write_new(out,{"protocol":lock["protocol"],"rank_sha256":seal["rank_sha256"],"lock_sha256":seal["lock_sha256"],
        "cases":N,"exact_verbatim_registry_both_dates":N,"original_synopsis_rank_records_reproduced":match,
        "quality":results,"cold_by_interface":got["cold_by_interface"],"shared_model_load_ms":got["shared_model_load_ms"],
        "timing_by_capture":got["timing_by_capture"],"profile_fields":lock["fields"],
        "aggregate_candidate_profile_counts":prep["static_profile_counts"],
        "scope":"One-block descriptive modified observation interface. Published body wording with shared metadata authorship and no semantic adjudication.",
        "no_new_downloads_training_hpg_or_natural_evaluation":True})


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","freeze","prepare","rank","score"))
    parser.add_argument("--assets",type=Path,default=ROOT.parent/"gtr_base_assets")
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=parser.parse_args()
    dense,lexical=dependencies()
    if args.stage=="fixture":
        fixture(dense,lexical)
    elif args.stage=="freeze":
        freeze(dense,lexical,args.assets)
    elif args.stage=="prepare":
        prepare(dense,lexical)
    elif args.stage=="rank":
        rank(dense,lexical,args.assets)
    else:
        score(dense,lexical,args.output)


if __name__=="__main__":
    main()
