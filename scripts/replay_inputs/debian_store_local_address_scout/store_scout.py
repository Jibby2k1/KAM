#!/usr/bin/env python3
"""CPU-only address ranking among fixed common Sid writer-store keys."""
import argparse
from collections import Counter
from hashlib import sha256
import gzip
import importlib.util
import inspect
import json
import os
from pathlib import Path
from textwrap import dedent
from time import perf_counter_ns


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
DISC=BASE/"debian_metadata_augmented_scout"
LATE=BASE/"debian_metadata_last_pair_identical_merge"
BODY=BASE/"debian_development_body_lexical_scout"
LOCK=ROOT/"run-lock.json"
PRIVATE=ROOT/"restricted"
SCOPE=("sid","main","amd64","Version")
RELEASES={"discovery":(DISC,BODY,(0,1),163),"late_role_purged":(LATE,LATE,(3,4),190)}
METHODS=("bm25_trigram_rrf","mean_token_trigram_dice")
INTERFACES=("synopsis","metadata")
DEPTHS=(1,4,16,64)
PINNED={
    "discovery_prep":"be612d40ad0724bb555e5011b2f58a6d92c872a2b3d9dedb862d2a29b0eac7ed",
    "late_prep":"872a1cd22f9e3bec2b4e03a5cd298dd653d41743debfd0b2e06c5da0adbe2b81",
}


def load(name,path):
    loader=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def apis():
    base=load("frozen_metadata",DISC/"metadata_scout.py")
    dense,lex=base.dependencies()
    source=load("frozen_source",BASE/"debian_translation_en_feasibility"/"probe.py")
    roster=source.source_module()
    assert lex.digest(DISC/"metadata_scout.py")=="7d67e11ec6afeec00493c03c2ef745871a66da988615a92efb9576bf652bd28d"
    return dense,lex,roster


def validated_input(lex,roster):
    release=lex.read(lex.PUBLIC_RELEASE)
    assert release["materialization_receipt_sha256"]==lex.digest(lex.MATERIAL/"aggregate-receipt.json")==roster.MATERIALIZATION_SHA
    assert release["independent_readback_receipt_sha256"]==lex.digest(lex.MATERIAL/"readback-receipt.json")==roster.READBACK_SHA
    dev=lex.MATERIAL/"development-inputs.jsonl.gz"
    doc=release["materialization"]["cohorts"]["development"]
    view=release["serialized_stream_commitments"]["development_inputs"]
    assert lex.digest(dev)==doc["input_receipt_sha256"]
    return release,dev,view


def previous_defs(lex,reference,label_ref,block):
    prep_path=reference/"preparation-receipt.json"
    cross_pin=PINNED["discovery_prep" if block=="discovery" else "late_prep"]
    assert lex.digest(prep_path)==cross_pin
    prep=lex.read(prep_path)
    binding=lex.read(reference/"rank-seal.json")
    assert binding["prepare_sha256"]==cross_pin
    score_lock=lex.read(reference/"run-lock.json")
    if block=="discovery":
        label_prep=label_ref/"preparation-receipt.json"
        label_seal=lex.read(label_ref/"rank-seal.json")
        assert label_seal["preparation_sha256"]==lex.digest(label_prep)
        roster=lex.read(label_prep)
        defs={"banks.json.gz":score_lock["same_blind_sha256s"]["banks.json.gz"],
              "blind-queries.json.gz":score_lock["same_blind_sha256s"]["blind-queries.json.gz"],
              "augmented-banks.json.gz":prep["augmented_candidate_bytes_sha256"]}
    else:
        roster=prep
        defs={key:prep["private_projection_sha256"][key] for key in ("banks.json.gz","blind-queries.json.gz","augmented-banks.json.gz")}
    assert "paired-labels.json.gz" in roster["private_projection_sha256"]
    return defs,roster["private_projection_sha256"]["paired-labels.json.gz"]


def freeze(lex,roster):
    assert not LOCK.exists() and not PRIVATE.exists()
    release,dev,pin=validated_input(lex,roster)
    e040=lex.preparation(lex.verified_lock())
    lock={
        "protocol":"kam-ld06-debian-development-store-local-address-scout-v1",
        "script_sha256":lex.digest(Path(__file__)),"same_registered_source_release_sha256":lex.digest(lex.PUBLIC_RELEASE),
        "development_input_bytes_sha256":lex.digest(dev),"development_canonical_json_lines_sha256":pin["canonical_jsonl_sha256"],
        "development_canonical_row_count":pin["records"],"e040_typed_bank_sha256":e040["private_projection_sha256"]["typed-input.json.gz"],
        "scope":list(SCOPE),"n_by_block":{"discovery":163,"late_role_purged":190},
        "method":"Existing lexical BM25 plus character-trigram RRF and existing mean token/character Dice. Restrict both to each fixed store width and compute local corpus statistics. No model or new ranking features.",
        "inputs":"Read only registered development writer records. Deduplicate full scoped key identities present in common_prefill and common_suffix. Never inspect action semantics or payload values for ranking. Candidate profiles are the exact sealed signed as-of synopsis-only and signed augmented metadata with existing fields/caps. Both cutoffs use same predeclared lexical scope. Candidate membership comes from common writer context. Missing profile stays outside scorable rows and is counted as a preparation gate.",
        "controls":"Typed lookup uses the registered canonical query in a separate process. Independent scorer sees typed output, lexical rankings and associated labels only after both outputs seal. Verbatim lane checks same profiles and scoped registry.",
        "scope_of_claim":"Address support for normally observed common-context candidate sets, before applying the view-specific write/delete. Paired association with the registered source package. One-block descriptive summaries, no Version resolution or unknown/ambiguous outcomes.",
        "locked_prior_profile_files": {phase:previous_defs(lex,path,labels,phase) for phase,(path,labels,_,_) in RELEASES.items()},
        "scoring_depths":list(DEPTHS),"cutoff_handles":{"discovery":[0,1],"late_role_purged":[3,4]},
        "primary_diagnostic":"Body both-date association at 1, with supplementary widths and exact typed parity.",
    }
    lex.write_new(LOCK,lock)


def check(lex):
    lock=lex.read(LOCK)
    assert lock["script_sha256"]==lex.digest(Path(__file__))
    return lock


def curated_inputs(lex,block):
    path,label_path,cuts,count=RELEASES[block]
    defs,label_pin=previous_defs(lex,path,label_path,block)
    data={}
    for name,pin in defs.items():
        file=path/"restricted"/name
        assert lex.digest(file)==pin
        data[name]=lex.read_gzip(file)
    labels=label_path/"restricted/paired-labels.json.gz"
    assert lex.digest(labels)==label_pin
    cases=lex.read_gzip(labels)
    assert len(cases)==count
    return data,cases,cuts


def read_stores(lex,roster,source,lock,selected):
    digest=sha256()
    seen, stores=set(),{}
    with gzip.open(source,"rb") as stream:
        for raw in stream:
            digest.update(raw)
            row=json.loads(raw)
            assert roster.canonical_json(row)+b"\n"==raw
            case=row["case_id"]
            assert case not in seen
            seen.add(case)
            if case not in selected:
                continue
            keys=tuple(tuple(record[0]) for segment in ("common_prefill","common_suffix") for record in row[segment])
            assert len(keys)==len(set(keys))==131
            typed=tuple(row["common_query"])
            assert typed[1:]==SCOPE
            scoped=sorted(set(key for key in keys if key[1:]==SCOPE))
            assert scoped
            stores[case]=(scoped,typed)
    assert len(seen)==lock["development_canonical_row_count"] and set(stores)==selected
    assert digest.hexdigest()==lock["development_canonical_json_lines_sha256"]
    return stores


def prepare(lex,roster):
    lock=check(lex)
    _,dev,_=validated_input(lex,roster)
    assert lex.digest(dev)==lock["development_input_bytes_sha256"]
    frames={block:curated_inputs(lex,block) for block in RELEASES}
    first=set(frames["discovery"][1])
    late=set(frames["late_role_purged"][1])
    assert not first&late
    store=read_stores(lex,roster,dev,lock,first|late)
    bank=lex.preparation(lex.verified_lock())
    assert bank["private_projection_sha256"]["typed-input.json.gz"]==lock["e040_typed_bank_sha256"]
    typed=lex.projection(bank,"typed-input.json.gz")["banks"]
    ranks,controls,labels={}, {}, {}
    used_profiles={}
    no_profile=Counter()
    for block,(payload,old_cases,cutoffs) in frames.items():
        scoped_profiles={}
        for case,record in old_cases.items():
            candidates,canonical=store[case]
            ready=[]
            for i,view in enumerate(record["pair"]):
                original=payload["banks.json.gz"][i]["profiles"]
                added=payload["augmented-banks.json.gz"][i]["profiles"]
                effective=cutoffs[i]
                ids=typed[effective]["keys"]
                local={}
                for address in candidates:
                    cid=ids.get(address[0])
                    if cid is None or cid not in original or cid not in added:
                        no_profile[block]+=1
                        continue
                    local[address[0]]=cid
                assert len(local)==len(candidates)
                ordered=sorted(local.values())
                assert len(ordered)==len(set(ordered))
                cue,cue_synopsis=view["body"],view["verbatim"]
                query,exact=payload["blind-queries.json.gz"][cue],payload["blind-queries.json.gz"][cue_synopsis]
                assert query[0]==exact[0]==i
                store_id=sha256(lex.packed((block,effective,ordered))).hexdigest()
                cut=used_profiles.setdefault(str(effective),{"synopsis":{},"metadata":{}})
                for candidate in ordered:
                    cut["synopsis"][candidate]=original[candidate]
                    cut["metadata"][candidate]=added[candidate]
                scoped_profiles[store_id]=[effective,ordered]
                assert cue not in ranks and cue_synopsis not in ranks
                ranks[cue]=[store_id,query[1]]
                ranks[cue_synopsis]=[store_id,exact[1]]
                key=sha256(("typed-store-v1:"+cue_synopsis).encode("ascii")).hexdigest()
                assert key not in controls
                controls[key]={"canonical_name":canonical[0],"registry":local}
                assert ids[canonical[0]]==view["target"]
                ready.append({"body":cue,"verbatim":cue_synopsis,"typed":key,"target":view["target"],"width":len(ordered)})
            labels[case]={"block":block,"pair":ready,"witness":record.get("registered_role_disjoint_witness",False)}
        for name,data in scoped_profiles.items():
            pool=used_profiles.setdefault("store_keys",{})
            assert pool.setdefault(name,data)==data
    assert not no_profile
    assert len(labels)==353 and len(ranks)==len(labels)*4 and len(controls)==len(labels)*2
    PRIVATE.mkdir(mode=0o700)
    parts={"rank-inputs.json.gz":{"requests":ranks,"stores":used_profiles["store_keys"],"profiles":{key:value for key,value in used_profiles.items() if key!="store_keys"}},
           "typed-inputs.json.gz":controls,"labels.json.gz":labels}
    digests={name:lex.write_new(PRIVATE/name,blob,compressed=True) for name,blob in parts.items()}
    lex.write_new(ROOT/"preparation-receipt.json",{"lock_sha256":lex.digest(LOCK),"scoped_projection_sha256":digests,
                   "writer_membership_fixed":True,"candidate_asof_profiles_missing":dict(no_profile),
                   "unique_scoped_store_cutoff_populations":len(used_profiles["store_keys"]),
                   "projected_development_cases":len(labels)})


def registered_projection(lex,name):
    lock=check(lex)
    prep_path=ROOT/"preparation-receipt.json"
    prep=lex.read(prep_path)
    assert prep["lock_sha256"]==lex.digest(LOCK)
    file=PRIVATE/name
    assert lex.digest(file)==prep["scoped_projection_sha256"][name]
    return lex.read_gzip(file)


def seal(lex,kind,path):
    lex.write_new(ROOT/(kind+"-seal.json"),{"lock_sha256":lex.digest(LOCK),
                   "preparation_sha256":lex.digest(ROOT/"preparation-receipt.json"),"bytes_sha256":lex.digest(path)})


def typed(lex):
    inputs=registered_projection(lex,"typed-inputs.json.gz")
    found={key:([row["registry"][row["canonical_name"]]] if row["canonical_name"] in row["registry"] else [])
           for key,row in inputs.items()}
    output=PRIVATE/"typed-results.json.gz"
    lex.write_new(output,found,compressed=True)
    seal(lex,"typed",output)


def local_index(lex):
    code=dedent(inspect.getsource(lex.Index.__init__))
    original='len(ids) >= max(DEPTHS)'
    assert code.count(original)==1
    namespace=dict(vars(lex))
    exec(compile(code.replace(original,"len(ids) >= 1"),"store-width-BM25-index","exec"),namespace)
    return type("StoreIndex",(lex.Index,),{"__init__":namespace["__init__"]})


def fixture(lex):
    cls=local_index(lex)
    bank={"a":[["target","literal","tool"]],"z":[["neighbor","example","fixture"]]}
    result=cls(bank).retrieve(["target","literal","tool"])
    assert result["exact"]==["a"] and all(result[method]==["a","z"] for method in METHODS)


def rank(lex):
    inputs=registered_projection(lex,"rank-inputs.json.gz")
    cls=local_index(lex)
    indexes={}
    results={}
    for request,(scope,words) in inputs["requests"].items():
        cut,ordered=inputs["stores"][scope]
        width=len(ordered)
        if scope not in indexes:
            features=inputs["profiles"][str(cut)]
            stores={}
            for arm in INTERFACES:
                start=perf_counter_ns()
                stores[arm]=[cls({key:features[arm][key] for key in ordered}),(perf_counter_ns()-start)/1e6]
            indexes[scope]=stores
        found={}
        for arm in INTERFACES:
            index,build_ms=indexes[scope][arm]
            start=perf_counter_ns()
            chosen=index.retrieve(words)
            found[arm]={"result":chosen,"time_ms":(perf_counter_ns()-start)/1e6}
        exact=found["synopsis"]["result"]["exact"]
        assert width>0
        results[request]={"width":width,"exact_registry":exact,"ranks":found}
    output=PRIVATE/"lexical-results.json.gz"
    cost={scope:{arm:step[1] for arm,step in indices.items()} for scope,indices in indexes.items()}
    lex.write_new(output,{"results":results,"cpu_build_ms":cost},compressed=True)
    seal(lex,"lexical",output)


def verified_outputs(lex,kind,name):
    sealed=lex.read(ROOT/(kind+"-seal.json"))
    path=PRIVATE/name
    assert sealed["lock_sha256"]==lex.digest(LOCK)
    assert sealed["preparation_sha256"]==lex.digest(ROOT/"preparation-receipt.json")
    assert sealed["bytes_sha256"]==lex.digest(path)
    return lex.read_gzip(path),sealed["bytes_sha256"]


def score(lex,out):
    rank_pack,rank_sha=verified_outputs(lex,"lexical","lexical-results.json.gz")
    exact_typed,typed_sha=verified_outputs(lex,"typed","typed-results.json.gz")
    labels=registered_projection(lex,"labels.json.gz")
    ranks=rank_pack["results"]
    assert {view[lane] for row in labels.values() for view in row["pair"] for lane in ("body","verbatim")}==set(ranks)
    assert {view["typed"] for row in labels.values() for view in row["pair"]}==set(exact_typed)
    results={}
    for block in RELEASES:
        cases=[row["pair"] for row in labels.values() if row["block"]==block]
        widths=Counter(view["width"] for pair in cases for view in pair)
        sizes=[view["width"] for pair in cases for view in pair]
        metrics={}
        for lane in ("body","verbatim"):
            cells={arm:{method:{str(k):Counter() for k in DEPTHS} for method in METHODS} for arm in INTERFACES}
            raw_timing={arm:[] for arm in INTERFACES}
            for pair in cases:
                for view in pair:
                    assert ranks[view[lane]]["width"]==view["width"]
                for arm in INTERFACES:
                    items=[ranks[view[lane]]["ranks"][arm] for view in pair]
                    raw_timing[arm].extend(item["time_ms"] for item in items)
                    for method in METHODS:
                        orders=[item["result"][method] for item in items]
                        assert all(len(order)==len(set(order))==min(view["width"],128) for order,view in zip(orders,pair,strict=True))
                        for k in DEPTHS:
                            good=[view["target"] in order[:k] for order,view in zip(orders,pair,strict=True)]
                            cells[arm][method][str(k)].update({"early":good[0],"late":good[1],"joint":all(good)})
            metrics[lane]={"counts":cells,"warmed_retrieval_ms":{arm:lex.interval_ms(samples) for arm,samples in raw_timing.items()}}
        parity_typed=sum(all(exact_typed[view["typed"]]==[view["target"]] for view in pair) for pair in cases)
        parity_index=sum(all(ranks[view["verbatim"]]["exact_registry"]==[view["target"]] for view in pair) for pair in cases)
        results[block]={"paired_cases":len(cases),"scoped_width_histogram":{str(w):n for w,n in widths.items()},
                        "width_summary":{"min":min(sizes),"max":max(sizes),**lex.interval_ms(sizes)},
                        "exact_typed_joint":parity_typed,"exact_verbatim_joint":parity_index,
                        "body_and_verbatim_ranked_association":metrics}
    prep=lex.read(ROOT/"preparation-receipt.json")
    lex.write_new(out,{"protocol":check(lex)["protocol"],"aggregate_script_sha256":lex.digest(Path(__file__)),
        "sealed_rank_sha256":rank_sha,"sealed_typed_sha256":typed_sha,"prepared_profile_sha256":lex.digest(ROOT/"preparation-receipt.json"),
        "results":results,"source_and_model_scope":"Text-only CPU lexical search restricted to common writer-context candidates. Measured registered opaque-address support. An exact typed control checks address presence. Version resolution, withheld views and unknown or ambiguous rejection remain outside this cohort.",
        "unique_scoped_stores":prep["unique_scoped_store_cutoff_populations"],"modeled_source_rev_versions":0,"natural_evaluation_opened":0,
        "build_ms":{arm:lex.interval_ms([x[arm] for x in rank_pack["cpu_build_ms"].values()]) for arm in INTERFACES}})


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","freeze","prepare","typed","rank","score"))
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=parser.parse_args()
    _,lex,roster=apis()
    if args.stage=="fixture":
        fixture(lex)
    elif args.stage=="freeze":
        freeze(lex,roster)
    elif args.stage=="prepare":
        prepare(lex,roster)
    elif args.stage=="typed":
        typed(lex)
    elif args.stage=="rank":
        rank(lex)
    else:
        score(lex,args.output)


if __name__=="__main__":
    main()
