#!/usr/bin/env python3
"""Sealed MPS retrieval on the balanced opposing-role development stores."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
BALANCED=BASE/"debian_store_balanced_role_rerender"
DENSE=BASE/"debian_gtr_dense_scout"
PRIVATE=ROOT/"restricted"
DESIGN=ROOT/"balanced-dense-run-lock.json"
EXECUTION=ROOT/"execution-lock.json"
DESIGN_SHA="5495591b078e37ab14518e7d01ee6189d0cec8904f260d62554d4900ac7a094a"
RERENDER_SOURCE="dfb684e576372eec1cb89360d29a76fe40ef965f3ec3a5a2a38b5c1357b83e9b"
COMPARISONS=("lexical","dense","hybrid")
STATIC=("neutral","rarity","generic_lexical","generic_dense","generic_hybrid")
DEPTHS=(1,4,16,64)


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def apis():
    balanced=load("balanced_source",BALANCED/"balanced_rerender.py")
    store,lex,roster,_=balanced.dependencies()
    design=lex.read(DESIGN)
    dense_source=DENSE/"dense_scout.py"
    assert lex.digest(dense_source)=="7b7b52c23eb2c45f9997fcb4eee1eb07241a2e39d403d2d312c1da8daba20d65"
    assert lex.digest(DESIGN)==DESIGN_SHA
    assert lex.digest(BALANCED/"balanced_rerender.py")==RERENDER_SOURCE
    dense=load("frozen_gtr",dense_source)
    return balanced,store,lex,dense,design


def check_custody(lex,design):
    for filename,key in (
        ("source-gate.json","locked_source_gate_sha256"),("preparation-receipt.json","locked_preparation_sha256"),
        ("lexical-seal.json","locked_lexical_seal_sha256"),("typed-seal.json","locked_typed_seal_sha256"),
        ("aggregate-receipt.json","locked_cpu_aggregate_sha256")):
        assert lex.digest(BALANCED/filename)==design["custody"][key]
    assert lex.read(BALANCED/"source-gate.json")["source_support_gate_pass"]
    prepare=lex.read(BALANCED/"preparation-receipt.json")
    assert prepare["common_store_order_frozen"] and prepare["opposing_labels_not_visible_to_ranker"]


def blind_projection(balanced,lex,design):
    filename="blind-inputs.json.gz"
    assert lex.digest(BALANCED/"restricted"/filename)==design["custody"]["locked_blind_rank_input_sha256"]
    return balanced.projection(lex,filename)


def freeze(store,lex,dense,balanced,design,assets):
    import torch
    import transformers

    assert not EXECUTION.exists() and not PRIVATE.exists()
    check_custody(lex,design)
    encoder=dense.verify_assets(lex,assets)
    assert encoder==design["encoder_model"]
    assert lex.digest(assets/"assets.json")==design["encoder_assets_manifest_sha256"]
    baseline=lex.read(DENSE/"run-lock.json")["runtime"]
    assert baseline["device"]=="mps" and baseline["torch"]==torch.__version__
    assert baseline["transformers"]==transformers.__version__ and baseline["numpy"]==np.__version__
    assert baseline["python"]==platform.python_version()
    readiness=cpu_preflight(store,lex,dense,balanced,design)
    lex.write_new(ROOT/"cpu-fixture-receipt.json",readiness)
    lock={"protocol":"kam-ld06-debian-paired-opposing-role-dense-mps-execution-v1",
        "registered_comparison_sha256":DESIGN_SHA,"runner_sha256":lex.digest(Path(__file__)),
        "execution_device":"mps","candidate_batch":128,"query_encode_batch":64,
        "query_and_passage_deduplication":"SHA-256 keyed exact UTF-8 joined frozen words, verified equality for duplicate keys and fixed predeclared lengths/token policy.",
        "runtime":{"python":baseline["python"],"numpy":baseline["numpy"],"transformers":baseline["transformers"],"torch":baseline["torch"]},
        "timing":"All arms timed against the same warm local feature bank and store. Live query tokenization and synchronized forward for dense and hybrid. Rotate arm order for 12 hash-preordered authored requests per cutoff after two excluded warmups. Report profile rebuild separately and no encoded query cache in these timed calls.",
        "cpu_fixture_receipt_sha256":lex.digest(ROOT/"cpu-fixture-receipt.json"),
        "scoring_arms":list(COMPARISONS),"invariance_arms":list(STATIC),"depths":list(DEPTHS),
    }
    lex.write_new(EXECUTION,lock)


def full_indexes(store,lex,dense,data):
    cls=store.local_index(lex)
    full=dense.full_ranker(lex)
    records={}
    for scope,info in data["stores"].items():
        cap=info["cutoff"]
        order=info["permuted_candidates"]
        ids=sorted(order)
        assert len(ids)==len(set(ids))
        profiles=data["profiles"][str(cap)]["metadata"]
        records[scope]=(cls({cid:profiles[cid] for cid in ids}),cap,ids)
    return records,full


def top_ids(ids,order):
    return [ids[i] for i in order[:128]]


def cpu_preflight(store,lex,dense,balanced,design):
    balanced.fixture(store,lex)
    dense.fixture(lex)
    data=blind_projection(balanced,lex,design)
    reference,_=balanced.sealed(lex,"lexical","ranks.json.gz")
    assert set(data["queries"])==set(reference)
    pools,full=full_indexes(store,lex,dense,data)
    generic_cache={}
    for qid,(scope,words) in data["queries"].items():
        index,_,ids=pools[scope]
        bench=reference[qid]
        assert bench["scope"]==scope
        assert top_ids(ids,full(index,words))==bench["authored_metadata"]
        if scope not in generic_cache:
            generic_cache[scope]=top_ids(ids,full(index,list(balanced.GENERIC)))
        assert generic_cache[scope]==bench["generic_metadata"]
        visible=data["stores"][scope]
        assert bench["neutral_permutation_first"]==visible["permuted_candidates"]
        assert bench["crossfit_rarity"]==sorted(ids,key=lambda cid:(visible["crossfit_counts"][cid],cid))
    return {"generated_cpu_balanced_and_fusion_fixtures_passed":True,
            "historical_lexical_top128_matching_requests":len(reference),
            "common_rank_invariance_checked_store_count":len(generic_cache),"scorer_labels_accessed":False}


def execution_check(lex):
    lock=lex.read(EXECUTION)
    assert lock["registered_comparison_sha256"]==DESIGN_SHA and lock["runner_sha256"]==lex.digest(Path(__file__))
    assert lock["cpu_fixture_receipt_sha256"]==lex.digest(ROOT/"cpu-fixture-receipt.json")
    return lock


def gather_texts(data):
    def text_key(text):
        return sha256(text.encode("utf-8")).hexdigest()
    bank,per_store={},{}
    for scope,store in data["stores"].items():
        cut=store["cutoff"]
        scoped=data["profiles"][str(cut)]["metadata"]
        ids=sorted(store["permuted_candidates"])
        keys=[]
        for cid in ids:
            text=" ".join(scoped[cid][0])
            key=text_key(text)
            assert text==bank.setdefault(key,text)
            keys.append(key)
        per_store[scope]=(ids,keys)
    queries={}
    query_map={}
    for qid,(_,words) in data["queries"].items():
        text=" ".join(words)
        key=text_key(text)
        assert text==queries.setdefault(key,text)
        query_map[qid]=key
    return bank,per_store,queries,query_map


def query_cache(gtr,queries,batch):
    keys=sorted(queries,key=lambda key:(len(queries[key].split()),key))
    vectors=gtr.torch.cat([gtr.encode([queries[key] for key in keys[start:start+batch]])
                            for start in range(0,len(keys),batch)])
    assert tuple(vectors.shape)==(len(keys),768)
    return vectors,{key:i for i,key in enumerate(keys)}


def cosine_orders(gtr,q,keys):
    with gtr.torch.inference_mode():
        scores=(q @ keys.T).cpu().numpy()
    assert np.isfinite(scores).all()
    return np.argsort(-scores,axis=1,kind="stable")


def bench_times(dense,lex,data,pools,full,vectors,gtr):
    by_cut=defaultdict(list)
    for qid,(scope,words) in sorted(data["queries"].items()):
        by_cut[data["stores"][scope]["cutoff"]].append((qid,scope,words))
    out={}
    for cutoff,requests in sorted(by_cut.items()):
        measurements={arm:[] for arm in COMPARISONS}
        assert len(requests)>14
        for i,(_,scope,words) in enumerate(requests[:14]):
            index,cut,ids=pools[scope]
            assert cut==cutoff
            search=dense.Search(gtr,ids,vectors[scope],index,full)
            for arm in COMPARISONS[i%3:]+COMPARISONS[:i%3]:
                _,ms=dense.measured(gtr,lambda:search.search([words],[arm]))
                if i>=2:
                    measurements[arm].append(ms)
        out[str(cutoff)]={arm:lex.interval_ms(steps) for arm,steps in measurements.items()}
    return out


def rank(store,lex,dense,balanced,design,assets):
    import torch
    import transformers

    lock=execution_check(lex)
    assert lock["execution_device"]=="mps" and torch.backends.mps.is_available()
    assert lock["runtime"]["torch"]==torch.__version__ and lock["runtime"]["transformers"]==transformers.__version__
    assert os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1"
    assert os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    check_custody(lex,design)
    assert dense.verify_assets(lex,assets)==design["encoder_model"]
    assert lex.digest(assets/"assets.json")==design["encoder_assets_manifest_sha256"]
    data=blind_projection(balanced,lex,design)
    t=perf_counter_ns()
    gtr=dense.GTR(assets/"model","mps")
    gtr.sync()
    loading=(perf_counter_ns()-t)/1e6
    (pools,full),build=dense.measured(None,lambda:full_indexes(store,lex,dense,data))
    (passages,by_pool,queries,query_map),planner=dense.measured(None,lambda:gather_texts(data))
    (pooled,pass_rows),encode=dense.measured(gtr,lambda:dense.candidate_cache(gtr,passages,by_pool,lock["candidate_batch"]))
    generic_text=" ".join(balanced.GENERIC)
    generic=sha256(generic_text.encode("utf-8")).hexdigest()
    assert queries.setdefault(generic,generic_text)==generic_text
    (qrows,indices),query_ms=dense.measured(gtr,lambda:query_cache(gtr,queries,lock["query_encode_batch"]))
    def rematerialize():
        return {scope:pooled[torch.tensor([pass_rows[key] for key in keys],device="mps")]
                for scope,(_,keys) in by_pool.items()}
    vectors,materialization=dense.measured(gtr,rematerialize)
    by_scope=defaultdict(list)
    for qid,(scope,words) in data["queries"].items():
        by_scope[scope].append((qid,words))
    output={}
    for scope,group in by_scope.items():
        index,cutoff,ids=pools[scope]
        assert ids==by_pool[scope][0]
        bank=vectors[scope]
        qtensor=qrows[torch.tensor([indices[query_map[key]] for key,_ in group]+[indices[generic]],device="mps")]
        scores=cosine_orders(gtr,qtensor,bank)
        generic_l=full(index,list(balanced.GENERIC))
        generic_d=scores[-1]
        generic_h=dense.rank_rrf(generic_l,generic_d)
        info=data["stores"][scope]
        fixed={"neutral":info["permuted_candidates"],"rarity":sorted(ids,key=lambda cid:(info["crossfit_counts"][cid],cid)),
               "generic_lexical":top_ids(ids,generic_l),"generic_dense":top_ids(ids,generic_d),"generic_hybrid":top_ids(ids,generic_h)}
        for (qid,words),dense_rank in zip(group,scores[:-1],strict=True):
            lexical=full(index,words)
            hybrid=dense.rank_rrf(lexical,dense_rank)
            output[qid]={"scope":scope,"cutoff":cutoff,
                "lexical":top_ids(ids,lexical),"dense":top_ids(ids,dense_rank),"hybrid":top_ids(ids,hybrid),**fixed}
    assert set(output)==set(data["queries"])
    timing=bench_times(dense,lex,data,pools,full,vectors,gtr)
    cold={"model_load_ms":loading,"metadata_local_cpu_index_build_ms":build,"hash_text_preparation_ms":planner,
        "candidate_encoding_ms":encode,"candidate_cache_materialization_ms":materialization,"query_encoding_ms":query_ms,
        "distinct_candidate_texts":len(passages),"distinct_query_texts_including_generic":len(queries),"candidate_instances":sum(len(ids) for ids,_ in by_pool.values())}
    PRIVATE.mkdir(mode=0o700)
    raw=PRIVATE/"ranks.json.gz"
    digest=lex.write_new(raw,{"requests":output,"cold":cold,"warm":timing},compressed=True)
    lex.write_new(ROOT/"rank-seal.json",{"raw_rank_and_timing_sha256":digest,"execution_lock_sha256":lex.digest(EXECUTION),
        "comparison_design_sha256":DESIGN_SHA,"no_scorer_labels_read":True})


def contains(ranks,views,method,k):
    return all(view["candidate"] in ranks[view["query"]][method][:k] for view in views)


def score(lex,balanced,design,out):
    lock=execution_check(lex)
    seal=lex.read(ROOT/"rank-seal.json")
    path=PRIVATE/"ranks.json.gz"
    assert seal["raw_rank_and_timing_sha256"]==lex.digest(path) and seal["execution_lock_sha256"]==lex.digest(EXECUTION)
    assert seal["comparison_design_sha256"]==DESIGN_SHA and seal["no_scorer_labels_read"]
    frozen=lex.read_gzip(path)
    ranks=frozen["requests"]
    check_custody(lex,design)
    lexical,_=balanced.sealed(lex,"lexical","ranks.json.gz")
    typed,_=balanced.sealed(lex,"typed","typed-results.json.gz")
    assert lex.digest(BALANCED/"restricted/labels.json.gz")==design["custody"]["locked_scorer_label_sha256"]
    labels=balanced.projection(lex,"labels.json.gz")
    assert set(ranks)==set(lexical)=={v["query"] for case in labels.values() for lane in case["roles"].values() for v in lane}
    fields={"lexical":"authored_metadata","neutral":"neutral_permutation_first","rarity":"crossfit_rarity","generic_lexical":"generic_metadata"}
    for qid,record in ranks.items():
        expected=lexical[qid]
        assert record["scope"]==expected["scope"]
        assert all(record[k]==expected[v] for k,v in fields.items())
    n_cases=Counter()
    controls=Counter()
    across={}
    effects={}
    comparisons={}
    for case in labels.values():
        block=case["block"]
        roles=case["roles"]
        a,b=roles["first"],roles["opposing"]
        assert [x["scope"] for x in a]==[x["scope"] for x in b]
        assert all(x["candidate"]!=y["candidate"] for x,y in zip(a,b,strict=True))
        assert all(typed[view["typed"]]==view["candidate"] for role in roles.values() for view in role)
        n_cases[block]+=1
        controls[block]+="unchanged" in roles
        mapped=across.setdefault(block,{arm:{str(k):Counter() for k in DEPTHS} for arm in (*COMPARISONS,*STATIC)})
        comp=comparisons.setdefault(block,{f"{method}_vs_lexical":Counter() for method in ("dense","hybrid")})
        primary={}
        for arm,by_depth in mapped.items():
            if arm in STATIC:
                assert all(ranks[x["query"]][arm]==ranks[y["query"]][arm] for x,y in zip(a,b,strict=True))
            for key,counts in by_depth.items():
                k=int(key)
                left,right=contains(ranks,a,arm,k),contains(ranks,b,arm,k)
                both=left and right
                counts.update({"first_both_dates":left,"opposing_both_dates":right,"both_roles_both_dates":both})
                if "unchanged" in roles:
                    counts["anchored_stable_control_both_dates"]+=contains(ranks,roles["unchanged"],arm,k)
                if k==1:
                    primary[arm]=both
                    if arm in STATIC:
                        assert not both
        for name in ("dense","hybrid"):
            baseline,model=primary["lexical"],primary[name]
            lane=("both" if model else "lexical_only") if baseline else ("model_only" if model else "neither")
            comp[f"{name}_vs_lexical"][lane]+=1
    for block,n in n_cases.items():
        assert n==design["paired_source_support"][block]["opposing_cue_pairs"]
        assert controls[block]==design["paired_source_support"][block]["stable_direct_controls"]
        for name in ("dense","hybrid"):
            paired=comparisons[block][f"{name}_vs_lexical"]
            assert sum(paired.values())==n
            effects.setdefault(name,{})[block]=100*(paired["model_only"]-paired["lexical_only"])/n
        assert across[block]["lexical"]["1"]["both_roles_both_dates"]=={"discovery":21,"late_role_purged":35}[block]
    out_of_block={name:values["late_role_purged"]-values["discovery"] for name,values in effects.items()}
    lex.write_new(out,{"protocol":lock["protocol"],"comparison_design_sha256":DESIGN_SHA,"execution_lock_sha256":lex.digest(EXECUTION),
        "rank_and_timing_sha256":seal["raw_rank_and_timing_sha256"],"cases_by_block":n_cases,
        "exact_typed_opposing_pair_parity":n_cases,"exact_typed_stable_unchanged_parity":controls,
        "existing_lexical_top128_and_invariant_lists_replayed":len(ranks),
        "ranked_support":across,"primary_paired_outcomes":comparisons,
        "primary_delta_percentage_points_vs_metadata_lexical":effects,
        "late_minus_discovery_primary_delta_percentage_points":out_of_block,
        "cold_build_and_encoding_ms":frozen["cold"],"warmed_batch_one_ms_by_cutoff":frozen["warm"],
        "scope":"Offline local process. Address association only against shared metadata authorship, held-out semantic uniqueness remains unreviewed. Descriptive paired blocks; zero natural evaluation, weights updates or new source downloads."})


def main():
    assert __debug__
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","rank","score"))
    p.add_argument("--assets",type=Path,default=BASE/"gtr_base_assets")
    p.add_argument("--output",type=Path,default=ROOT/"balanced-dense-aggregate.json")
    args=p.parse_args()
    balanced,store,lex,dense,design=apis()
    if args.stage=="freeze":
        freeze(store,lex,dense,balanced,design,args.assets)
    elif args.stage=="rank":
        rank(store,lex,dense,balanced,design,args.assets)
    else:
        score(lex,balanced,design,args.output)


if __name__=="__main__":
    main()
