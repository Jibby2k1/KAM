#!/usr/bin/env python3
"""Label-free batch-one exact query-embedding reuse on the frozen balanced stream."""
import argparse
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np


ROOT=Path(__file__).resolve().parent
PRIOR=ROOT.parent/"debian_balanced_dense_prospective"
LOCK=ROOT/"run-lock.json"
PRIVATE=ROOT/"restricted"
CAPS=(64,256,1024)
PRIMARY=256
N=724
PROTOCOL_PINS={
    "run_balanced_dense.py":"51ef5903202dc8ec3ed46337b6e39e36c583bc65dc765c3ed2936dc6eb410317",
    "rank-seal.json":"2161395a2cfb73f1dd3ca4fe620f053eda87ca51283f2163f60376672d39d4ed",
    "execution-lock.json":"fedd830d0b76b1912eea69d8e286be2ed3e7f78949a8557a32e85623eb22e1a8",
    "balanced-dense-aggregate.json":"62d7dca9e3d7961cb979ba30f992743aa2a67f1a9b4ae8a5d3702bd729c46cf4",
}


def apis():
    spec=importlib.util.spec_from_file_location("frozen_balanced_dense",PRIOR/"run_balanced_dense.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    balanced,store,lex,dense,design=old.apis()
    for file,expected in PROTOCOL_PINS.items():
        assert lex.digest(PRIOR/file)==expected
    return old,balanced,store,lex,dense,design


class Cache:
    def __init__(self,capacity,numeric_envelope):
        assert capacity>0
        self.limit=capacity
        self.numeric=numeric_envelope
        self.storage=OrderedDict()
        self.evictions=0
        self.peak=0

    def key(self,text):
        return sha256(self.numeric+text.encode("utf-8")).digest()

    def fetch(self,text,encode):
        key=self.key(text)
        if key in self.storage:
            retained,features=self.storage.pop(key)
            assert retained==text
            self.storage[key]=(retained,features)
            return features,True
        features=encode(text)
        self.storage[key]=(text,features)
        if len(self.storage)>self.limit:
            self.storage.popitem(last=False)
            self.evictions+=1
        self.peak=max(self.peak,len(self.storage))
        return features,False


def fixture(dense,lex):
    first=Cache(2,b"envelope-one")
    separate=Cache(2,b"envelope-two")
    encode=lambda x:tuple(x)
    assert first.key("identical text")!=separate.key("identical text")
    assert first.fetch("a",encode)==(("a",),False)
    assert first.fetch("b",encode)==(("b",),False)
    assert first.fetch("a",encode)==(("a",),True)
    assert first.fetch("A",encode)==(("A",),False)
    assert first.fetch("b",encode)==(("b",),False)
    assert first.evictions==2 and first.peak==2
    ordered=np.arange(5)
    reverse=ordered[::-1]
    order,weights=fusion(ordered,reverse)
    assert np.array_equal(order,dense.rank_rrf(ordered,reverse)) and np.isfinite(weights).all()
    dense.fixture(lex)


def freeze(old,balanced,store,lex,dense,design):
    assert not LOCK.exists() and not PRIVATE.exists()
    fixture(dense,lex)
    runtime=lex.read(PRIOR/"execution-lock.json")["runtime"]
    envelope={
        "model_revision":design["encoder_model"]["revision"],"model_files":design["encoder_model"]["files"],
        "encoder_assets_manifest_sha256":design["encoder_assets_manifest_sha256"],
        "encoder_runner_sha256":lex.digest(old.DENSE/"dense_scout.py"),
        "dtype":"float32","device":"mps","query_batch_size":1,"masked_normalized_mean_pool":"same frozen GTR code",
        "exact_tokenizer_input":"UTF-8 of space-joined frozen input tokens; no extra normalization",
        "torch_numpy_python_transformers":runtime,"mps_fallback":False,
    }
    lex.write_new(LOCK,{"protocol":"kam-ld06-debian-balanced-batch-one-query-embedding-cache-v1",
        "code_sha256":lex.digest(Path(__file__)),"earlier_ranking_pins":PROTOCOL_PINS,
        "source_blind_input_sha256":design["custody"]["locked_blind_rank_input_sha256"],
        "request_count":N,"numeric_envelope":envelope,"numeric_envelope_sha256":sha256(lex.packed(envelope)).hexdigest(),
        "method":"Cache exact batch-one GTR query vectors against immutable warm candidate features. Use bounded LRU keyed on exact tokenizer input and complete fixed numeric envelope. Reuse is local within the sequence and does not change candidate lookup, lexical ranking or dense/fused full output.",
        "scope":"Four already available development cutoffs. Order by signed cutoff then stable opaque request ID within cutoff. Includes all 724 sealed authored-role/unchanged-control requests without opening their labels. Sequence is an ordered replay, not a record of deployment traffic.",
        "timed_primary_capacity":PRIMARY,"count_only_capacity_sensitivity":list(CAPS),
        "screen_alignment":"Run MPS only if offline primary count shows >=20 percent exact text hits.",
        "timing":"Three independently reset chronological streams per arm, rotate arm execution order. Candidate feature bank retained across live and cached arms. Each batch-one request runs full dense and hybrid ranking, including query text construction, encoding or cache lookup, synchronized scoring/ranking and both ranked lists; verification hashes outside the timed query. Cache misses and hits reported separately. Input-shape warmup excluded and no warmup inserts a cache item.",
        "gates":"All 724+724 query embeddings, dense scores, fused scores, and whole dense and hybrid rank orders must reproduce bitwise across live/cache within each pair, including every hit and miss. Historical batch-encoded route list agreement is separately reported at depth 128.",
        "no_labels_or_test_data_access":True})


def check(lex):
    lock=lex.read(LOCK)
    assert lock["code_sha256"]==lex.digest(Path(__file__)) and lock["earlier_ranking_pins"]==PROTOCOL_PINS
    assert lock["numeric_envelope_sha256"]==sha256(lex.packed(lock["numeric_envelope"])).hexdigest()
    return lock


def stream(old,balanced,lex,design,lock):
    assert design["custody"]["locked_blind_rank_input_sha256"]==lock["source_blind_input_sha256"]
    inputs=old.blind_projection(balanced,lex,design)
    order=sorted(inputs["queries"],key=lambda qid:(inputs["stores"][inputs["queries"][qid][0]]["cutoff"],qid))
    assert len(order)==N and len(set(order))==N
    return inputs,order


def scan_sequence(old,balanced,lex,design):
    lock=check(lex)
    inputs,order=stream(old,balanced,lex,design,lock)
    ranks={}
    for cap in CAPS:
        cache=Cache(cap,bytes.fromhex(lock["numeric_envelope_sha256"]))
        by_cut=defaultdict(Counter)
        for qid in order:
            scope,words=inputs["queries"][qid]
            _,hit=cache.fetch(" ".join(words),lambda _:None)
            cut=inputs["stores"][scope]["cutoff"]
            by_cut[str(cut)][("hits" if hit else "misses")]+=1
        ranks[str(cap)]={"hits":sum(c.get("hits",0) for c in by_cut.values()),
           "misses":sum(c.get("misses",0) for c in by_cut.values()),"evictions":cache.evictions,"peak_cached_texts":cache.peak,
           "by_cutoff":dict(by_cut)}
    threshold=5*ranks[str(PRIMARY)]["hits"]>=N
    lex.write_new(ROOT/"count-receipt.json",{"run_lock_sha256":lex.digest(LOCK),"stream_order_sha256":sha256(lex.packed(order)).hexdigest(),
        "exact_unique_query_texts":len({" ".join(inputs["queries"][qid][1]) for qid in order}),
        "counts_for_each_capacity":ranks,"mps_value_screen_pass":threshold,"labels_read":False})


def fusion(lexical,dense):
    n=len(lexical)
    shares=1/(60+np.arange(1,n+1,dtype=np.float64))
    x=np.empty(n,dtype=np.float64)
    x[lexical]=shares
    x[dense]+=shares
    return np.argsort(-x,kind="stable"),x


def projections(scope,words,vectors,indexes,full,gtr,cache):
    text=" ".join(words)
    if cache is None:
        q,hit=gtr.encode([text]),False
    else:
        q,hit=cache.fetch(text,lambda x:gtr.encode([x]))
    ids=indexes[scope][2]
    cpu_index=indexes[scope][0]
    assert q.shape==(1,768)
    with gtr.torch.inference_mode():
        raw=(q @ vectors[scope].T).cpu().numpy()[0]
    assert np.isfinite(raw).all()
    d=np.argsort(-raw,kind="stable")
    lexical=full(cpu_index,words)
    h,fused=fusion(lexical,d)
    return q,hit,raw,fused,ids,d,h,lexical


def run(lex,gtr,inputs,order,idx,full,vectors,lock,old_ranks,mode):
    cache=Cache(PRIMARY,bytes.fromhex(lock["numeric_envelope_sha256"])) if mode=="cached" else None
    timings=defaultdict(list)
    obs={}
    common=Counter()
    count=Counter()
    for qid in order:
        scope,words=inputs["queries"][qid]
        gtr.sync()
        t=perf_counter_ns()
        q,hit,dscore,hscore,ids,dlist,hlist,llist=projections(scope,words,vectors,idx,full,gtr,cache)
        dense_names=[ids[i] for i in dlist]
        hybrid_names=[ids[i] for i in hlist]
        gtr.sync()
        ms=(perf_counter_ns()-t)/1e6
        timings["all"].append(ms)
        timings["hit" if hit else ("live" if cache is None else "miss")].append(ms)
        cut=str(inputs["stores"][scope]["cutoff"])
        timings["cutoff_"+cut].append(ms)
        count["hits"]+=hit
        count["misses"]+=not hit
        previous=old_ranks[qid]
        assert [ids[i] for i in llist[:128]]==previous["lexical"]
        common["historical_dense_top128_equal"]+=dense_names[:128]==previous["dense"]
        common["historical_hybrid_top128_equal"]+=hybrid_names[:128]==previous["hybrid"]
        qbytes=q.detach().cpu().numpy().tobytes()
        obs[qid]={"query_embedding":sha256(qbytes).hexdigest(),
                  "dense_score":sha256(dscore.tobytes()).hexdigest(),"hybrid_score":sha256(hscore.tobytes()).hexdigest(),
                  "dense_order":sha256(lex.packed(dense_names)).hexdigest(),"hybrid_order":sha256(lex.packed(hybrid_names)).hexdigest()}
    assert len(obs)==N and count["hits"]+count["misses"]==N
    stats={"total_synchronized_request_ms":sum(timings["all"]),"latency":{k:lex.interval_ms(v) for k,v in timings.items()},
           "hits":count["hits"],"misses":count["misses"],"evictions":cache.evictions if cache else 0,
           "peak_cached_embeddings":cache.peak if cache else 0,"historical_batch_encoded_rank_parity":{k:common[k] for k in sorted(common)},
           "result_tracks":2}
    return stats,obs


def execute(old,balanced,store,lex,dense,design,assets):
    import torch
    import transformers

    lock=check(lex)
    count_path=ROOT/"count-receipt.json"
    screen=lex.read(count_path)
    assert screen["run_lock_sha256"]==lex.digest(LOCK) and screen["mps_value_screen_pass"]
    assert not PRIVATE.exists() and torch.backends.mps.is_available()
    assert os.getenv("HF_HUB_OFFLINE")=="1" and os.getenv("TRANSFORMERS_OFFLINE")=="1"
    assert os.getenv("PYTORCH_ENABLE_MPS_FALLBACK","0")=="0"
    typed=lock["numeric_envelope"]["torch_numpy_python_transformers"]
    assert typed["torch"]==torch.__version__ and typed["transformers"]==transformers.__version__
    assert dense.verify_assets(lex,assets)==design["encoder_model"]
    assert lex.digest(assets/"assets.json")==design["encoder_assets_manifest_sha256"]
    inputs,order=stream(old,balanced,lex,design,lock)
    assert sha256(lex.packed(order)).hexdigest()==screen["stream_order_sha256"]
    historical=PRIOR/"restricted/ranks.json.gz"
    assert lex.digest(historical)==lex.read(PRIOR/"rank-seal.json")["raw_rank_and_timing_sha256"]
    prior=lex.read_gzip(historical)["requests"]
    t=perf_counter_ns()
    gtr=dense.GTR(assets/"model","mps")
    gtr.sync()
    model_ms=(perf_counter_ns()-t)/1e6
    (idx,full),cpu_index_ms=dense.measured(None,lambda:old.full_indexes(store,lex,dense,inputs))
    (texts,by_scope,_,_),planner=dense.measured(None,lambda:old.gather_texts(inputs))
    (embedded,rows),encode_ms=dense.measured(gtr,lambda:dense.candidate_cache(gtr,texts,by_scope,128))
    def rematerialize():
        return {scope:embedded[torch.tensor([rows[key] for key in keys],device="mps")] for scope,(_,keys) in by_scope.items()}
    vectors,copy_ms=dense.measured(gtr,rematerialize)
    pair_runs,comparisons,streams=[],[],[]
    for repeat in range(3):
        base={}
        order_of_methods=("live","cached") if repeat%2==0 else ("cached","live")
        for mode in order_of_methods:
            for qid in order[:8]:
                scope,words=inputs["queries"][qid]
                projections(scope,words,vectors,idx,full,gtr,None)
            stats,trace=run(lex,gtr,inputs,order,idx,full,vectors,lock,prior,mode)
            base[mode]=(stats,trace)
        live,a=base["live"]
        cached,b=base["cached"]
        count=screen["counts_for_each_capacity"][str(PRIMARY)]
        assert cached["hits"]==count["hits"] and cached["misses"]==count["misses"] and cached["evictions"]==count["evictions"]
        assert all(key in b for key in a)
        equal={feature:sum(a[key][feature]==b[key][feature] for key in a) for feature in next(iter(a.values()))}
        cross={feature:sum(a[key][feature]==streams[0][key][feature] for key in a) for feature in next(iter(a.values()))} if streams else {}
        streams.append(a)
        pair_runs.append({"chronological_repeat":repeat+1,"arm_order":list(order_of_methods),"live":live,"cached":cached,
                          "cached_over_live_total_time_ratio":cached["total_synchronized_request_ms"]/live["total_synchronized_request_ms"],
                          "paired_same_batch1_bitwise_and_ranks":equal,"original_live_repetition_parity":cross})
        comparisons.append({"live":a,"cached":b})
    PRIVATE.mkdir(mode=0o700)
    audit=lex.write_new(PRIVATE/"private-digest-traces.json.gz",comparisons,compressed=True)
    passed=all(all(n==N for n in item["paired_same_batch1_bitwise_and_ranks"].values()) and
                          all(n==N for n in item["original_live_repetition_parity"].values()) for item in pair_runs)
    cold={"model_load_ms":model_ms,"lexical_index_construction_ms":cpu_index_ms,"hash_profile_planning_ms":planner,
         "candidate_encoding_ms":encode_ms,"candidate_cache_materialize_ms":copy_ms,"distinct_candidate_texts":len(texts)}
    lex.write_new(ROOT/"timed-aggregate.json",{"protocol":lock["protocol"],"run_lock_sha256":lex.digest(LOCK),"count_receipt_sha256":lex.digest(count_path),
        "exact_stream_request_count":N,"stream_order_sha256":screen["stream_order_sha256"],"numeric_envelope_sha256":lock["numeric_envelope_sha256"],
        "private_parity_trace_sha256":audit,"exact_live_cache_gate_pass":passed,"cold_candidate_stage":cold,"paired_timings":pair_runs,
        "warmup_cache_key_insertions":0,"labels_or_test_sources_opened":0,
        "scope":"Label-free same-batch-one numerical replay on one deterministic four-cutoff stream. Historical batch-encoded depth-128 parity is separate from the warmed live/cache contract."})


def verify(lex):
    lock=check(lex)
    path=ROOT/"timed-aggregate.json"
    aggregate=lex.read(path)
    assert aggregate["run_lock_sha256"]==lex.digest(LOCK)
    assert aggregate["count_receipt_sha256"]==lex.digest(ROOT/"count-receipt.json")
    trace_path=PRIVATE/"private-digest-traces.json.gz"
    assert aggregate["private_parity_trace_sha256"]==lex.digest(trace_path)
    traces=lex.read_gzip(trace_path)
    assert len(traces)==len(aggregate["paired_timings"])==3
    all_pass=True
    first=None
    for measurement, rows in zip(aggregate["paired_timings"],traces,strict=True):
        live, cache=rows["live"],rows["cached"]
        assert len(live)==len(cache)==N and set(live)==set(cache)
        rebuilt={key:sum(live[qid][key]==cache[qid][key] for qid in live) for key in next(iter(live.values()))}
        assert rebuilt==measurement["paired_same_batch1_bitwise_and_ranks"]
        replays={key:sum(live[qid][key]==first[qid][key] for qid in live) for key in rebuilt} if first else {}
        assert replays==measurement["original_live_repetition_parity"]
        assert checksum_runtime(lock,measurement,lex)
        all_pass&=all(n==N for n in (*rebuilt.values(),*replays.values()))
        if first is None:
            first=live
    assert all_pass==aggregate["exact_live_cache_gate_pass"]
    return {"protocol":lock["protocol"],"aggregate_sha256":lex.digest(path),"verified_parity_and_replayed_paid_timings":True,
            "exact_live_cache_gate_pass":all_pass}


def checksum_runtime(lock,measurement,lex):
    # Independent verification uses only already archived elapsed times and hit counters.
    live,cached=measurement["live"],measurement["cached"]
    ratio=measurement["cached_over_live_total_time_ratio"]
    assert ratio==cached["total_synchronized_request_ms"]/live["total_synchronized_request_ms"]
    counts=lex.read(ROOT/"count-receipt.json")["counts_for_each_capacity"][str(lock["timed_primary_capacity"])]
    assert cached["hits"]==counts["hits"] and cached["misses"]==counts["misses"]
    assert cached["latency"]["hit"]["n"]==cached["hits"] and cached["latency"]["miss"]["n"]==cached["misses"]
    return True


def main():
    assert __debug__
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","count","rank","verify"))
    parser.add_argument("--assets",type=Path,default=ROOT.parent/"gtr_base_assets")
    args=parser.parse_args()
    old,balanced,store,lex,dense,design=apis()
    if args.stage=="freeze":
        freeze(old,balanced,store,lex,dense,design)
    elif args.stage=="count":
        scan_sequence(old,balanced,lex,design)
    elif args.stage=="rank":
        execute(old,balanced,store,lex,dense,design,args.assets)
    else:
        import json
        print(json.dumps(verify(lex),sort_keys=True))


if __name__=="__main__":
    main()
