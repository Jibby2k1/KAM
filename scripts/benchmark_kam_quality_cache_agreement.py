#!/usr/bin/env python3
"""Check near-tied four-choice scores with a copied continuation cache."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_quality_four_branch import DEVICES, FourWayReader, aligned, top
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_sufficiency import keyed, read
from prepare_kam_quality_four_branch import BOUNDARY, groups, prompts
from prepare_kam_quality_native import ENTRY
from prepare_kam_quality_order_holdout import member, normalized

PROTOCOL="kam-quality-near-tie-cache-agreement-v1"
ARMS=("flash","copied","full-guard","agreement-guard")
SHARDS=2
REPEATS=2
SOURCE=Path(__file__)


def freeze(work,root,archive,old,old_summary):
    source=old/"four-branch-manifest.json"
    basis=read(source)
    result=read(old_summary)
    codec,token=load_locked_tokenizer(root)
    assert result["raw_sha256"][source.stem]==digest(source)
    assert basis["publisher_sha256"]==digest(archive) and basis["tokenizer_sha256"]==digest(token)
    avoid_ids={r["article_id"] for rows in basis["cases"].values() for r in rows}
    avoid_hash={r["original_article_sha256"] for rows in basis["cases"].values() for r in rows}
    with ZipFile(archive) as packet:
        cases,texts=groups(member(packet,ENTRY.removesuffix("dev")+"test"))
    retained=[]
    visited=set()
    for article in sorted(cases,key=lambda s:stable(PROTOCOL+s)):
        fingerprint=stable(normalized(texts[article]))
        if article in avoid_ids or fingerprint in avoid_hash or fingerprint in visited:
            continue
        for question in sorted(cases[article],key=lambda r:stable(PROTOCOL+r["question_unique_id"])):
            z=prompts(codec,question,texts[article],"test")
            if z and z[1]["width"]>BOUNDARY:
                raw,pin=z
                ident=question["question_unique_id"]
                retained.append(({"id":ident,**raw},{"id":ident,"article_id":article,"article_sha256":fingerprint,**pin}))
                visited.add(fingerprint)
                break
    assert len(retained)>=32 and len(visited)==len(retained),len(retained)
    raw,public=map(list,zip(*retained,strict=True))
    path=work/"cache-check-inputs.json"
    write_json(path,raw)
    old_inputs=old/"four-branch-inputs.json"
    assert basis["input_sha256"]==digest(old_inputs)
    long_dev=[r for r,m in zip(read(old_inputs)["dev"],basis["cases"]["dev"],strict=True) if m["width"]>BOUNDARY]
    assert len(long_dev)==8
    pilot=work/"cache-check-pilot-inputs.json"
    write_json(pilot,long_dev)
    write_json(work/"cache-check-manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(archive),
        "tokenizer_sha256":digest(token),"parent_manifest_sha256":digest(source),"parent_outcome_sha256":digest(old_summary),
        "input_sha256":digest(path),"pilot_sha256":digest(pilot),"pilot_count":len(long_dev),
        "guard_radius":{k:r["calibrated_envelope"]["long"] for k,r in result["devices"].items()},"cases":public})


def benchmark(work,root,device,phase,shard):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.cache_utils import DynamicCache
    from kam_adapter_preservation import load_registered_model, model_identity

    manifest=work/"cache-check-manifest.json"
    spec=read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert torch.cuda.get_device_name()==DEVICES[device]
    identity={"protocol":PROTOCOL,"device":device,"model":list(model_identity(root)[:2]),"torch":str(torch.__version__),
        "source_sha256":digest(SOURCE),"manifest_sha256":digest(manifest)}
    threshold=2*spec["guard_radius"][device]
    model,codec=load_registered_model(root)
    labels=[codec.encode(c,add_special_tokens=False) for c in "ABCD"]
    assert all(len(q)==1 for q in labels) and len({q[0] for q in labels})==4 and model.lm_head.bias is None
    basis=model.lm_head.weight.index_select(0,torch.tensor([q[0] for q in labels],device="cuda"))
    shared=FourWayReader(model)

    def prepare(row):
        a=torch.tensor([row["prefix"]],device="cuda")
        b=torch.tensor(row["suffixes"],device="cuda")
        merged=torch.cat((a.expand(4,-1),b),dim=1)
        p=torch.arange(a.size(1),merged.size(1),device="cuda")[None,:]
        return a,b,merged,p

    def logits(hidden):
        return F.linear(hidden[:,-1],basis).float().tolist()

    def plain(merged):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return logits(model.model(input_ids=merged,use_cache=False).last_hidden_state)

    def clone_cache(stored):
        if isinstance(stored,dict):
            fresh=DynamicCache(config=model.config)
            for layer,(k,v) in sorted(stored.items()):
                fresh.update(k,v,layer)
                assert fresh.get_seq_length(layer)==k.size(-2)
        else:
            fresh=stored
        fresh.batch_repeat_interleave(4)
        return fresh

    def stock_suffix(cache,suffix,position):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.MATH]):
            z=model.model(input_ids=suffix,past_key_values=cache,position_ids=position,use_cache=True).last_hidden_state
            return logits(z)

    def invoke(arm,packed,force_check=False):
        a,b,c,p=packed
        if arm=="flash":
            return {"result":plain(c)}
        if arm=="copied":
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                cold=model.model(input_ids=a,use_cache=True).past_key_values
            return {"result":stock_suffix(clone_cache(cold),b,p)}
        with shared.installed(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            model.model(input_ids=a,use_cache=False)
            shared.prefill=False
            raw=logits(model.model(input_ids=b,position_ids=p,use_cache=False).last_hidden_state)
            ordered=np.sort(aligned(raw))
            close=(ordered[-1]-ordered[-2]<=threshold) or force_check
            verify=arm=="agreement-guard" and close
            cache=clone_cache(shared.keys) if verify else None
        result=raw
        copied=None
        full=False
        if cache is not None:
            copied=stock_suffix(cache,b,p)
        if close and (arm=="full-guard" or top(aligned(copied))!=top(aligned(raw))):
            full=True
            result=plain(c)
        return {"result":result,"shared":raw,"copied_check":copied,"close":bool(close),"full_check":full}

    pilot=work/f"cache-check-pilot-{device}.json"
    with torch.inference_mode():
        if phase=="pilot":
            path=work/"cache-check-pilot-inputs.json"
            assert spec["pilot_sha256"]==digest(path)
            rows=read(path)
            audit=[]
            for row in rows:
                inputs=prepare(row)
                base,original,verified=(invoke(arm,inputs,True) for arm in ("flash","copied","agreement-guard"))
                assert verified["close"] and verified["copied_check"] is not None
                a,b,c=map(aligned,(base["result"],original["result"],verified["copied_check"]))
                assert np.isfinite(np.stack((a,b,c))).all()
                audit.append({"id":row["id"],"full":top(a),"cold_copy":top(b),"cloned_shared":top(c),
                    "copy_max_score_error":float(np.max(np.abs(a-b))),"cloned_max_score_error":float(np.max(np.abs(a-c)))})
            assert len(audit)==spec["pilot_count"] and max(max(r["copy_max_score_error"],r["cloned_max_score_error"]) for r in audit)<=1.
            write_json(pilot,{"identity":identity,"force_checked":audit,"gate":True})
            return
        prior=read(pilot)
        assert prior["identity"]==identity and prior["gate"]
        raw=work/"cache-check-inputs.json"
        assert digest(raw)==spec["input_sha256"]
        inputs=read(raw)[shard::SHARDS]
        public=spec["cases"][shard::SHARDS]
        warm=prepare(inputs[0])
        for arm in ARMS:
            invoke(arm,warm,True)
        del warm
        results=[]
        for i,(row,meta) in enumerate(zip(inputs,public,strict=True)):
            assert row["id"]==meta["id"] and keyed([row["prefix"]+s for s in row["suffixes"]])==meta["digest"]
            data=prepare(row)
            assert data[2].shape==(4,meta["width"])
            clocks={arm:[] for arm in ARMS}
            for repeat in range(REPEATS):
                at=(i+repeat+shard)%len(ARMS)
                for arm in ARMS[at:]+ARMS[:at]:
                    torch.cuda.synchronize()
                    resident=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=perf_counter()
                    record=invoke(arm,data)
                    end=perf_counter()
                    assert np.isfinite(record["result"]).all()
                    clocks[arm].append({"ms":1000*(end-start),"incremental_peak_bytes":torch.cuda.max_memory_allocated()-resident,**record})
            results.append({"id":row["id"],"arms":clocks})
        write_json(work/f"cache-check-{device}-{shard}.json",{"identity":identity,"shard":shard,
            "pilot_sha256":digest(pilot),"rows":results})


def summary(work):
    path=work/"cache-check-manifest.json"
    spec=read(path)
    raw={path.stem:digest(path)}
    table={}
    for device in DEVICES:
        file=work/f"cache-check-pilot-{device}.json"
        pilot=read(file)
        assert pilot["gate"] and pilot["identity"]["source_sha256"]==digest(SOURCE)
        assert pilot["identity"]["manifest_sha256"]==digest(path)
        raw[file.stem]=digest(file)
        by_arm={a:[] for a in ARMS}
        for i in range(SHARDS):
            receipt=work/f"cache-check-{device}-{i}.json"
            value=read(receipt)
            assert value["pilot_sha256"]==digest(file) and value["identity"]==pilot["identity"] and value["shard"]==i
            assert [r["id"] for r in value["rows"]]==[r["id"] for r in spec["cases"][i::SHARDS]]
            for row in value["rows"]:
                assert all(len(row["arms"][a])==REPEATS for a in ARMS)
                for arm in ARMS:
                    by_arm[arm].extend(row["arms"][arm])
            raw[receipt.stem]=digest(receipt)
        labels=[top(aligned(r["result"])) for r in by_arm["flash"]]
        stats={}
        for arm,rows in by_arm.items():
            ok=[top(aligned(r["result"]))==t for r,t in zip(rows,labels,strict=True)]
            d={"matched":sum(ok),"n":len(ok),"p50_p95_ms":np.quantile([r["ms"] for r in rows],(.5,.95)).tolist(),
                "incremental_peak_median_bytes":median(r["incremental_peak_bytes"] for r in rows)}
            if arm.endswith("guard"):
                d["near_ties"]=sum(r["close"] for r in rows)
                d["full_checks"]=sum(r["full_check"] for r in rows)
                d["missed_near_ties"]=sum(not status and r["close"] for status,r in zip(ok,rows,strict=True))
                d["full_repairs"]=sum(status and r["full_check"] and top(aligned(r["shared"]))!=label
                    for status,r,label in zip(ok,rows,labels,strict=True))
            stats[arm]=d
        fast,slow=stats["agreement-guard"],stats["full-guard"]
        change=1-fast["p50_p95_ms"][1]/slow["p50_p95_ms"][1]
        table[device]={"metrics":stats,"p95_saving_vs_full_guard":change,
            "gate":fast["matched"]==fast["n"] and change>=.10}
    return {"protocol":PROTOCOL,"questions":len(spec["cases"]),"raw_sha256":raw,"devices":table}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    for mode,fields in (("freeze",("work","root","archive","old","summary")),("pilot",("work","root")),("test",("work","root")),
                        ("summary",("work","output"))):
        c=sub.add_parser(mode)
        for field in fields:
            c.add_argument(field,type=Path)
        if mode in ("pilot","test"):
            c.add_argument("device",choices=DEVICES)
            c.add_argument("--shard",type=int,choices=range(SHARDS),default=0)
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.root,a.archive,a.old,a.summary)
    elif a.phase=="summary":
        write_json(a.output,summary(a.work))
    else:
        benchmark(a.work,a.root,a.device,a.phase,a.shard)
