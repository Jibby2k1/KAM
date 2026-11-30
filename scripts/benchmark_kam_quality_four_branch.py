#!/usr/bin/env python3
"""Time four native answer rotations with a single physical KV prefix."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from benchmark_kam_guarded_shared_kv import DEVICES
from benchmark_kam_shared_kv_partition import SharedReader
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read
from prepare_kam_quality_four_branch import BOUNDARY, PROTOCOL
from prepare_kam_quality_order_holdout import ORDERS

SOURCE=Path(__file__)
SLACK=.125
SHARDS=2
REPEATS=2
ALGORITHMS=("batched","guarded")


def split_four(query,key,value,prefix_keys,prefix_values,scale):
    import torch

    n,heads,width,dimension=query.shape
    assert n==4 and prefix_keys.size(0)==prefix_values.size(0)==1
    joined=query.transpose(0,1).reshape(1,heads,n*width,dimension).contiguous()
    flash=torch.ops.aten._scaled_dot_product_flash_attention.default
    common,common_lse,*_=flash(joined,prefix_keys,prefix_values,0.,False,False,scale=scale)
    branch,branch_lse,*_=flash(query,key,value,0.,True,False,scale=scale)
    common=common.reshape(heads,n,width,dimension).transpose(0,1)
    old=common_lse[...,:n*width].float().reshape(heads,n,width).transpose(0,1)
    new=branch_lse[...,:width].float()
    mixture=torch.sigmoid(old-new)[...,None]
    return (branch.float()+mixture*(common.float()-branch.float())).to(query.dtype)


class FourWayReader(SharedReader):
    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        if self.prefill:
            return super().forward(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kwargs)
        assert mask is None and dropout==0. and module.is_causal and len(self.keys)==self.layers
        prefix=self.keys[module.layer_idx]
        return split_four(q,k,v,*prefix,scaling).transpose(1,2).contiguous(),None


def reference_check():
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.manual_seed(755743)
    precision=[]
    for prefix,suffix in ((71,11),(2048,72),(8000,192)):
        geometry=((4,32,suffix,128),(4,8,suffix,128),(4,8,suffix,128),
                  (1,8,prefix,128),(1,8,prefix,128))
        q,k,v,past_k,past_v=[torch.randn(s,dtype=torch.bfloat16,device="cuda") for s in geometry]
        fused=split_four(q,k,v,past_k,past_v,None)
        rep_k=torch.cat((past_k.expand(4,-1,-1,-1),k),dim=2)
        rep_v=torch.cat((past_v.expand(4,-1,-1,-1),v),dim=2)
        mask=torch.arange(prefix+suffix,device="cuda")[None,:]<=prefix+torch.arange(suffix,device="cuda")[:,None]
        with sdpa_kernel(SDPBackend.MATH):
            expected=scaled_dot_product_attention(q.float(),rep_k.float(),rep_v.float(),attn_mask=mask,enable_gqa=True)
        torch.testing.assert_close(fused.float(),expected,rtol=.05,atol=.008)
        edit=k.clone()
        edit[2].fill_(100)
        response=split_four(q,edit,v,past_k,past_v,None)
        assert torch.equal(fused[[0,1,3]],response[[0,1,3]])
        precision.append({"prefix":prefix,"suffix":suffix,"max":float((fused.float()-expected).abs().max()),
                          "unchanged_sibling_values":int(fused[[0,1,3]].numel())})
    return precision


def aligned(rows):
    result=np.empty((4,4))
    for r,(order,scores) in enumerate(zip(ORDERS,rows,strict=True)):
        result[r,order]=scores
    return result.mean(axis=0)


def top(scores):
    return np.flatnonzero(scores==max(scores)).tolist()


def band(width):
    return "long" if width>BOUNDARY else "short"


def runner(work,root,device,stage,shard):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_adapter_preservation import load_registered_model, model_identity

    manifest=work/"four-branch-manifest.json"
    spec=read(manifest)
    file=work/"four-branch-inputs.json"
    assert spec["protocol"]==PROTOCOL and spec["input_sha256"]==digest(file) and spec["orders"]==ORDERS
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert DEVICES[device]==torch.cuda.get_device_name()
    identity={"protocol":PROTOCOL,"source_sha256":digest(SOURCE),"manifest_sha256":digest(manifest),
              "model":list(model_identity(root)[:2]),"gpu":DEVICES[device],"torch":str(torch.__version__)}
    material=read(file)
    model,tokenizer=load_registered_model(root)
    letters=[tokenizer.encode(c,add_special_tokens=False) for c in "ABCD"]
    assert all(len(x)==1 for x in letters) and len({x[0] for x in letters})==4
    basis=model.lm_head.weight.index_select(0,torch.tensor([row[0] for row in letters],device="cuda"))
    shared=FourWayReader(model)
    def inputs(row,meta):
        assert row["id"]==meta["id"]
        assert keyed([row["prefix"]+s for s in row["suffixes"]])==meta["digest"]
        prefix=torch.tensor([row["prefix"]],device="cuda")
        suffix=torch.tensor(row["suffixes"],device="cuda")
        whole=torch.cat((prefix.expand(4,-1),suffix),dim=1)
        assert whole.shape==(4,meta["width"]) and suffix.size(1)==meta["some_answer_tokens"]
        positions=torch.arange(prefix.size(1),whole.size(1),device="cuda")[None,:]
        return prefix,suffix,whole,positions

    def scores(packed,parsed):
        prefix,suffix,whole,positions=packed
        if parsed:
            with shared.installed():
                model.model(input_ids=prefix,use_cache=False)
                shared.prefill=False
                hidden=model.model(input_ids=suffix,use_cache=False,position_ids=positions).last_hidden_state
        else:
            hidden=model.model(input_ids=whole,use_cache=False).last_hidden_state
        return F.linear(hidden[:,-1],basis).float().tolist()

    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        calibration=work/f"four-branch-calibration-{device}.json"
        if stage=="calibrate":
            audit=reference_check()
            panel=[]
            errors={"short":[],"long":[]}
            for row,meta in zip(material["dev"],spec["cases"]["dev"],strict=True):
                stream=inputs(row,meta)
                original,fast=(scores(stream,k) for k in (False,True))
                error=float(np.abs(aligned(fast)-aligned(original)).max())
                assert np.isfinite(error)
                b=band(meta["width"])
                errors[b].append(error)
                panel.append({"id":row["id"],"shape":b,"batched":original,"raw_shared":fast,"pooled_error":error})
            lock={b:max(v)+SLACK for b,v in errors.items()}
            write_json(calibration,{"identity":identity,"kernel_math":audit,"results":panel,"thresholds":lock})
            return
        lock=read(calibration)
        assert lock["identity"]==identity
        results={}
        for cohort in ("train","test"):
            paired=list(zip(material[cohort],spec["cases"][cohort],strict=True))[shard::SHARDS]
            result=[]
            warm=inputs(*paired[0])
            scores(warm,False)
            scores(warm,True)
            del warm
            for i,(row,meta) in enumerate(paired):
                packed=inputs(row,meta)
                tolerance=lock["thresholds"][band(meta["width"])]
                measured={k:[] for k in ALGORITHMS}
                for repeat in range(REPEATS):
                    order=ALGORITHMS if (i+repeat+shard)%2==0 else ALGORITHMS[::-1]
                    for mode in order:
                        torch.cuda.synchronize()
                        resident=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        start=perf_counter()
                        output=scores(packed,mode=="guarded")
                        nested={}
                        if mode=="guarded":
                            pooled=aligned(output)
                            ranked=np.sort(pooled)
                            gap=float(ranked[-1]-ranked[-2])
                            fallback=gap<=2*tolerance
                            nested={"raw_shared":output,"fallback":fallback,"gap":gap}
                            if fallback:
                                output=scores(packed,False)
                        cost=(perf_counter()-start)*1000
                        measured[mode].append({"logits":output,"ms":cost,"extra_bytes":torch.cuda.max_memory_allocated()-resident,**nested})
                result.append({"id":row["id"],"runs":measured})
            results[cohort]=result
        write_json(work/f"four-branch-{device}-{shard}.json",{"identity":identity,"shard":shard,
            "calibration_sha256":digest(calibration),"results":results})


def summary(work):
    manifest=work/"four-branch-manifest.json"
    spec=read(manifest)
    raw={manifest.stem:digest(manifest)}
    result={}
    for device in DEVICES:
        calibration=work/f"four-branch-calibration-{device}.json"
        pilot=read(calibration)
        ident=pilot["identity"]
        assert ident["gpu"]==DEVICES[device] and ident["source_sha256"]==digest(SOURCE)
        assert ident["manifest_sha256"]==digest(manifest) and ident["protocol"]==PROTOCOL
        raw[calibration.stem]=digest(calibration)
        packets=[]
        for k in range(SHARDS):
            rec=work/f"four-branch-{device}-{k}.json"
            receipt=read(rec)
            assert receipt["identity"]==ident and receipt["calibration_sha256"]==digest(calibration) and receipt["shard"]==k
            pts={}
            for cohort in ("train","test"):
                rows=receipt["results"][cohort]
                assert [p["id"] for p in rows]==[p["id"] for p in spec["cases"][cohort][k::SHARDS]]
                pts[cohort]=rows
            packets.append(pts)
            raw[rec.stem]=digest(rec)
        results={}
        for cohort in ("train","test"):
            by_id={r["id"]:r for p in packets for r in p[cohort]}
            for width in ("all","short","long"):
                panels=[r for r in spec["cases"][cohort] if width=="all" or band(r["width"])==width]
                rows=[]
                for item in panels:
                    runs=by_id[item["id"]]["runs"]
                    assert all(len(runs[mode])==REPEATS for mode in ALGORITHMS)
                    for base,fast in zip(runs["batched"],runs["guarded"],strict=True):
                        pooled=aligned(base["logits"])
                        observed=aligned(fast["logits"])
                        unguarded=aligned(fast["raw_shared"])
                        err=float(np.abs(unguarded-pooled).max())
                        threshold=pilot["thresholds"][band(item["width"])]
                        assert fast["fallback"]==(fast["gap"]<=2*threshold)
                        rows.append({"guarded_match":top(observed)==top(pooled),"unguarded_match":top(unguarded)==top(pooled),
                            "base_correct":top(pooled)==[item["gold"]],"fast_correct":top(observed)==[item["gold"]],
                            "base_ms":base["ms"],"fast_ms":fast["ms"],"base_mem":base["extra_bytes"],"fast_mem":fast["extra_bytes"],
                            "fallback":fast["fallback"],"repaired":fast["fallback"] and top(unguarded)!=top(pooled) and top(observed)==top(pooled),
                            "exceeds_envelope":err>threshold,"error":err})
                metrics={"requests":len(rows),"articles":len({r["article_id"] for r in panels}),"questions":len(panels),
                    "paired_median_time_saving":median(1-r["fast_ms"]/r["base_ms"] for r in rows),"p50p95_ms":{},"peak_median_bytes":{},
                    "counts":{k:sum(r[k] for r in rows) for k in ("guarded_match","unguarded_match","fallback","repaired","exceeds_envelope")},
                    "max_pooled_score_error":max(r["error"] for r in rows)}
                for part in ("base","fast"):
                    metrics["p50p95_ms"][part]=np.quantile([r[f"{part}_ms"] for r in rows],[.5,.95]).tolist()
                    metrics["peak_median_bytes"][part]=median(r[f"{part}_mem"] for r in rows)
                if cohort=="train":
                    metrics["pooled_accuracy"]={p:sum(r[f"{p}_correct"] for r in rows)/len(rows) for p in ("base","fast")}
                metrics["gate"]=metrics["counts"]["guarded_match"]==metrics["requests"] and metrics["paired_median_time_saving"]>=.25
                results[f"{cohort}-{width}"]=metrics
        result[device]={"calibrated_envelope":pilot["thresholds"],"results":results}
    return {"protocol":PROTOCOL,"raw_sha256":raw,"devices":result}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="stage",required=True)
    for mode in ("calibrate","test","summary"):
        command=stages.add_parser(mode)
        command.add_argument("work",type=Path)
        if mode=="summary":
            command.add_argument("output",type=Path)
        else:
            command.add_argument("root",type=Path)
            command.add_argument("device",choices=DEVICES)
            command.add_argument("--shard",type=int,default=0,choices=range(SHARDS))
    a=parser.parse_args()
    if a.stage=="summary":
        write_json(a.output,summary(a.work))
    else:
        runner(a.work,a.root,a.device,a.stage,a.shard)
