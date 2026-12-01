"""E155 shared-table prefix timing and exact unlabeled logit fidelity."""
from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
from inspect import getfile,unwrap
import json
from pathlib import Path
from time import monotonic,perf_counter_ns

import numpy as np

from cache_geometry import (ROOT,alias,batches,cpu_fixture,data_ptr,ensure,fork,ids_from_mask,layers,mask_with_prefix,
                           open_panel,plan,prefix,raw_bf16_equal,read,save,sha,snapshot,trusted_geometry,unchanged,
                           valid_vision)


class Deadline(RuntimeError):
    pass


class Reader:
    def __init__(self,root,cfg):
        import torch
        from eval_kam_adapter_preservation import load_checkpoint
        from eval_kam_pretrained import next_logits,pad
        from kam_pretrained_adapters import mixed_precision

        rt=cfg["runtime"]
        ensure(torch.cuda.device_count()==1 and torch.cuda.get_device_name()==rt["expected_gpu"]
               and torch.cuda.is_bf16_supported(),"Wrong GPU shape or BF16 support")
        ensure(all(version(k)==rt[k] for k in ("torch","transformers")),"Registered runtime versions differ")
        for code,label in ((load_checkpoint,"loader"),(next_logits,"next_logits"),(pad,"next_logits"),
                           (mixed_precision,"precision")):
            ensure(sha(Path(getfile(unwrap(code))))==rt[label+"_sha256"],"Original runtime helper differs")
        want=cfg["model"]
        ensure(sha(ROOT/"checkpoints.json")==want["checkpoints_sha256"]
              and sha(ROOT/"selection.json")==want["selection_sha256"],"Historical base metadata changed")
        base=read(ROOT/"checkpoints.json")["models"][want["arm"]]
        net,tok,stack,meta=load_checkpoint(root,0,"untouched","pretrained")
        expected={k:v for k,v in base.items() if k!="selection_sha256"}
        ensure(all(json.loads(json.dumps(meta[k]))==v for k,v in expected.items()),"Untouched origin differs")
        ensure(net.config._attn_implementation=="sdpa" and not net.training and net.dtype==torch.bfloat16
               and meta["new_trainable_parameters"]==0,"Reader differs from untouched historical path")
        ensure([tok(c,add_special_tokens=False)["input_ids"] for c in ("A","B")]==[[i] for i in cfg["labels"]],
               "A/B tokenizer identity differs")
        self.info={"model_id":meta["model"],"revision":meta["revision"],"registered_trainable_parameters":0,
                   "bf16":True,"dtype_profile":"registered autocast next_logits/SDPA",
                   "actual_gpu":torch.cuda.get_device_name(),"runtime_versions":{k:version(k) for k in ("torch","transformers")},
                   "torch_cache_source_sha256":sha(Path(getfile(__import__("transformers.cache_utils",fromlist=["DynamicCache"]).DynamicCache)))}
        self.torch,self.model,self.tokenizer,self.stack=torch,net,tok,stack
        self.next,self.pad,self.precision=next_logits,pad,mixed_precision
        self.n_layers=net.config.num_hidden_layers
        self.labels=cfg["labels"]
        self.requested_checks=None

    def expect_call(self,valid,width):
        if self.requested_checks is not None:
            self.requested_checks.append((valid.clone(),width))

    def prefill(self,common):
        with self.torch.inference_mode():
            x,valid=self.pad([common],self.tokenizer.pad_token_id)
            self.expect_call(valid,x.shape[1])
            self.stack.reset()
            self.stack.context(valid,True)
            with self.precision():
                o=self.model.model(input_ids=x,attention_mask=valid,position_ids=ids_from_mask(valid,x.shape[1]),
                       use_cache=True)
            pp=o.past_key_values
            self.stack.reset()
            layers(pp,self.n_layers,len(common))
            return pp

    def paired_bits(self,logit,b):
        x=logit[:,self.labels].contiguous().cpu().numpy()
        ensure(x.dtype==np.float32 and x.shape==(b,2) and np.isfinite(x).all(),"Invalid A/B logits")
        return x.view(np.uint32)

    def full(self,rows):
        x,m=self.pad(rows,self.tokenizer.pad_token_id)
        self.expect_call(m,x.shape[1])
        self.stack.reset()
        y,_=self.next(self.model,self.stack,x,m,use_cache=False)
        self.stack.reset()
        return self.paired_bits(y,len(rows))

    def suffix(self,rows,p,cache,audit):
        sub=[v[p:] for v in rows]
        ensure(min(map(len,sub))>0,"Cached group lacks a suffix")
        x,m=self.pad(sub,self.tokenizer.pad_token_id)
        valid=mask_with_prefix(self.torch,m,p)
        self.expect_call(valid,x.shape[1])
        b=len(rows)
        with self.torch.inference_mode():
            copied=snapshot(cache) if audit else None
            branch=fork(cache,b)
            alias(cache,branch,b)
            owners=[(layer.keys,layer.values,data_ptr(layer.keys),data_ptr(layer.values)) for layer in cache.layers]
            self.stack.reset()
            y,out=self.next(self.model,self.stack,x,valid,cached=branch,use_cache=True)
            self.stack.reset()
            ensure(out is branch,"Cache update returned an unexpected container")
            for layer,(oldk,oldv,pk,pv) in zip(cache.layers,owners,strict=True):
                ensure(layer.keys is oldk and layer.values is oldv and data_ptr(layer.keys)==pk and data_ptr(layer.values)==pv,
                       "Original pointer ownership changed while appending")
            if audit:
                unchanged(self.torch,cache,copied)
                for current,(k,v,pk,pv,_,_) in zip(layers(out,self.n_layers,p+x.shape[1],b),copied,strict=True):
                    ensure(data_ptr(current.keys)!=pk and data_ptr(current.values)!=pv,"Append storage still aliases base prefix")
                    ensure(raw_bf16_equal(self.torch,current.keys[:,:,:p,:],k.expand(b,-1,-1,-1))
                         and raw_bf16_equal(self.torch,current.values[:,:,:p,:],v.expand(b,-1,-1,-1)),
                         "Cached KV prefix bits changed when appending")
            return self.paired_bits(y,b)

    def table(self,item,route,audit=False):
        common,rows=batches(item)
        shared={}
        if route=="shared":
            shared["same_table"]=self.prefill(common)
        result=[]
        for cell in rows:
            if route=="full":
                result.append(self.full(cell))
                continue
            if route=="batch":
                pc=prefix(cell)
                ensure(pc[:len(common)]==common,"Per-batch longest common prefix changed")
                prefix_n=len(pc)
                base=self.prefill(pc)
            else:
                prefix_n=len(common)
                base=shared["same_table"] if route=="shared" else self.prefill(common)
            result.append(self.suffix(cell,prefix_n,base,audit))
            # The recompute/per-batch prefix lifetime ends with the B4/B2 group.
            del base
        return np.concatenate(result,axis=0)

    def generated_check(self,cfg):
        rng=np.random.default_rng(cfg["generated_seed"])
        actual_positions=[]
        actual_masks=[]
        def rope(_module,_args,kwargs):
            actual_positions.append(kwargs["position_ids"].detach().cpu())
        def masker(_module,_args,kwargs):
            actual_masks.append(kwargs["attention_mask"])
        net=self.model.model
        rp=net.rotary_emb.register_forward_pre_hook(rope,with_kwargs=True)
        mh=net.layers[0].register_forward_pre_hook(masker,with_kwargs=True)
        outputs=[]
        try:
            for sh in cfg["shapes"]:
                p,ls=sh["prefix"],sh["suffix"]
                a=rng.integers(129,2600,size=p).tolist()
                example={"table_prefix":a,"suffix_batches":[[[100+i+j*8]+rng.integers(129,2600,size=n-1).tolist()
                          for i,n in enumerate(ls)] for j in (0,1)]}
                with self.torch.inference_mode():
                    px,pm=self.pad([a],self.tokenizer.pad_token_id)
                    _,legacy_cache=self.next(self.model,self.stack,px,pm,use_cache=True)
                    proposed=self.prefill(a)
                    for o,q in zip(layers(legacy_cache,self.n_layers,p),layers(proposed,self.n_layers,p),strict=True):
                        ensure(raw_bf16_equal(self.torch,o.keys,q.keys) and
                               raw_bf16_equal(self.torch,o.values,q.values),"Fast prefill differs from original reader K/V")
                    del legacy_cache,proposed,o,q
                trial={}
                vis=0
                for route in cfg["routes"]:
                    actual_positions.clear()
                    actual_masks.clear()
                    self.requested_checks=[]
                    trial[route]=self.table(example,route,True)
                    expected=self.requested_checks
                    self.requested_checks=None
                    ensure(len(actual_masks)==len(expected)==len(actual_positions),"Generated mask or rotation observation missing")
                    for current,mask,(wanted,width) in zip(actual_positions,actual_masks,expected,strict=True):
                        ensure(self.torch.equal(current,ids_from_mask(wanted,width).cpu()),
                               "Whole-path RoPE uses wrong absolute IDs")
                        vis+=valid_vision(self.torch,mask,wanted,wanted.shape[1]-width)
                reference=compare(trial["shared"],trial["recompute"])
                ensure(reference["raw_different"]==0,"Same-cut generated raw A/B gate missed")
                outputs.append({"batch":len(ls),"prefix":p,"suffix_width":max(ls),
                                "valid_mask_comparisons":vis,"original_prefill_kv_exact":True,
                                "same_cut_raw_ab_bits_exact":True,"branch_preserved_origin":True})
        finally:
            self.requested_checks=None
            rp.remove()
            mh.remove()
        return {"passed":True,"generated_shapes":outputs,
                "exact_original_padding_position_and_branch_storage_contract":True}


def compare(a,b):
    ensure(a.shape==b.shape and a.shape[1]==2 and len(a)%2==0,"Missing mirror or incompatible A/B arrays")
    x,y=(m.view(np.float32).astype(np.float64) for m in (a,b))
    sx,sy=(m[:,0]-m[:,1] for m in (x,y))
    def pooled(value):
        v=value.reshape(-1,2)
        return (v[:,0]-v[:,1])/2.
    px,py=(pooled(l) for l in (sx,sy))
    ox,oy=(np.sign(v) for v in (sx,sy))
    dx,dy=(np.sign(v) for v in (px,py))
    return {"raw_different":int((a!=b).sum()),"raw_values":int(a.size),
            "view_sign_or_tie_changes":int((ox!=oy).sum()),
            "view_tie_status_changes":int(((ox==0)!=(oy==0)).sum()),
            "pooled_sign_or_tie_changes":int((dx!=dy).sum()),
            "pooled_tie_status_changes":int(((dx==0)!=(dy==0)).sum()),
            "max_abs_logit_difference":float(np.max(abs(x-y))),
            "max_abs_aligned_pooled_margin_difference":float(np.max(abs(px-py))),
            "views":len(x),"paired_claims":len(px)}


def add(results,metrics):
    for k,v in metrics.items():
        if k.startswith("max_"):
            results[k]=max(results.get(k,0.),v)
        else:
            results[k]=results.get(k,0)+v


def panel_run(reader,panel,phase,cfg,deadline):
    rt=reader.torch.cuda
    args=cfg["timing"]
    routes=cfg["routes"]
    rng=np.random.default_rng(args["order_seed"]+(phase=="held"))
    base={index:[routes[i] for i in rng.permutation(len(routes))] for index in range(len(panel))}
    times={i:{r:[] for r in routes} for i in range(len(panel))}
    fidelity={f"{a}_vs_{b}":{} for a,b in cfg["comparison"]}
    warm={k:{} for k in fidelity}
    order_counts=Counter()
    raw={}
    for q in range(args["warmup_repeats"]+args["commission_repeats" if phase == "commissioning" else "held_repeats"]):
        for i in map(int,rng.permutation(len(panel))):
            if monotonic()>deadline:
                raise Deadline("E155 application deadline before held completion")
            step=(q-1)%len(routes)
            trials=base[i][step:]+base[i][:step]
            result={}
            for order,r in enumerate(trials):
                rt.synchronize()
                before=rt.memory_allocated()
                rt.reset_peak_memory_stats()
                s=perf_counter_ns()
                result[r]=reader.table(panel[i],r)
                rt.synchronize()
                d=perf_counter_ns()-s
                peak=rt.max_memory_allocated()-before
                ensure(d>0 and peak>0,"Timing or memory counter is invalid")
                if q:
                    times[i][r].append({"ns":d,"peak_incremental_bytes":peak})
                    order_counts[r,order]+=1
            for a,b in cfg["comparison"]:
                tag=f"{a}_vs_{b}"
                add(fidelity[tag] if q else warm[tag],compare(result[a],result[b]))
            raw[f"{q}:{i}"]={name:score.tolist() for name,score in result.items()}
    if phase=="held":
        ensure(len(order_counts)==16 and set(order_counts.values())=={len(panel)},
               "Held route position balance was broken")
    return times,fidelity,warm,raw,{f"{k[0]}:{k[1]}":v for k,v in order_counts.items()}


def performance(times,cfg):
    rng=np.random.default_rng(cfg["timing"]["bootstrap_seed"])
    boot=rng.integers(len(times),size=(cfg["timing"]["bootstrap_draws"],len(times)))
    def summarise(measure,first,second):
        ratios=np.asarray([np.median([x[measure] for x in t[first]])/np.median([x[measure] for x in t[second]])
                          for t in times.values()])
        gains=1.-np.median(ratios[boot],axis=1)
        return {"median_speed_or_memory_gain":float(1-np.median(ratios)),
                "paired_95pct_reduction":np.quantile(gains,[.025,.975]).tolist(),
                "median_ratio":float(np.median(ratios))}
    def by_route(measure):
        return {name:float(np.median([np.median([entry[measure] for entry in table[name]])
                     for table in times.values()])) for name in cfg["routes"]}
    return {"contrasts":{f"{a}_vs_{b}":{"synced_time":summarise("ns",a,b),"incremental_peak":summarise(
              "peak_incremental_bytes",a,b)} for a,b in cfg["comparison"]},
            "absolute":{"median_per_table_ns":by_route("ns"),"median_per_table_incremental_peak_bytes":by_route("peak_incremental_bytes")}}


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--model-root",type=Path)
    parser.add_argument("--cpu-fixture",action="store_true")
    a=parser.parse_args()
    cfg=plan()
    trusted_geometry(cfg)
    f=cpu_fixture(cfg)
    a.work.mkdir(mode=0o700)
    save(a.work/"cpu-fixture.json",f)
    if a.cpu_fixture:
        x,idx=open_panel("commissioning",cfg)
        y,jdx=open_panel("held",cfg)
        ensure(idx.isdisjoint(jdx),"Commissioning and held groups overlap")
        save(a.work/"blinded-source-fixture.json",{"committed_commissioning":len(x),"committed_held":len(y),
             "phase_identity_overlap":0,"label_fields":0,"gpu_invocations":0})
        return
    start=monotonic()
    args=cfg["timing"]
    end=start+args["operational_deadline_s"]
    source=Reader(a.model_root,cfg)
    generated=source.generated_check(cfg)
    save(a.work/"gpu-generated-check.json",generated)
    comm,known=open_panel("commissioning",cfg)
    t,p,w,raw,balance=panel_run(source,comm,"commissioning",cfg,end)
    comm_raw=a.work/"commissioning-private-bits-and-timings.json"
    save(comm_raw,{"raw_bits":raw,"timings":t})
    biggest=max(sum(row[r][0]["ns"] for r in cfg["routes"]) for row in t.values())/1e9
    spent=monotonic()-start
    forecast=spent+args["shutdown_projection_s"]+args["slack"]*biggest*48*(
             args["warmup_repeats"]+args["held_repeats"])
    parity=p["shared_vs_recompute"]["raw_different"]==w["shared_vs_recompute"]["raw_different"]==0
    passed=bool(generated["passed"] and parity and forecast<=args["allow_projection_s"])
    save(a.work/"commissioning-admission.json",{"approved":passed,"maximum_measured_table_route_sum_s":biggest,
         "projected_whole_job_s":forecast,"spent_before_forecast_s":spent,
         "commissioning_private_commitment":sha(comm_raw),"same_cut_raw_bits_exact":parity,"held_inputs_deserialized":False,
         "projection_cap_s":args["allow_projection_s"],"numerical_measured":p,"numerical_warm":w,
         "allocation_hard_cap_s":args["reservation_s"]})
    print("E155 commissioning admission",passed,"projected seconds",round(forecast,2),flush=True)
    if not passed:
        return
    held,test=open_panel("held",cfg)
    ensure(known.isdisjoint(test),"Commissioning and held source identities overlap")
    t,p,w,raw,balance=panel_run(source,held,"held",cfg,end)
    raw_path=a.work/"held-private-bits-and-timings.json"
    save(raw_path,{"raw_bits":raw,"timings":t})
    tab=performance(t,cfg)
    gate=p["shared_vs_recompute"]
    g=tab["contrasts"]["shared_vs_recompute"]["synced_time"]
    quality=gate["raw_different"]==gate["view_sign_or_tie_changes"]==gate["pooled_sign_or_tie_changes"]==0
    success=quality and g["median_speed_or_memory_gain"]>=args["registered_gain"] and g["paired_95pct_reduction"][0]>0
    save(a.work/"summary.json",{"held_tables":len(held),"quality_same_cut_raw_passed":quality,
        "primary_speed_fidelity_gate_passed":success,"time_and_memory":tab,"numerical_measured":p,"numerical_warm":w,
        "held_route_positions":balance,"held_raw_bits_commitment":sha(raw_path),"checkpoint":source.info,
        "no_accuracy_metric_or_labels":True,"data_protocol_sha256":sha(ROOT/"protocol.json"),
        "commissioning_admission_sha256":sha(a.work/"commissioning-admission.json")})


if __name__=="__main__":
    main()
