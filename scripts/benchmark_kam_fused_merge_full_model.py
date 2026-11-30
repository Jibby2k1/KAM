#!/usr/bin/env python3
"""Isolate a verified partition-merge change in a full Llama suffix replay."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_guarded_shared_kv import CORPORA, DEVICES, LENGTHS, half_gap
from benchmark_kam_shared_kv_partition import SharedReader
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import read

PROTOCOL = "kam-fused-merge-full-model-v1"
ARMS = ("two-flash-eager", "two-flash-fused-sigmoid", "two-flash-native-sigmoid")
CASES_PER_CORPUS = 32
REPEATS = 5


class MergeReader(SharedReader):
    def __init__(self, model, merge):
        super().__init__(model)
        self.merge = merge

    def forward(self,module,q,k,v,mask,dropout=0.,scaling=None,**kwargs):
        if self.prefill:
            return super().forward(module,q,k,v,mask,dropout,scaling,**kwargs)
        assert len(self.keys)==self.layers and mask is None and module.is_causal and dropout==0.
        old_k,old_v=self.keys[module.layer_idx]
        out=self.merge(q,k,v,old_k,old_v,scaling,self.arm)
        return out.transpose(1,2).contiguous(),None


def run(work, source, root, chip, width, corpus):
    import torch
    from benchmark_kam_fused_partition_merge import ARMS as MICRO_ARMS, attention
    from kam_adapter_preservation import load_registered_model, model_identity

    assert MICRO_ARMS==ARMS

    assert torch.cuda.get_device_name()==DEVICES[chip]
    lock=source/"guarded-kv-lock.json"
    case_manifest=source/corpus/"mirror-manifest.json"
    case_inputs=source/corpus/"mirror-inputs.json"
    spec=read(lock)
    frozen=read(case_manifest)
    assert spec["corpora"][corpus]["manifest_sha256"]==digest(case_manifest)
    assert frozen["inputs_sha256"]==digest(case_inputs)
    assert frozen["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    rows=read(case_inputs)
    assert [r["id"] for r in rows]==[r["id"] for r in frozen["panels"]]
    cases=sorted(rows,key=lambda row:stable(PROTOCOL+row["id"]))[:CASES_PER_CORPUS]
    assert len(cases)==CASES_PER_CORPUS
    pilot=work/f"partition-merge-{chip}.json"
    past=read(pilot)
    assert past["gpu"]==DEVICES[chip] and set(ARMS[1:]).issubset(past["ten_percent_all_shapes"])
    assert past["source_sha256"]==digest(Path(attention.__code__.co_filename))
    model,codec=load_registered_model(root)
    labels=[codec.encode(x,add_special_tokens=False) for x in "AB"]
    assert all(len(t)==1 for t in labels) and labels[0]!=labels[1]
    choice=[t[0] for t in labels]
    reader=MergeReader(model,attention)
    warmed=set()
    scored=[]
    with torch.inference_mode():
        for i,case in enumerate(cases):
            prefix=torch.tensor([case["prefixes"][str(width)]],device="cuda")
            live=torch.tensor(case["suffixes"],device="cuda")
            position=torch.arange(prefix.size(-1),width,device="cuda")[None,:]
            assert prefix.size(-1)+live.size(-1)==width
            with reader.installed():
                if i==0:
                    model.model(input_ids=prefix,use_cache=False)
                    reader.keys.clear()
                torch.cuda.synchronize()
                start=perf_counter()
                model.model(input_ids=prefix,use_cache=False)
                torch.cuda.synchronize()
                prefix_time=perf_counter()-start
                reader.prefill=False

                def suffix(arm):
                    reader.arm=arm
                    hidden=model.model(input_ids=live,position_ids=position,use_cache=False).last_hidden_state
                    return model.lm_head(hidden[:,-1])[:,choice].float()

                for arm in ARMS:
                    signature=(arm,prefix.size(-1),live.size(-1))
                    if signature not in warmed:
                        suffix(arm)
                        warmed.add(signature)
                tape={arm:[] for arm in ARMS}
                for rep in range(REPEATS):
                    cut=(i+rep)%len(ARMS)
                    for arm in ARMS[cut:]+ARMS[:cut]:
                        torch.cuda.synchronize()
                        base=torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        start=perf_counter()
                        score=suffix(arm).tolist()
                        clock=perf_counter()-start
                        tape[arm].append({"score":score,"suffix_seconds":clock,
                                          "peak_above_prefix_bytes":torch.cuda.max_memory_allocated()-base})
            scored.append({"id":case["id"],"prefix_seconds":prefix_time,
                           "prefix_tokens":prefix.size(-1),"scores":tape})
    write_json(work/f"whole-merge-{chip}-{width}-{corpus}.json",{"protocol":PROTOCOL,"label":"resident-prefix",
        "chip":chip,"gpu":DEVICES[chip],"width":width,"corpus":corpus,"source_sha256":digest(Path(__file__)),
        "kernel_sha256":digest(Path(attention.__code__.co_filename)),"input_lock_sha256":digest(lock),
        "manifest_sha256":digest(case_manifest),"pilot_sha256":digest(pilot),"model":list(model_identity(root)[:2]),
        "records":scored})


def stats(rows):
    prefix=np.array([r["prefix_seconds"] for r in rows])
    clocks={}
    answers={}
    peak={}
    for arm in ARMS:
        clocks[arm]=np.array([median(v["suffix_seconds"] for v in r["scores"][arm]) for r in rows])
        answers[arm]=np.array([[observation["score"] for observation in r["scores"][arm]] for r in rows])
        peak[arm]=np.array([median(v["peak_above_prefix_bytes"] for v in r["scores"][arm]) for r in rows])
        assert answers[arm].shape==(len(rows),REPEATS,2,2)
    def categorical(values):
        return np.sign(np.array([[half_gap(v) for v in row] for row in values]))
    eager=ARMS[0]
    reference=answers[eager]
    result={}
    draws=np.random.default_rng(734279).integers(len(rows),size=(10000,len(rows)))
    for arm in ARMS:
        suffix_gain=1-clocks[arm]/clocks[eager]
        interval=np.quantile(np.median(suffix_gain[draws],axis=1),(.025,.975)).tolist()
        comparisons=answers[arm]==reference
        status=int((categorical(answers[arm])==categorical(reference)).sum())
        exact=bool(comparisons.all()) if arm==ARMS[2] else status==len(rows)*REPEATS
        result[arm]={"p50_p95_warm_suffix_ms":(1000*np.quantile(clocks[arm],(.5,.95))).tolist(),
            "p50_p95_prefix_plus_suffix_ms":(1000*np.quantile(prefix+clocks[arm],(.5,.95))).tolist(),
            "median_paired_warm_speed":float(np.median(suffix_gain)),"paired_warm_ci95":interval,
            "median_paired_cold_speed":float(np.median(1-(prefix+clocks[arm])/(prefix+clocks[eager]))),
            "median_extra_warm_allocation":float(np.median(peak[arm])),
            "bitwise_logit_values":int(comparisons.sum()),"logit_values":comparisons.size,
            "decisions_matching":status,"decisions":len(rows)*REPEATS,
            "max_abs_logit_error":float(np.abs(answers[arm]-reference).max()),
            "warm_speed_and_fidelity_gate":exact and float(np.median(suffix_gain))>=.05 and interval[0]>0}
    return result


def summarize(work, source):
    lock=source/"guarded-kv-lock.json"
    ref=read(lock)
    raw={}
    result={}
    runtimes=set()
    for device, name in DEVICES.items():
        device_outputs={}
        pilot=work/f"partition-merge-{device}.json"
        for n in LENGTHS:
            outcome={}
            for corpus in CORPORA:
                receipt=work/f"whole-merge-{device}-{n}-{corpus}.json"
                data=read(receipt)
                assert (data["protocol"],data["gpu"],data["width"],data["corpus"])==(PROTOCOL,name,n,corpus)
                assert data["input_lock_sha256"]==digest(lock) and data["pilot_sha256"]==digest(pilot)
                assert data["manifest_sha256"]==ref["corpora"][corpus]["manifest_sha256"]
                corpus_manifest=read(source/corpus/"mirror-manifest.json")
                expected=sorted((r["id"] for r in corpus_manifest["panels"]),key=lambda i:stable(PROTOCOL+i))[:CASES_PER_CORPUS]
                assert [r["id"] for r in data["records"]]==expected
                runtimes.add((data["source_sha256"],data["kernel_sha256"]))
                outcome[corpus]=data["records"]
                raw[receipt.stem]=digest(receipt)
            device_outputs[str(n)]={corpus:stats(rows) for corpus,rows in outcome.items()} | {
                "combined":stats(sum(outcome.values(),[]))}
        result[device]=device_outputs
    assert len(runtimes)==1
    return {"protocol":PROTOCOL,"raw_sha256":raw,"runtime_sha256":list(runtimes),"devices":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="task",required=True)
    run_cmd=sub.add_parser("run")
    for name in ("work","source","root"):
        run_cmd.add_argument(name,type=Path)
    run_cmd.add_argument("chip",choices=DEVICES)
    run_cmd.add_argument("width",choices=LENGTHS,type=int)
    run_cmd.add_argument("corpus",choices=CORPORA)
    sum_cmd=sub.add_parser("summary")
    for name in ("work","source","output"):
        sum_cmd.add_argument(name,type=Path)
    a=p.parse_args()
    if a.task=="run":
        run(a.work,a.source,a.root,a.chip,a.width,a.corpus)
    else:
        write_json(a.output,summarize(a.work,a.source))
