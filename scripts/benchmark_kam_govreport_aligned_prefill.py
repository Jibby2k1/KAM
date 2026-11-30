#!/usr/bin/env python3
"""Compare separate, identical-input, and aligned-shape prefill reuse."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_shared_perplexity_prefix import ARMS, CONTEXTS, VOCAB_BATCH, requests
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-govreport-aligned-prefill-v1"
MODES = ("separate","identical","aligned")
N = 32


def execution_plan(query, mode):
    if mode == "separate":
        return [(left,end,[(width,begin,end)]) for width,left,begin,end in query]
    groups = defaultdict(list)
    registered = {(left,end) for _,left,_,end in query}
    for width,left,begin,end in query:
        larger = left + CONTEXTS[-1] + 1
        full_short = end-left-1 == CONTEXTS[0]
        ready = larger if mode == "aligned" and full_short and (left,larger) in registered else end
        groups[left,ready].append((width,begin,end))
    plan = [(left,end,tasks) for (left,end),tasks in sorted(groups.items())]
    assert sorted((w,left,a,b) for left,end,tasks in plan for w,a,b in tasks) == sorted(query)
    assert all(left < begin < b <= end for left,end,tasks in plan for _,begin,b in tasks)
    return plan


def costs(documents):
    output = {mode:{"prefill_rows":0,"calls":0} for mode in MODES}
    for doc in documents:
        q = requests(doc["tokens"],CONTEXTS)
        for mode in MODES:
            p = execution_plan(q,mode)
            output[mode]["prefill_rows"] += sum(end-left-1 for left,end,_ in p)
            output[mode]["calls"] += len(p)
    return output


def freeze(work,data,parent,shape):
    lock = data/"govreport-ppl-manifest.json"
    old = parent/"ppl-prefix-manifest.json"
    trace = shape/"prefill-shape-manifest.json"
    all_docs, bench, diagnostics = (read(p) for p in (lock,old,trace))
    assert bench["parent_sha256"] == diagnostics["corpus_sha256"] == digest(lock)
    avoid = {r["id"] for r in bench["cases"]} | {r["id"] for r in diagnostics["reports"]}
    eligible = [r for r in all_docs["reports"] if r["tokens"]>CONTEXTS[-1] and r["id"] not in avoid]
    sample = sorted(eligible,key=lambda r:stable(PROTOCOL+r["id"]))[:N]
    assert len(sample)==N and len({r["document_sha256"] for r in sample})==N
    work_counts = costs(all_docs["reports"])
    assert [work_counts[m]["prefill_rows"] for m in MODES] == [10_616_647,9_408_977,7_872_977]
    write_json(work/"aligned-prefill-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"data_sha256":digest(lock),
                "parent_sha256":digest(old),"shape_sha256":digest(trace),"documents":sample,
                "all_document_cost":work_counts,"sample_cost":costs(sample)})


def run(work,data,root,live,index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    spec = work/"aligned-prefill-manifest.json"
    plan = read(spec)
    library = data/"govreport-ppl-manifest.json"
    corpus = read(library)
    file = data/"govreport-tokens.u32"
    assert plan["source_sha256"]==digest(Path(__file__)) and plan["data_sha256"]==digest(library)
    assert digest(file)==corpus["inputs_sha256"]
    assert torch.cuda.get_device_name()==DEVICE and corpus["model"]==list(model_identity(root)[:2])
    assert corpus["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    seed,arm = ARMS[index]
    model,_ = load_registered_model(root)
    pin = corpus["checkpoint_lock"][f"{seed}-{arm}"]
    attached = read_adapter(model,root,live,seed,arm,pin)
    assert (attached is None)==(arm=="base-flash")
    storage = np.fromfile(file,dtype="<u4")

    def evaluate(tokens,scheduled,query):
        result={}
        for left,end,rows in scheduled:
            h=model.model(input_ids=tokens[left:end-1][None,:],use_cache=False).last_hidden_state[0]
            for width,begin,stop in rows:
                # Keep the original projection boundaries and target order.
                view=h[begin-left-1:stop-left-1]
                gold=tokens[begin:stop]
                result[width,begin]=torch.cat([cross_entropy(model.lm_head(a).float(),b,reduction="none")
                                              for a,b in zip(view.split(VOCAB_BATCH),gold.split(VOCAB_BATCH),strict=True)])
        assert set(result)=={(w,a) for w,_,a,_ in query}
        return torch.stack([torch.cat([result[w,a] for widest,_,a,_ in query if widest==w]) for w in CONTEXTS])

    rows=[]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        for serial,doc in enumerate(plan["documents"]):
            left,end=doc["start"],doc["start"]+doc["tokens"]
            tokens=torch.from_numpy(storage[left:end].astype(np.int64)).cuda()
            query=requests(len(tokens),CONTEXTS)
            schedules={mode:execution_plan(query,mode) for mode in MODES}
            if serial==0:
                for name in MODES:
                    evaluate(tokens,schedules[name],query)
            order=MODES[serial%3:]+MODES[:serial%3]
            iterations=[]
            for mode_order in (order,order[::-1]):
                arrays, by_method = {}, {}
                for mode in mode_order:
                    torch.cuda.synchronize()
                    baseline=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=perf_counter()
                    scores=evaluate(tokens,schedules[mode],query)
                    torch.cuda.synchronize()
                    elapsed=perf_counter()-start
                    assert tuple(scores.shape)==(2,len(tokens)-1)
                    arrays[mode]=scores.cpu().numpy()
                    by_method[mode]={"ms":1000*elapsed,"peak_increment":torch.cuda.max_memory_allocated()-baseline}
                    del scores
                for mode,values in arrays.items():
                    delta=values-arrays["separate"]
                    assert np.isfinite(delta).all()
                    by_method[mode].update({"nonzero":int(np.count_nonzero(delta)),
                                            "max_abs":float(np.abs(delta).max()),
                                            "delta_sum":delta.sum(axis=1,dtype=np.float64).tolist()})
                iterations.append(by_method)
            rows.append({"id":doc["id"],"targets":len(tokens)-1,"two_replays":iterations})
            if (serial+1)%8==0:
                print(arm,serial+1,"complete reports",flush=True)
    write_json(work/f"aligned-prefill-reader-{index}.json",
               {"protocol":PROTOCOL,"source_sha256":plan["source_sha256"],"manifest_sha256":digest(spec),
                "seed":seed,"arm":arm,"gpu":DEVICE,"checkpoint":pin,"torch":str(torch.__version__),"rows":rows})


def summary(work,output):
    lock=work/"aligned-prefill-manifest.json"
    spec=read(lock)
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    raw={lock.stem:digest(lock)}
    outputs={}
    for index,(seed,arm) in enumerate(ARMS):
        path=work/f"aligned-prefill-reader-{index}.json"
        receipt=read(path)
        assert (receipt["seed"],receipt["arm"],receipt["gpu"])==(seed,arm,DEVICE)
        assert receipt["manifest_sha256"]==digest(lock) and receipt["source_sha256"]==spec["source_sha256"]
        rows=receipt["rows"]
        assert [(r["id"],r["targets"]) for r in rows]==[(r["id"],r["tokens"]-1) for r in spec["documents"]]
        samples=[m for r in rows for m in r["two_replays"]]
        assert len(samples)==2*N
        denominator=2*sum(r["targets"] for r in rows)
        base=np.array([r["separate"]["ms"] for r in samples])
        per_method={}
        for mode in MODES:
            cells=[row[mode] for row in samples]
            ms=np.array([r["ms"] for r in cells])
            n=sum(r["nonzero"] for r in cells)
            saving=float(np.median(1-ms/base))
            p50,p95=np.quantile(ms,(.5,.95)).tolist()
            per_method[mode]={"nonidentical_token_losses":n,
                              "max_abs_token_nll_shift":max(r["max_abs"] for r in cells),
                              "ppl_relative_shift":np.expm1(np.asarray([r["delta_sum"] for r in cells]).sum(axis=0)/denominator).tolist(),
                              "p50_p95_ms":[p50,p95],"paired_p50_saving":saving,
                              "median_peak_increment_bytes":median(r["peak_increment"] for r in cells),
                              "gate":n==0 and saving>=.15 and p95<=float(np.quantile(base,.95))}
        outputs[arm]=per_method
        raw[path.stem]=digest(path)
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"cohort":N,"cost":spec["all_document_cost"],
                      "outputs":outputs,"gates":{m:all(x[m]["gate"] for x in outputs.values()) for m in MODES[1:]}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    for mode,args in (("freeze",("work","data","parent","shape")),("run",("work","data","root","live")),
                      ("summary",("work","output"))):
        c=sub.add_parser(mode)
        for field in args:c.add_argument(field,type=Path)
        if mode=="run":c.add_argument("index",type=int,choices=range(len(ARMS)))
    a=p.parse_args()
    if a.phase=="freeze":freeze(a.work,a.data,a.parent,a.shape)
    elif a.phase=="run":run(a.work,a.data,a.root,a.live,a.index)
    else:summary(a.work,a.output)
