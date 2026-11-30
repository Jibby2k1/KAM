#!/usr/bin/env python3
"""Select a physically smaller fixed support bank before held-out evaluation."""

import argparse
from contextlib import contextmanager
from math import exp, expm1
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_fixed_support_ablation import DOMAINS, STRIDE, TARGETS, WIDTH
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-fixed-support-mass-pruning-v1"
CAPS = (16,32,64,128,256)
SCHEMES = ("full","uniform32","uniform64","uniform128","layerwise")
FIT = 20
MASS = .999
QUALITY = .001


def freeze(work,temp,holdout):
    original=temp/"support-temperature-manifest.json"
    payload=temp/"support-temperature-dev-inputs.json"
    target=holdout/"support-ablation-manifest.json"
    main=read(original)
    assert main["validation_inputs_sha256"]==digest(payload) and main["target_manifest_sha256"]==digest(target)
    docs=read(payload)
    assert [(r["id"],keyed(r["tokens"])) for r in docs]==[(r["id"],r["digest"]) for r in main["dev_cases"]]
    docs.sort(key=lambda r:stable(PROTOCOL+r["id"]))
    assert len(docs)==32 and len({r["id"] for r in docs})==32
    write_json(work/"support-pruning-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"original_sha256":digest(original),
                "dev_input_sha256":digest(payload),"test_sha256":digest(target),"publisher_data_pins":main["pins"],
                "tokenizer_sha256":main["tokenizer_sha256"],"model":main["model"],
                "fit_ids":[r["id"] for r in docs[:FIT]],"validation_ids":[r["id"] for r in docs[FIT:]]})


@contextmanager
def compact(stack,indices):
    import torch

    original=[]
    try:
        for module,keep in zip(stack.modules,indices,strict=True):
            key,val=module.keys,module.experts.values
            original.append((module,key,val))
            if len(keep)==len(key):
                continue
            args=torch.tensor(keep,device=key.device,dtype=torch.long)
            module.keys=key.index_select(0,args)
            module.experts.values=torch.nn.Parameter(val.index_select(0,args),requires_grad=False)
        yield
    finally:
        for module,key,val in original:
            module.keys=key
            module.experts.values=val


@contextmanager
def observe(stack,handler):
    handles=[]
    try:
        for index,module in enumerate(stack.modules):
            def record(_module,args,layer=index):
                handler(layer,args[1])
            handles.append(module.experts.register_forward_pre_hook(record))
        yield
    finally:
        for handle in handles:handle.remove()


def bank_groups(masses):
    orders=[]; budgets=[]
    for matrix in masses:
        assert np.isfinite(matrix).all() and matrix.min()>=0 and matrix.sum()>0
        order=sorted(range(len(matrix)),key=lambda i:(-matrix[i],i))
        chosen=next(cap for cap in CAPS if matrix[order[:cap]].sum()/matrix.sum()>=MASS)
        orders.append(order)
        budgets.append(chosen)
    capacities={"full":[CAPS[-1]]*len(orders),"layerwise":budgets}
    for k in (32,64,128):
        capacities[f"uniform{k}"]=[k]*len(orders)
    return {name:[sorted(order[:n]) for order,n in zip(orders,capacities[name],strict=True)] for name in SCHEMES}


def run(work,temp,holdout,root,live,index,phase):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    manifest=work/"support-pruning-manifest.json"
    plan=read(manifest)
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==digest(Path(__file__))
    assert torch.cuda.get_device_name()==DEVICE and plan["model"]==list(model_identity(root)[:2])
    assert plan["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    seed=SEEDS[index]
    model,_=load_registered_model(root)
    pinned=plan["publisher_data_pins"][str(seed)]
    stack=read_adapter(model,root,live,seed,"kam",pinned)
    assert len(stack.modules)==4 and all(len(m.keys)==CAPS[-1] for m in stack.modules)
    identity={"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"source_sha256":plan["source_sha256"],
              "gpu":DEVICE,"torch":str(torch.__version__),"seed":seed,"pin":pinned}

    def load(rows):
        return torch.tensor([r["tokens"] for r in rows],device="cuda",dtype=torch.long)

    def prefill(ids):
        return model.model(input_ids=ids[:-1][None,:],use_cache=False).last_hidden_state[0]

    def loss(state,ids):
        gold=ids[-TARGETS:]
        return float(torch.stack([cross_entropy(model.lm_head(h).float(),y,reduction="sum").double()
                                  for h,y in zip(state[-TARGETS:].split(STRIDE),gold.split(STRIDE),strict=True)]).sum())

    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        if phase=="validation":
            source=temp/"support-temperature-dev-inputs.json"
            assert digest(source)==plan["dev_input_sha256"]
            indexed={r["id"]:r for r in read(source)}
            assert set(indexed)==set(plan["fit_ids"])|set(plan["validation_ids"])
            masses=np.zeros((4,CAPS[-1]))
            def fit(layer,route):
                values=route.weights.float().cpu().numpy().ravel().astype(float)
                ids=route.indices.cpu().numpy().ravel()
                masses[layer]+=np.bincount(ids,weights=values,minlength=CAPS[-1])
            with observe(stack,fit):
                for ids in load([indexed[k] for k in plan["fit_ids"]]):prefill(ids)
            maps=bank_groups(masses)
            sequence=load([indexed[k] for k in plan["validation_ids"]])
            measured={}
            for name in SCHEMES:
                with compact(stack,maps[name]):
                    measured[name]=[loss(prefill(ids),ids) for ids in sequence]
            assert all(np.isfinite(x).all() for x in measured.values())
            write_json(work/f"support-pruning-validation-{index}.json",
                       {"identity":identity,"fit_ids":plan["fit_ids"],"validation_ids":plan["validation_ids"],
                        "maps":maps,"mass_by_layer":masses.tolist(),"report_nll":measured})
            return
        select=work/"support-pruning-selection.json"
        chosen=read(select)
        found=work/f"support-pruning-validation-{index}.json"
        native=read(found)
        assert native["identity"]==identity and chosen["manifest_sha256"]==digest(manifest)
        assert chosen["validation_sha256"][found.stem]==digest(found)
        caps=native["maps"][chosen["scheme"]]
        all_caps=native["maps"]["full"]
        target=holdout/"support-ablation-manifest.json"
        cases=read(target)
        payload=holdout/"support-ablation-inputs.json"
        assert digest(target)==plan["test_sha256"] and digest(payload)==cases["inputs_sha256"]
        panel=read(payload)
        result={}
        for domain in DOMAINS:
            rows=panel[domain]
            assert [(r["id"],keyed(r["tokens"])) for r in rows]==[(r["id"],r["digest"]) for r in cases["checks"][domain]]
            seq=load(rows)
            kept=[torch.tensor([i in set(cap) for i in range(CAPS[-1])],device="cuda",dtype=torch.bool) for cap in caps]
            stats=torch.zeros((4,4),dtype=torch.float64,device="cuda")
            def audit(layer,route):
                accessible=kept[layer][route.indices]
                stats[layer,0]+=len(route.indices)
                stats[layer,1]+=accessible.all(-1).sum()
                stats[layer,2]+=(route.weights.double()*accessible).sum()
                stats[layer,3]+=route.weights.double().sum()
            with observe(stack,audit):
                for ids in seq:prefill(ids)
            rows_out=[]
            for mode,indices in (("full",all_caps),("compact",caps)):
                with compact(stack,indices):prefill(seq[0])
            for i,ids in enumerate(seq):
                cells={}
                for repeat in range(2):
                    order=("full","compact") if (i+repeat+index)%2==0 else ("compact","full")
                    for mode in order:
                        with compact(stack,all_caps if mode=="full" else caps):
                            torch.cuda.synchronize()
                            resident=torch.cuda.memory_allocated()
                            torch.cuda.reset_peak_memory_stats()
                            start=perf_counter()
                            hidden=prefill(ids)
                            torch.cuda.synchronize()
                            elapsed=perf_counter()-start
                            peak=torch.cuda.max_memory_allocated()-resident
                            nll=loss(hidden,ids)
                        cells.setdefault(mode,[]).append({"nll":nll,"prefill_ms":1000*elapsed,
                                                         "prefill_peak_increment_bytes":peak})
                assert all(n[0]["nll"]==n[1]["nll"] for n in cells.values())
                rows_out.append(cells)
            result[domain]={"ids":[r["id"] for r in rows],"rows":rows_out,"native_route":stats.tolist()}
        write_json(work/f"support-pruning-test-{index}.json",
                   {"identity":identity,"chosen_sha256":digest(select),"retained_keys":[len(x) for x in caps],"results":result})


def choose(work):
    manifest=work/"support-pruning-manifest.json"
    plan=read(manifest)
    candidates=[]
    signed={}
    limits={}
    for index,s in enumerate(SEEDS):
        path=work/f"support-pruning-validation-{index}.json"
        row=read(path)
        ident=row["identity"]
        assert (ident["source_sha256"],ident["manifest_sha256"],ident["seed"],ident["pin"])==(
            plan["source_sha256"],digest(manifest),s,plan["publisher_data_pins"][str(s)])
        assert row["fit_ids"]==plan["fit_ids"] and row["validation_ids"]==plan["validation_ids"]
        candidates.append(row)
        signed[path.stem]=digest(path)
    for name in SCHEMES:
        deltas=[expm1((np.mean(x["report_nll"][name])-np.mean(x["report_nll"]["full"]))/TARGETS) for x in candidates]
        sizes=[sum(map(len,row["maps"][name])) for row in candidates]
        limits[name]={"per_seed_penalty":deltas,"key_counts":sizes,"pass":all(d<=QUALITY for d in deltas)}
    chosen=min((n for n in SCHEMES if limits[n]["pass"]),key=lambda n:(np.mean(limits[n]["key_counts"]),n))
    write_json(work/"support-pruning-selection.json",
               {"protocol":PROTOCOL,"manifest_sha256":digest(manifest),"validation_sha256":signed,
                "scheme":chosen,"all_candidates":limits})


def summary(work,target,output):
    from eval_kam_live_policy_swap import estimate

    manifest=work/"support-pruning-manifest.json"
    selection=work/"support-pruning-selection.json"
    reference=target/"support-ablation-manifest.json"
    plan,pick,held=map(read,(manifest,selection,reference))
    assert digest(reference)==plan["test_sha256"] and pick["manifest_sha256"]==digest(manifest)
    signed={manifest.stem:digest(manifest),selection.stem:digest(selection),**pick["validation_sha256"]}
    rows=[]
    for i,seed in enumerate(SEEDS):
        path=work/f"support-pruning-test-{i}.json"
        packet=read(path)
        assert packet["identity"]["seed"]==seed and packet["identity"]["manifest_sha256"]==digest(manifest)
        assert packet["chosen_sha256"]==digest(selection)
        assert sum(packet["retained_keys"])==pick["all_candidates"][pick["scheme"]]["key_counts"][i]
        rows.append(packet)
        signed[path.stem]=digest(path)
    key_saving=1-float(np.mean([sum(r["retained_keys"]) for r in rows]))/(4*CAPS[-1])
    results={}
    for domain in DOMAINS:
        cells=[r["results"][domain] for r in rows]
        assert all(r["ids"]==[x["id"] for x in held["checks"][domain]] for r in cells)
        values={}
        times={}
        for name in ("full","compact"):
            values[name]=np.asarray([[x[name][0]["nll"] for x in r["rows"]] for r in cells])
            times[name]=np.asarray([[t["prefill_ms"] for x in r["rows"] for t in x[name]] for r in cells])
        effect=estimate(values["compact"]-values["full"],np.full(len(cells[0]["rows"]),TARGETS),exp_transform=True)
        p50=float(np.median(1-times["compact"]/times["full"]))
        quantiles={key:np.quantile(a,(.5,.95)).tolist() for key,a in times.items()}
        native=np.asarray([x["native_route"] for x in cells])
        results[domain]={"perplexity":{k:exp(float(a.mean()/TARGETS)) for k,a in values.items()},
                         "relative_change":effect,"paired_p50_saving":p50,"timing_ms":quantiles,
                         "native_top4_containment":(native[:,:,1]/native[:,:,0]).tolist(),
                         "native_weight_retention":(native[:,:,2]/native[:,:,3]).tolist(),
                         "prefill_peak_increment_bytes":{name:float(np.median([
                             m["prefill_peak_increment_bytes"] for c in cells for row in c["rows"] for m in row[name]]))
                             for name in ("full","compact")},
                         "gate":key_saving>=.4 and effect["paired95"][1]<=QUALITY and p50>=.03 and
                             quantiles["compact"][1]<=quantiles["full"][1]}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":signed,"selection":pick,"mean_key_reduction":key_saving,
                       "outcomes":results,"promotion_gate":all(x["gate"] for x in results.values())})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for mode,fields in (("freeze",("work","temp","holdout")),("choose",("work",)),
                        ("validation",("work","temp","holdout","root","live")),
                        ("test",("work","temp","holdout","root","live")),("summary",("work","holdout","output"))):
        c=sub.add_parser(mode)
        for name in fields:c.add_argument(name,type=Path)
        if mode in ("validation","test"):c.add_argument("index",type=int,choices=range(len(SEEDS)))
    a=parser.parse_args()
    if a.stage=="freeze":freeze(a.work,a.temp,a.holdout)
    elif a.stage=="choose":choose(a.work)
    elif a.stage=="summary":summary(a.work,a.holdout,a.output)
    else:run(a.work,a.temp,a.holdout,a.root,a.live,a.index,a.stage)
