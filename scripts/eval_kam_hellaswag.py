#!/usr/bin/env python3
"""Evaluate matched frozen Llama adapters on labeled HellaSwag continuation choices."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_scifact_verification import RUNS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-hellaswag-continuation-matched-v1"
REVISION = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
SOURCE = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"
DEVICE = "NVIDIA L4"
COUNT = 10_042
BATCH_TOKENS = 8192
VOCAB_CHUNK = 128


def clean(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def freeze(work, root, weights):
    from pyarrow.parquet import read_table
    from prepare_kam_long_sparse import load_locked_tokenizer

    source = work/"hellaswag-validation.parquet"
    assert digest(source)==SOURCE
    rows = read_table(source).to_pylist()
    assert len(rows)==len({(r["source_id"],r["ind"]) for r in rows})==COUNT
    codec, token_file = load_locked_tokenizer(root)
    pins = read(weights)
    assert pins["tokenizer_sha256"]==digest(token_file)
    tokens,public = [],[]
    for row in rows:
        assert row["split"] in ("val","validation") and int(row["label"]) in range(4)
        context = clean(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        core = context.rstrip()
        trailing = context[len(core):]
        prefix=codec.encode(core,add_special_tokens=False,verbose=False)
        endings = [clean(x) for x in row["endings"]]
        assert len(endings)==4 and all(len(x)>0 for x in endings) and len(prefix)>0
        full = codec([core+trailing+" "+text for text in endings],add_special_tokens=False,verbose=False)["input_ids"]
        boundary=len(prefix)
        assert all(ids[:boundary]==prefix and len(ids)>boundary for ids in full)
        tails=[ids[boundary:] for ids in full]
        source_id = row["source_id"]
        kind = source_id.split("~",1)[0]
        assert kind in ("wikihow","activitynet")
        group = stable(source_id)
        identity = f"{row['ind']}-{group}"
        tokens.append({"id":identity,"prefix":prefix,"tails":tails})
        public.append({"id":identity,"gold":int(row["label"]),"source_sha256":group,
                       "kind":kind,"split_type":row["split_type"],
                       "ending_characters":list(map(len,endings)),"ending_tokens":list(map(len,tails)),
                       "widths":list(map(len,full)),"digest":keyed(tokens[-1])})
    assert len({r["kind"] for r in public})==2 and len({r["split_type"] for r in public})==2
    bundle=work/"hellaswag-inputs.json"
    write_json(bundle,tokens)
    write_json(work/"hellaswag-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),"publisher_sha256":SOURCE,"revision":REVISION,
                "tokenizer_sha256":digest(token_file),"model":pins["model"],"parent_weights_sha256":digest(weights),
                "inputs_sha256":digest(bundle),"cases":public,"checkpoints":pins["checkpoint_lock"]})


def batches(rows):
    rows.sort(key=lambda r:(-len(r[-1]),r[0],r[1]))
    position=0
    while position<len(rows):
        width=len(rows[position][-1])-1
        count=min(96,BATCH_TOKENS//width)
        assert count>0
        yield rows[position:position+count]
        position+=count


def run(work,root,index):
    import torch
    from torch.nn.functional import cross_entropy
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import pad
    from kam_adapter_preservation import model_identity
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name()==DEVICE
    file=work/"hellaswag-manifest.json"
    data=work/"hellaswag-inputs.json"
    spec=read(file)
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    assert spec["inputs_sha256"]==digest(data) and spec["model"]==list(model_identity(root)[:2])
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    seed,recipe,arm=RUNS[index]
    model,codec,stack,pin=load_checkpoint(root,seed,recipe,arm)
    expected=spec["checkpoints"].get(f"{seed}-{arm}")
    assert pin["adapter_sha256"]==(expected["checkpoint_sha256"] if expected else None)
    queue=[]
    for i,(material,case) in enumerate(zip(read(data),spec["cases"],strict=True)):
        assert material["id"]==case["id"] and keyed(material)==case["digest"]
        queue.extend((i,j,len(tail),material["prefix"]+tail) for j,tail in enumerate(material["tails"]))
    assert len(queue)==4*COUNT
    timings=defaultdict(float)
    out=np.full((COUNT,4),np.nan)
    with torch.inference_mode(),mixed_precision():
        for number,batch in enumerate(batches(queue)):
            ids,mask=pad([row[-1][:-1] for row in batch],codec.pad_token_id)
            assert ids.numel()<=BATCH_TOKENS
            positions=(mask.long().cumsum(-1)-1).clamp_min(0)
            stack.context(mask,False)
            torch.cuda.synchronize()
            start=perf_counter()
            hidden=model.model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=False).last_hidden_state
            lengths=[row[2] for row in batch]
            features=torch.cat([hidden[i,-length:] for i,length in enumerate(lengths)])
            targets=torch.tensor([t for row in batch for t in row[-1][-row[2]:]],device="cuda")
            parts=[]
            audit=0. if number==0 else None
            for x,y in zip(features.split(VOCAB_CHUNK),targets.split(VOCAB_CHUNK),strict=True):
                logits=model.lm_head(x).float()
                nll=cross_entropy(logits,y,reduction="none")
                if audit is not None:
                    checked=logits.logsumexp(dim=-1)-logits.gather(1,y[:,None])[:,0]
                    audit=max(audit,float((checked-nll).abs().max()))
                parts.append(nll)
            if audit is not None:
                assert audit<=.00002, audit
                timings["pilot_nll_max_delta"]=audit
            values=torch.stack([v.double().sum() for v in torch.cat(parts).split(lengths)]).tolist()
            elapsed=perf_counter()-start
            if number:
                timings["seconds"]+=elapsed
                timings["padded_tokens"]+=int(ids.numel())
                timings["gold_projection_rows"]+=int(len(targets))
                timings["presentations"]+=len(batch)
            for (i,j,_,_),loss in zip(batch,values,strict=True):
                out[i,j]=-loss
            if number and number%100==0:
                print(arm,seed,timings["presentations"],"timed choices",flush=True)
    assert np.isfinite(out).all() and out.shape==(COUNT,4)
    write_json(work/f"hellaswag-reader-{index}.json",
               {"identity":{"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],"manifest_sha256":digest(file),
                            "gpu":DEVICE,"torch":str(torch.__version__),"index":index,"seed":seed,"arm":arm,
                            "adapter_sha256":pin["adapter_sha256"]},
                "ids":[r["id"] for r in spec["cases"]],"loglikelihood":out.tolist(),"timing":dict(timings)})


def interval(diff, groups, salt):
    # Sample sources as chunks to bound Python's peak allocation.
    _, group_ids=np.unique(groups,return_inverse=True)
    sizes=np.bincount(group_ids)
    counts=np.bincount(group_ids,weights=diff.mean(axis=0))
    rng=np.random.default_rng(salt)
    samples=[]
    for _ in range(50):
        draw=rng.integers(len(sizes),size=(200,len(sizes)),dtype=np.int32)
        samples.append(counts[draw].sum(axis=1)/sizes[draw].sum(axis=1))
    return {"mean":float(diff.mean()),"by_seed":diff.mean(axis=1).tolist(),
            "ci95":np.quantile(np.concatenate(samples),(.025,.975)).tolist(),"sources":len(sizes)}


def summary(work,output):
    path=work/"hellaswag-manifest.json"
    spec=read(path)
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    cases=spec["cases"]
    gold=np.asarray([r["gold"] for r in cases])
    chars=np.asarray([r["ending_characters"] for r in cases])
    tokens=np.asarray([r["ending_tokens"] for r in cases])
    groups=np.asarray([r["source_sha256"] for r in cases])
    shortest=(chars.min(axis=1,keepdims=True)==chars)
    features={k:np.asarray([r[k] for r in cases]) for k in ("kind","split_type")}
    features["uniquely_shortest_gold"]=(shortest.sum(axis=1)==1)&shortest[np.arange(len(gold)),gold]
    raw={path.stem:digest(path)}
    measures=("character-normalized","sum","token-normalized")
    accuracy,ties,profile=defaultdict(list),defaultdict(list),defaultdict(list)
    for index,(seed,_,arm) in enumerate(RUNS):
        recorded=work/f"hellaswag-reader-{index}.json"
        row=read(recorded)
        tag=row["identity"]
        assert (tag["seed"],tag["arm"],tag["index"],tag["gpu"])==(seed,arm,index,DEVICE)
        assert tag["manifest_sha256"]==digest(path) and tag["source_sha256"]==spec["source_sha256"]
        assert row["ids"]==[r["id"] for r in cases]
        matrix=np.asarray(row["loglikelihood"])
        assert matrix.shape==(COUNT,4) and np.isfinite(matrix).all()
        for key,scores in zip(measures,(matrix/chars,matrix,matrix/tokens),strict=True):
            accuracy[key,arm].append(scores.argmax(axis=-1)==gold)
            ties[key,arm].append(int(((scores==scores.max(axis=-1,keepdims=True)).sum(axis=-1)>1).sum()))
        profile[arm].append(row["timing"])
        raw[recorded.stem]=digest(recorded)
    accuracy={key:np.stack(values) for key,values in accuracy.items()}
    table={}
    for i,metric in enumerate(measures):
        report={}
        for arm in ("pretrained","kam","dot"):
            values=accuracy[metric,arm]
            subsets={field:{str(level):{"n":int((features[field]==level).sum()),
                                       "accuracy":float(values[:,features[field]==level].mean())}
                             for level in sorted(set(features[field]))} for field in features}
            report[arm]={"accuracy":float(values.mean()),"by_seed":values.mean(axis=1).tolist(),
                         "ties_by_seed":ties[metric,arm],"strata":subsets}
        diff=accuracy[metric,"kam"].astype(float)-accuracy[metric,"dot"]
        report["paired"]=interval(diff,groups,744303+i)
        table[metric]=report
    primary=table[measures[0]]["paired"]
    passed=primary["mean"]>=.02 and primary["ci95"][0]>0 and sum(x>0 for x in primary["by_seed"])>=2
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"cases":COUNT,
                       "unique_source_ids":len(set(groups)),"primary_pass":passed,"scores":table,"gpu_profiles":dict(profile)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="phase",required=True)
    for mode,fields in (("freeze",("work","root","weights")),("run",("work","root")),("summary",("work","output"))):
        cmd=commands.add_parser(mode)
        for field in fields:cmd.add_argument(field,type=Path)
        if mode=="run":cmd.add_argument("index",type=int,choices=range(len(RUNS)))
    a=p.parse_args()
    if a.phase=="freeze":freeze(a.work,a.root,a.weights)
    elif a.phase=="run":run(a.work,a.root,a.index)
    else:summary(a.work,a.output)
