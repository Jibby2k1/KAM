#!/usr/bin/env python3
"""Test source commit and public release clocks on identical Mathlib candidate lists."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_scifact_verification import DEVICE, RUNS
from kam_math_kl_protocol import write_json
from prepare_kam_mathlib_clock import CLOCKS, NOISE, PROTOCOL, SURFACES, VERSIONS
from prepare_kam_qasper_sufficiency import read

CANDIDATE_LABELS="ABCDEFGHIJKLMNOP"
LAYOUTS=tuple(product(CLOCKS,SURFACES,NOISE,(False,True)))
SHARDS=2
CAP=4096
BATCH=12


def selected_by_clock(rows, module, name, clock, boundary):
    eligible=[r for r in rows if r["module"]==module and r["name"]==name and r[clock]<=boundary]
    return max(eligible,key=lambda item:item[clock])["id"]


def compose(codec,case,clock,surface,noise,reverse):
    statements=case["records"][::-1] if reverse else case["records"]
    clock_text={"commit":"source commit UTC timestamp","published":"GitHub release publication UTC timestamp"}[clock]
    if surface=="absolute":
        when=case["cutoff"]+" UTC"
    else:
        when=f"{case['relative_minutes']} minutes after the source commit UTC timestamp of {case['newer']}"
    lines=[]
    for label,row in zip(CANDIDATE_LABELS,statements,strict=True):
        review=""
        if row["id"]==case["review_decoy"]:
            date=case["cutoff"] if noise=="date-collision" else case["cutoff"].replace("2026","2025",1)
            review=f" | Review note timestamp {date}"
        lines.append(f"{label} | {row['module']} | {row['name']} | {row['version']}\n"
            f"Source commit {row['commit']} | GitHub publication {row['published']}{review}\n"
            f"Written header {row['name']} {row['statement']}")
    prompt=("Use only the archived Mathlib minor snapshots below. Pick the latest eligible record for "
            "the exact requested declaration address. A record becomes eligible at its named clock time. "
            "Ignore review notes when finding eligibility. Reply with its single letter.\n\n"
            +"\n\n".join(lines)
            +f"\n\nIn {case['module']}, find the source header written for {case['name']}. "
            +f"Use its {clock_text} as the eligibility clock. As of {when}, which option is the latest eligible?\n\nChoice:")
    text=codec.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    tokens=codec.encode(text,add_special_tokens=False,verbose=False)
    assert len(tokens)<=CAP,(case["id"],len(tokens))
    eligible=selected_by_clock(statements,case["module"],case["name"],clock,case["cutoff"])
    assert eligible==case["clock_targets"][clock]
    assigned=[r["id"] for r in statements].index(eligible)
    return tokens,15-assigned if reverse else assigned


def tokenize(work, root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    model,tokenizer=load_locked_tokenizer(root)
    manifest=work/"mathlib-clock-manifest.json"
    spec=read(manifest)
    raw=work/"mathlib-clock-inputs.json"
    assert spec["input_sha256"]==digest(raw)
    assert spec["protocol"]==PROTOCOL and spec["snapshot_count"]==len(VERSIONS)
    pairs=read(raw)
    assert [r["id"] for r in pairs]==[r["id"] for r in spec["cases"]]
    out=[]
    for case,pin in zip(pairs,spec["cases"],strict=True):
        assert len(case["records"])==len(pin["records"])==16
        for src,fixed in zip(case["records"],pin["records"],strict=True):
            assert {k:stable(v) if k=="statement" else v for k,v in src.items()}==fixed
        tokens=[]
        target={}
        for combo in LAYOUTS:
            ids,correct=compose(model,case,*combo)
            clock=combo[0]
            assert target.setdefault(clock,correct)==correct
            tokens.append(ids)
        assert target["commit"]!=target["published"]
        out.append({"id":case["id"],"target":target,"tokens":tokens})
    file=work/"mathlib-token-inputs.json"
    write_json(file,out)
    write_json(work/"mathlib-token-lock.json",{"protocol":PROTOCOL,"source_sha256":digest(manifest),
        "tokens_sha256":digest(file),"tokenizer_sha256":digest(tokenizer),"layout":LAYOUTS,
        "pairs":len(out),"max_tokens":max(len(x) for row in out for x in row["tokens"])})


def evaluate(work, root, checkpoints, index, shard):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits,pad

    assert torch.cuda.get_device_name()==DEVICE
    locks=work/"mathlib-token-lock.json"
    info=read(locks)
    assert info["protocol"]==PROTOCOL and info["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert info["source_sha256"]==digest(work/"mathlib-clock-manifest.json") and info["pairs"]==112
    assert tuple(map(tuple,info["layout"]))==LAYOUTS
    packet=work/"mathlib-token-inputs.json"
    assert info["tokens_sha256"]==digest(packet)
    rows=read(packet)[56*shard:56*(shard+1)]
    seed,recipe,arm=RUNS[index]
    model,tok,stack,load=load_checkpoint(root,seed,recipe,arm)
    pins=read(checkpoints/"wikitext-manifest.json")["checkpoint_lock"]
    if arm!="pretrained":
        assert load["adapter_sha256"]==pins[f"{seed}-{arm}"]["checkpoint_sha256"]
    letters=[tok.encode(c,add_special_tokens=False) for c in CANDIDATE_LABELS]
    assert all(len(x)==1 for x in letters) and len(set(c[0] for c in letters))==16
    basis=model.lm_head.weight.detach().index_select(0,torch.tensor([c[0] for c in letters],device="cuda"))
    plan=[(i,j,t) for i,row in enumerate(rows) for j,t in enumerate(row["tokens"])]
    batches=sorted(plan,key=lambda r:(len(r[-1]),r[0],r[1]))
    logits=np.empty((len(rows),len(LAYOUTS),16),dtype=np.float64)
    clocks=[]
    for at in range(0,len(batches),BATCH):
        now=batches[at:at+BATCH]
        data,mask=pad([r[-1] for r in now],tok.pad_token_id)
        if at==0:
            next_logits(model,stack,data,mask,projection=basis)
        torch.cuda.synchronize()
        clock=perf_counter()
        out,_=next_logits(model,stack,data,mask,projection=basis)
        numeric=out.tolist()
        clocks.append({"seconds":perf_counter()-clock,"width":data.size(1),"count":len(now)})
        for (i,j,_), value in zip(now,numeric,strict=True):
            logits[i,j]=value[::-1] if LAYOUTS[j][-1] else value
    assert np.isfinite(logits).all()
    file=work/f"mathlib-clock-reader-{index}-{shard}.json"
    write_json(file,{"protocol":PROTOCOL,"index":index,"seed":seed,"arm":arm,"recipe":recipe,"shard":shard,
        "adapter_sha256":load["adapter_sha256"],"tokens_lock_sha256":digest(locks),"gpu":DEVICE,
        "timing":clocks,"source_sha256":digest(Path(__file__)),
        "records":[{"id":r["id"],"target":r["target"],"canonical_logits":x.tolist()}
                   for r,x in zip(rows,logits,strict=True)]})


def winning(scores,target):
    target_score=np.take_along_axis(scores,target[...,None],axis=-1)[...,0]
    return (target_score==scores.max(axis=-1)) & ((scores==target_score[...,None]).sum(axis=-1)==1)


def summarize(work):
    manifest=work/"mathlib-clock-manifest.json"
    lock=work/"mathlib-token-lock.json"
    meta,consistency=read(manifest),read(lock)
    assert meta["protocol"]==consistency["protocol"]==PROTOCOL and consistency["source_sha256"]==digest(manifest)
    rows=meta["cases"]
    assert len(rows)==112
    eras=np.asarray([r["newer"] for r in rows])
    clock_targets=[{clock:[d["id"] for d in row["records"]].index(row["clock_targets"][clock]) for clock in CLOCKS}
                   for row in rows]
    archive={manifest.stem:digest(manifest),lock.stem:digest(lock)}
    data=defaultdict(list)
    repo=set()
    for index,(seed,recipe,arm) in enumerate(RUNS):
        combined=[]
        for shard in range(SHARDS):
            path=work/f"mathlib-clock-reader-{index}-{shard}.json"
            result=read(path)
            assert (result["protocol"],result["index"],result["seed"],result["recipe"],result["arm"],result["shard"])==(
                PROTOCOL,index,seed,recipe,arm,shard)
            assert result["tokens_lock_sha256"]==digest(lock) and result["gpu"]==DEVICE
            repo.add(result["source_sha256"])
            archive[path.stem]=digest(path)
            combined.extend(result["records"])
        assert [r["id"] for r in combined]==[r["id"] for r in rows]
        assert [r["target"] for r in combined]==clock_targets
        scores=np.array([r["canonical_logits"] for r in combined])
        assert scores.shape==(len(rows),len(LAYOUTS),16) and np.isfinite(scores).all()
        data[arm].append(scores)
    assert len(repo)==1
    indices={(clock,surface,noise,order):j for j,(clock,surface,noise,order) in enumerate(LAYOUTS)}
    estimates={}
    matrices={}
    for arm,entries in data.items():
        values=np.stack(entries)
        cells={}
        for surface,noise in product(SURFACES,NOISE):
            truth=np.asarray([[r[clock] for clock in CLOCKS] for r in clock_targets])
            order_scores=np.stack([values[:,:,indices[clock,surface,noise,reverse]]
                for clock,reverse in product(CLOCKS,(False,True))],axis=2).reshape(len(values),len(rows),2,2,16)
            wins=winning(order_scores,np.broadcast_to(truth[None,:,:,None],order_scores.shape[:-1]))
            pooled=winning(order_scores.mean(axis=3),np.broadcast_to(truth[None,:,:],order_scores.shape[:-2]))
            pair=pooled.all(axis=-1)
            cell=surface+"-"+noise
            matrices[arm,cell]=pair.astype(float)
            cells[cell]={"paired_clock_accuracy":float(pair.mean()),"pooled_clock_accuracy":pooled.mean(axis=(0,1)).tolist(),
                         "same_both_placements":float(wins.all(axis=3).mean()),
                         "all_four_strict":float(wins.all(axis=(2,3)).mean()),
                         "paired_by_seed":pair.mean(axis=1).tolist(),
                         "paired_by_release":{str(era):float(pair[:,eras==era].mean()) for era in np.unique(eras)}}
        estimates[arm]=cells
    cross={}
    rng=np.random.default_rng(734493)
    draws=rng.integers(len(rows),size=(10000,len(rows)))
    for surface,noise in product(SURFACES,NOISE):
        name=surface+"-"+noise
        dif=matrices["kam",name]-matrices["dot",name]
        results=dif.mean(axis=0)[draws].mean(axis=-1)
        cross[name]={"change":float(dif.mean()),"case_bootstrap95":np.quantile(results,(.025,.975)).tolist(),
                     "seeds":dif.mean(axis=1).tolist()}
    return {"protocol":PROTOCOL,"n":len(rows),"raw_sha256":archive,"typed_oracle_pair_accuracy":1.,
            "estimate":estimates,"kam_minus_dot":cross,"reader_source_sha256":repo.pop()}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="phase",required=True)
    for phase,fields in (("tokenize",("work","root")),("evaluate",("work","root","checkpoints")),
                        ("summary",("work","output"))):
        cmd=stages.add_parser(phase)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if phase=="evaluate":
            cmd.add_argument("--index",required=True,type=int,choices=range(len(RUNS)))
            cmd.add_argument("--shard",required=True,type=int,choices=range(SHARDS))
    args=cli.parse_args()
    if args.phase=="tokenize":
        tokenize(args.work,args.root)
    elif args.phase=="evaluate":
        evaluate(args.work,args.root,args.checkpoints,args.index,args.shard)
    else:
        write_json(args.output,summarize(args.work))
