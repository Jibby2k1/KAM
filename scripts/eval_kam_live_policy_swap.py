#!/usr/bin/env python3
"""Cross live-token selector training and inference with frozen Llama weights."""

import argparse
from math import exp, expm1, fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from benchmark_kam_guarded_shared_kv import CORPORA, half_gap
from eval_kam_wikitext_full import DEVICE, STRIDE, read_adapter, target_windows
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-live-token-train-inference-cross-v1"
TRAIN=("soft-linear","top4-linear")
INFERENCE=("soft","top4")
WIDTH=8192
QUESTIONS=64


def run(work, wiki, retrieval, root, live, seed, trained, modality):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from kam_adapter_preservation import load_registered_model
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name()==DEVICE
    wiki_meta=wiki/"wikitext-manifest.json"
    corpus=read(wiki_meta)
    locked=corpus["checkpoint_lock"][f"{seed}-{trained}"]
    model,codec=load_registered_model(root)
    adapter=read_adapter(model,root,live,seed,trained,locked)
    assert digest(root/"model"/"tokenizer.json")==corpus["tokenizer_sha256"]
    length=len(adapter.modules)
    expected=trained.startswith("top4")
    assert all(bool(m.sparse)==expected for m in adapter.modules) and length==4

    def select(mode):
        for layer in adapter.modules:
            layer.sparse.fill_(mode=="top4")

    tape={}
    if modality=="wikitext":
        data=wiki/"wikitext-tokens.json"
        assert digest(data)==corpus["input_sha256"]
        packet=read(data)
        tok=torch.tensor(packet["tokens"],dtype=torch.long,device="cuda")
        arts=np.asarray(packet["articles"])
        targets=corpus["score_count"]
        assert tok.numel()-1==targets and len(arts)==tok.numel()
        count=np.asarray(corpus["article_score_counts"])
        output={key:np.zeros(len(count)) for key in INFERENCE}
        windows=list(target_windows(tok.numel(),WIDTH,STRIDE))
        clocks={key:[] for key in INFERENCE}
        with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for i,(old,begin,end) in enumerate(windows):
                data=tok[old:end-1].reshape(1,-1)
                response=tok[begin:end]
                labels=arts[begin:end]
                assert old<=begin-1 and len(response)>0 and data.shape[1]<=WIDTH
                order=INFERENCE if (i+SEEDS.index(seed))%2==0 else INFERENCE[::-1]
                for mode in order:
                    select(mode)
                    with mixed_precision():
                        torch.cuda.synchronize()
                        start=perf_counter()
                        h=model.model(input_ids=data,use_cache=False).last_hidden_state[0,-len(response):]
                        loss=torch.cat([F.cross_entropy(model.lm_head(part).float(),g,reduction="none")
                           for part,g in zip(h.split(256),response.split(256),strict=True)]).tolist()
                        clocks[mode].append(perf_counter()-start)
                    assert len(loss)==len(labels) and np.isfinite(loss).all()
                    output[mode]+=np.bincount(labels,weights=loss,minlength=len(count))
        assert np.bincount(arts[1:],minlength=len(count)).tolist()==count.tolist()
        tape={"loss":{k:v.tolist() for k,v in output.items()},"number_of_targets":targets,"clocks":clocks}
        geometry=digest(wiki_meta)
    else:
        corpus_name=modality
        source=retrieval/corpus_name/"mirror-manifest.json"
        wanted=read(retrieval/"guarded-kv-lock.json")
        raw=retrieval/corpus_name/"mirror-inputs.json"
        manifest=read(source)
        assert wanted["corpora"][corpus_name]["manifest_sha256"]==digest(source)
        assert manifest["inputs_sha256"]==digest(raw)
        rows=read(raw)
        assert [r["id"] for r in rows]==[r["id"] for r in manifest["panels"]] and len(rows)==QUESTIONS
        letters=[codec.encode(k,add_special_tokens=False) for k in "AB"]
        assert len(letters[0])==len(letters[1])==1 and letters[0]!=letters[1]
        choices=[p[0] for p in letters]
        outcomes=[]
        with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for i,row in enumerate(rows):
                # The copy is a test reference. Both policies score identical full prompts.
                source_ids=[row["prefixes"][str(WIDTH)]+suffix for suffix in row["suffixes"]]
                ids=torch.tensor(source_ids,device="cuda",dtype=torch.long)
                assert ids.shape==(2,WIDTH)
                entry={"id":row["id"],"gold_slot_first":row["labels"][0],"scores":{}}
                order=INFERENCE if (i+SEEDS.index(seed))%2==0 else INFERENCE[::-1]
                for mode in order:
                    select(mode)
                    with mixed_precision():
                        h=model.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
                        x=model.lm_head(h)[:,choices].float().tolist()
                    assert np.isfinite(x).all()
                    entry["scores"][mode]=x
                outcomes.append(entry)
        tape={"questions":outcomes}
        geometry=digest(source)
    out=work/f"selector-swap-{seed}-{trained}-{modality}.json"
    write_json(out,{"protocol":PROTOCOL,"gpu":DEVICE,"seed":seed,"trained":trained,"modality":modality,
        "torch":str(torch.__version__),"source_sha256":digest(Path(__file__)),"parent_sha256":geometry,
        "checkpoint":locked,"results":tape})


def contrasts(a,b,c,d):
    return {"trained_selector":(c+d-a-b)/2,
            "inference_selector":(b+d-a-c)/2,
            "interaction":d-c-b+a,
            "usual_hard_minus_usual_soft":d-a,
            "apply_hard_after_soft_training":b-a,
            "apply_hard_after_hard_training":d-c}


def estimate(ds,counts,exp_transform=False):
    draws=np.random.default_rng(734317).integers(len(counts),size=(10000,len(counts)))
    norm=counts.sum()
    change=ds.mean(axis=0)
    vals=change[draws].sum(axis=1)/counts[draws].sum(axis=1)
    mean=float(change.sum()/norm)
    per_seed=[float(r.sum()/norm) for r in ds]
    if exp_transform:
        mean=expm1(mean)
        vals=np.expm1(vals)
        per_seed=[expm1(x) for x in per_seed]
    return {"mean":mean,"paired95":np.quantile(vals,(.025,.975)).tolist(),"seeds":per_seed}


def summarize(work,wiki,retrieval):
    wiki_manifest=wiki/"wikitext-manifest.json"
    spec=read(wiki_manifest)
    counts=np.asarray(spec["article_score_counts"])
    archive,profiles,sources={},{},set()
    for modality in ("wikitext",*CORPORA):
        punct=wiki_manifest if modality=="wikitext" else retrieval/modality/"mirror-manifest.json"
        raw=read(punct)
        selected={}
        for trained in TRAIN:
            data={k:[] for k in INFERENCE}
            for seed in SEEDS:
                receipt=work/f"selector-swap-{seed}-{trained}-{modality}.json"
                result=read(receipt)
                assert (result["protocol"],result["seed"],result["trained"],result["modality"],result["gpu"])==(
                    PROTOCOL,seed,trained,modality,DEVICE)
                assert result["parent_sha256"]==digest(punct) and result["checkpoint"]==spec["checkpoint_lock"][f"{seed}-{trained}"]
                sources.add((result["source_sha256"],result["torch"]))
                archive[receipt.stem]=digest(receipt)
                tape=result["results"]
                if modality=="wikitext":
                    assert tape["number_of_targets"]==spec["score_count"]
                    for mode in INFERENCE:
                        data[mode].append(tape["loss"][mode])
                else:
                    assert [r["id"] for r in tape["questions"]]==[r["id"] for r in raw["panels"]]
                    for mode in INFERENCE:
                        wins=[half_gap(r["scores"][mode])*(1-2*r["gold_slot_first"])>0 for r in tape["questions"]]
                        data[mode].append(wins)
            for mode in INFERENCE:
                selected[trained,mode]=np.asarray(data[mode],dtype=float)
        scale=counts if modality=="wikitext" else np.ones(QUESTIONS)
        effects=contrasts(*(selected[tr,mode] for tr in TRAIN for mode in INFERENCE))
        averages={}
        for (trained,mode),scores in selected.items():
            results=[fsum(r)/scale.sum() for r in scores]
            value=float(np.mean(results))
            if modality=="wikitext":
                value=exp(value)
                results=list(map(exp,results))
            averages[f"{trained}-as-{mode}"]={"value":value,"individual":results}
        profiles[modality]={"cells":averages,
            "effects":{name:estimate(v,scale,exp_transform=modality=="wikitext") for name,v in effects.items()}}
    assert len(sources)==1
    return {"protocol":PROTOCOL,"raw_sha256":archive,"width":WIDTH,"tasks":profiles,"runtime":list(sources)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for action,fields in (("run",("work","wiki","retrieval","root","live")),("summary",("work","wiki","retrieval","output"))):
        cmd=commands.add_parser(action)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if action=="run":
            cmd.add_argument("seed",type=int,choices=SEEDS)
            cmd.add_argument("trained",choices=TRAIN)
            cmd.add_argument("modality",choices=("wikitext",*CORPORA))
    a=parser.parse_args()
    if a.action=="run":
        run(a.work,a.wiki,a.retrieval,a.root,a.live,a.seed,a.trained,a.modality)
    else:
        write_json(a.output,summarize(a.work,a.wiki,a.retrieval))
