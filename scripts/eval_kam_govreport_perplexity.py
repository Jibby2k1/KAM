#!/usr/bin/env python3
"""Score every next token within each complete LongBench GovReport input."""

import argparse
from collections import defaultdict
import json
from math import exp
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_wikitext_full import DEVICE, read_adapter, target_windows
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-govreport-untruncated-perplexity-v1"
MEMBER="data/gov_report.jsonl"
MEMBER_SHA="d28112beb3a9b41d80aa390837fa1a31c9e3da84a5262009c97585cc49f597c4"
CONTEXTS=(4096,8192)
STRIDE=2048
ARMS=("kam","dot","top4-linear","soft-linear")
RUNS=((0,"base-flash"),*((seed,arm) for seed in SEEDS for arm in ARMS))
SOURCE=Path(__file__)


def freeze(work,root,archive,checkpoints):
    from prepare_kam_long_sparse import load_locked_tokenizer

    from hashlib import sha256

    with ZipFile(archive) as container:
        raw=container.read(MEMBER)
    assert sha256(raw).hexdigest()==MEMBER_SHA
    records=[json.loads(row) for row in raw.splitlines()]
    assert len(records)==len({r["_id"] for r in records})==200
    codec,token=load_locked_tokenizer(root)
    parent=read(checkpoints)
    assert parent["tokenizer_sha256"]==digest(token)
    found=[]
    path=work/"govreport-tokens.u32"
    with path.open("wb") as stream:
        for at in range(0,len(records),8):
            part=records[at:at+8]
            encoded=codec([r["context"] for r in part],add_special_tokens=False,verbose=False)["input_ids"]
            for data,ids in zip(part,encoded,strict=True):
                assert data["dataset"]=="gov_report" and data["language"]=="en" and len(ids)>1
                found.append({"id":data["_id"],"start":stream.tell()//4,"tokens":len(ids),
                              "document_sha256":stable(data["context"])})
                stream.write(np.asarray(ids,dtype="<u4").tobytes())
    stats=sum(x["tokens"]-1 for x in found)
    assert stats==2_047_873 and len({x["document_sha256"] for x in found})==200
    pins={f"{seed}-{arm}":parent["checkpoint_lock"][f"{seed}-{arm}"] for seed,arm in RUNS}
    write_json(work/"govreport-ppl-manifest.json",{"protocol":PROTOCOL,"source_archive_sha256":digest(archive),
        "publisher_member_sha256":MEMBER_SHA,"publisher_member":MEMBER,"tokenizer_sha256":digest(token),
        "parent_checkpoint_lock_sha256":digest(checkpoints),"model":parent["model"],"checkpoint_lock":pins,
        "contexts":CONTEXTS,"stride":STRIDE,"inputs_sha256":digest(path),"reports":found,"targets":stats})


def measure(work,root,owner,idx,pilot):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    assert torch.cuda.get_device_name()==DEVICE
    spec=work/"govreport-ppl-manifest.json"
    locked=read(spec)
    assert locked["protocol"]==PROTOCOL and locked["publisher_member_sha256"]==MEMBER_SHA
    assert locked["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert list(model_identity(root)[:2])==locked["model"]
    assert tuple(locked["contexts"])==CONTEXTS and locked["stride"]==STRIDE
    seed,arm=RUNS[idx]
    pinned=locked["checkpoint_lock"][f"{seed}-{arm}"]
    pilot_file=work/"govreport-ppl-pilot.json"
    identity={"protocol":PROTOCOL,"device":DEVICE,"torch":str(torch.__version__),"source_sha256":digest(SOURCE),
              "manifest_sha256":digest(spec),"dtype":"bfloat16"}
    if not pilot:
        prior=read(pilot_file)
        assert prior["identity"]==identity and prior["gate"]
    model,_=load_registered_model(root)
    stack=read_adapter(model,root,owner,seed,arm,pinned)
    assert (stack is None)==(arm=="base-flash")
    if stack is not None:
        assert len(stack.modules)==4

    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        if pilot:
            generator=torch.Generator(device="cuda").manual_seed(736133)
            checks={}
            for context in CONTEXTS:
                synthetic=torch.randint(200,4096,(1,context+1),generator=generator,device="cuda")
                hs=model.model(input_ids=synthetic[:,:-1],use_cache=False).last_hidden_state[0,-STRIDE:]
                logits=model.lm_head(hs[-113:]).float()
                labels=synthetic[0,-113:]
                fused=F.cross_entropy(logits,labels,reduction="none")
                independent=logits.logsumexp(-1)-logits.gather(1,labels[:,None])[:,0]
                max_err=float((fused-independent).abs().max())
                assert max_err<=.00002
                torch.cuda.synchronize()
                mark=perf_counter()
                for chunk in hs.split(256):
                    model.lm_head(chunk).float().sum().item()
                checks[str(context)]={"loss_max_error":max_err,"readout_seconds":perf_counter()-mark}
            write_json(pilot_file,{"identity":identity,"seed":seed,"arm":arm,"checks":checks,"gate":True})
            return
        file=work/"govreport-tokens.u32"
        assert digest(file)==locked["inputs_sha256"]
        sequence=torch.from_numpy(np.fromfile(file,dtype="<u4").astype(np.int64)).cuda()
        specs=locked["reports"]
        assert sequence.numel()==sum(r["tokens"] for r in specs)
        result={}
        for width in CONTEXTS:
            counts,total=0,[]
            clocks=[]
            torch.cuda.reset_peak_memory_stats()
            for doc in specs:
                a,n=doc["start"],doc["tokens"]
                ids=sequence[a:a+n]
                assert len(ids)==n
                piece_count,chunk_losses=0,[]
                torch.cuda.synchronize()
                mark=perf_counter()
                for left,begin,end in target_windows(n,width,STRIDE):
                    assert 0<=left<=begin-1 and end-left-1<=width and begin==piece_count+1
                    targets=ids[begin:end]
                    states=model.model(input_ids=ids[left:end-1][None,:],use_cache=False).last_hidden_state[0,-len(targets):]
                    losses=[F.cross_entropy(model.lm_head(part).float(),label,reduction="sum").double()
                          for part,label in zip(states.split(256),targets.split(256),strict=True)]
                    chunk_losses.append(torch.stack(losses).sum())
                    piece_count+=len(targets)
                assert piece_count==n-1
                total.append(float(torch.stack(chunk_losses).sum()))
                clocks.append(perf_counter()-mark)
                counts+=piece_count
            assert counts==locked["targets"] and np.isfinite(total).all()
            result[str(width)]={"nll_by_report":total,"seconds_by_report":clocks,"targets":counts,
                                "peak_bytes":torch.cuda.max_memory_allocated()}
    write_json(work/f"govreport-ppl-{seed}-{arm}.json",{"identity":identity,"seed":seed,"arm":arm,
        "checkpoint":pinned,"report_ids":[r["id"] for r in specs],"results":result,"pilot_sha256":digest(pilot_file)})


def summarize(work):
    from eval_kam_live_policy_swap import estimate

    manifest=work/"govreport-ppl-manifest.json"
    token=read(manifest)
    calibration=work/"govreport-ppl-pilot.json"
    pilot=read(calibration)
    ident=pilot["identity"]
    assert ident["manifest_sha256"]==digest(manifest) and ident["source_sha256"]==digest(SOURCE) and pilot["gate"]
    ids=[r["id"] for r in token["reports"]]
    counts=np.array([r["tokens"]-1 for r in token["reports"]])
    assert int(counts.sum())==token["targets"]
    raw={p.stem:digest(p) for p in (manifest,calibration)}
    values=defaultdict(list)
    profile=defaultdict(list)
    for seed,arm in RUNS:
        file=work/f"govreport-ppl-{seed}-{arm}.json"
        receipt=read(file)
        assert (receipt["seed"],receipt["arm"])==(seed,arm) and receipt["identity"]==ident
        assert receipt["pilot_sha256"]==digest(calibration) and receipt["report_ids"]==ids
        assert receipt["checkpoint"]==token["checkpoint_lock"][f"{seed}-{arm}"]
        for width,scores in receipt["results"].items():
            assert scores["targets"]==token["targets"] and len(scores["nll_by_report"])==len(ids)
            values[width,arm].append(scores["nll_by_report"])
            profile[width,arm].append({"scored_tokens_per_second":scores["targets"]/sum(scores["seconds_by_report"]),
                                       "peak_bytes":scores["peak_bytes"]})
        raw[file.stem]=digest(file)
    outcome={}
    for width in map(str,CONTEXTS):
        modes={arm:np.asarray(values[width,arm]) for arm in ("base-flash",*ARMS)}
        scores={arm:{"perplexity":exp(float(x.mean(axis=0).sum()/counts.sum())),"profile":profile[width,arm]}
                for arm,x in modes.items()}
        paired={"fixed-kam-vs-dot":estimate(modes["kam"]-modes["dot"],counts,exp_transform=True),
                "live-top4-vs-soft":estimate(modes["top4-linear"]-modes["soft-linear"],counts,exp_transform=True)}
        outcome[width]={"perplexity":scores,"contrasts":paired}
    primary=outcome[str(CONTEXTS[-1])]["contrasts"]
    gates={arm:x["mean"]<=-.01 and x["paired95"][1]<0 and sum(z<0 for z in x["seeds"])>=2
           for arm,x in primary.items()}
    return {"protocol":PROTOCOL,"raw_sha256":raw,"reports":len(ids),"targets":token["targets"],"outcome":outcome,"gates":gates}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="phase",required=True)
    for mode,fields in (("freeze",("work","root","archive","checkpoint_lock")),("pilot",("work","root","live")),
                          ("test",("work","root","live")),("summary",("work","output"))):
        p=sub.add_parser(mode)
        for field in fields:
            p.add_argument(field,type=Path)
        if mode in ("pilot","test"):
            p.add_argument("index",type=int,choices=range(len(RUNS)))
    a=parser.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.root,a.archive,a.checkpoint_lock)
    elif a.phase=="summary":
        write_json(a.output,summarize(a.work))
    else:
        measure(a.work,a.root,a.live,a.index,a.phase=="pilot")
