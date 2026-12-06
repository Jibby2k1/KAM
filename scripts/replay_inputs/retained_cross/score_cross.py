"""Cross frozen decoder and cache parameters, with the same emitted record lists."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train import Decoder, NAMES, SEEDS, cache_components, read, sha, write

LOCK="bab11825d2367123bd9d30cd31130011ba5299a1f9061372b7832adcb497ab1c"
MODELS={"config.json":"4ec5947c1d59fee6212cdf3b0ec1a53eac02092554c5ff0a733488cbd2c64f3a",
        "model.safetensors":"e1ff18884359fe8beb795a5f414feb85a6ce3d929ad019c0d958c039d2b94a1b",
        "tokenizer.json":"8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"}
DOMAINS=("canada","shelley","london","dickens")
BATCH=8
ALPHA=1/32
SOURCES=("independent","retained")


def marginal_weights(cache, age, depth):
    valid=depth>0
    score=cache[0]*depth+cache[1]*torch.log1p(age/8.)
    return torch.softmax(score.masked_fill(~valid,-10000.),-1)*valid


def compare(local, y, first, second, age, depth, cache):
    predictions,stats=cache_components(local,y,first,second,age,depth,cache)
    hard=predictions["retained"].double()
    independent=predictions["independent"].double()
    predictions["backoff"]=(1-ALPHA)*hard+ALPHA*independent
    unsupported=~stats["support"]
    for name in ("retained","independent","backoff"):
        torch.testing.assert_close(predictions[name][unsupported].double(),
                                   predictions["fresh"][unsupported].double(),rtol=0,atol=0)
    if torch.any(predictions["backoff"]+1e-20<ALPHA*independent):
        raise ValueError("backoff probability guarantee failed")
    return {k:-v.double().log() for k,v in predictions.items()},stats


def previous_models(root, fit_root, lock, seed, device):
    if any(sha(fit_root/f"seed-{s}/seal.json")!=lock["seals"][str(s)] for s in SEEDS):
        raise ValueError("inherited fits differ from lock")
    prefix=fit_root/f"seed-{seed}"
    seal=json.loads((prefix/"seal.json").read_text())
    models={}
    for tag in SOURCES:
        path=prefix/f"{tag}.pt"
        if sha(path)!=seal["arms"][tag]["sha256"]:
            raise ValueError("inherited checkpoint changed")
        model=Decoder().to(device)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        models[tag]=model.eval()
    return models


def pinned_model(root, device):
    from transformers import GPT2LMHeadModel
    folder=root/"model"
    if any(sha(folder/k)!=v for k,v in MODELS.items()):
        raise ValueError("pinned decoder files changed")
    return GPT2LMHeadModel.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float32).to(device).eval()


def pretrained_cache(device):
    def logit(k):
        return math.log(k/(1-k))
    return torch.tensor([.75,-.40,logit(.03324692364810315/.5),logit(.316037864240066/.8)],
                        dtype=torch.float32,device=device)


def fixture():
    result,_=compare(torch.full((1,3),.03),torch.tensor([[7,5,9]]),
                     torch.tensor([[[7,8],[4,3],[9,9]]]),torch.tensor([[[5,9],[9,3],[1,9]]]),
                     torch.tensor([[[12,24],[8,16],[12,16]]]),torch.tensor([[[4,3],[2,3],[4,3]]]),
                     pretrained_cache(torch.device("cpu")))
    assert result["retained"][0,1]<result["backoff"][0,1]<result["independent"][0,1]
    print("Convex correction, exact unsupported predictions and the probability bound pass.")


@torch.inference_mode()
def score(root, fit_root, arm, device):
    lock=json.loads((root/"lock.json").read_text())
    receipt=json.loads((root/"source-receipt.json").read_text())
    if sha(root/"PROTOCOL.md")!=LOCK or lock["protocol"]!=LOCK or lock["source"]!=sha(root/"source-receipt.json"):
        raise ValueError("crossed evaluation differs from protocol lock")
    pretrained=arm=="pretrained"
    if pretrained:
        decoders={"p":pinned_model(root,device)}
        donors={"p":pretrained_cache(device)}
    else:
        decoders=previous_models(root,fit_root,lock,int(arm),device)
        donors={a:mdl.cache for a,mdl in decoders.items()}
    entry={"arm":arm,"lock":sha(root/"lock.json"),"code":sha(Path(__file__)),"domains":{}}
    for domain in DOMAINS:
        tape,groups=read(root,receipt,domain)
        out={}
        for begin in range(0,len(groups),BATCH):
            block=slice(begin,begin+BATCH)
            window,first,second,age,depth=(torch.from_numpy(tape[key][block]).to(device) for key in NAMES)
            x=window[:,:128].long()
            y=window[:,65:].long()
            batch={}
            for name,model in decoders.items():
                if pretrained:
                    state=model.transformer(x,use_cache=False).last_hidden_state[:,64:]
                    logits=model.lm_head(state)
                else:
                    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                        logits=model(x)
                lp=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none").reshape(y.shape)
                local=(-lp).exp()
                batch[f"{name}_plain"]=lp
                for donor,cache in donors.items():
                    values,trace=compare(local,y,first,second,age,depth,cache)
                    prefix=f"{name[0]}{donor[0]}"
                    for key in ("fresh","retained","independent","backoff"):
                        batch[f"{prefix}_{key}"]=values[key]
                    batch[f"{prefix}_gate"]=trace["branch_gate"]
                    batch[f"{prefix}_record_kl"]=trace["record_kl"]
                    for field in ("different_record_only","joint_correct","support"):
                        if field in batch:
                            torch.testing.assert_close(batch[field],trace[field])
                        batch[field]=trace[field]
            if not pretrained:
                first_weight=marginal_weights(donors["retained"],age,depth)
                second_weight=marginal_weights(donors["independent"],age,depth)
                active=(depth>0).any(-1)
                batch["weight_valid"]=active
                batch["weight_tv"]=(first_weight-second_weight).abs().sum(-1)*.5
                batch["weight_rank_change"]=active&(first_weight.argmax(-1)!=second_weight.argmax(-1))
            for key,values in batch.items():
                out.setdefault(key,[]).append(values.cpu().numpy().ravel())
        arrays={key:np.concatenate(value) for key,value in out.items()}
        arrays["groups"]=np.repeat(groups,64)
        path=root/f"{arm}-{domain}.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path,**arrays)
        entry["domains"][domain]={"sha256":sha(path),"targets":len(arrays["groups"])}
    write(root/f"{arm}-score.json",entry)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("fixture","pretrained",*(str(s) for s in SEEDS)))
    p.add_argument("root",nargs="?",type=Path)
    p.add_argument("fit",nargs="?",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.arm=="fixture":
        fixture()
    else:
        score(a.root,a.fit,a.arm,torch.device(a.device))
