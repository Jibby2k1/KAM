"""Fit score heads on the same article and instruction margins."""

from argparse import ArgumentParser
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import label
import torch
from torch import nn
from torch.nn import functional as F

from features import rule_sign, rules
from prepare import CHOICE, MANIFEST, packed, sha, signed, source
from run_flexible import panel, scores, weights_mask

STUDY="kam-english-route-composition-v1"
SOURCE_LOCK="a816bd3ac20449764b6eaf5919d4b8ebdaa32db4aae9805e3ddf6ca21aff6063"
SEEDS=(733301,733303,733307,733309,733313,733321,733327,733331)
AGES=(0,1,2,4,8,16,32,64,128,256)
HEADS=("affine","silu","quadratic","product","key_dot")
FIT_FORMS=("fit_role_first","fit_name_first","fit_ordinal")
HELD_FORMS=("held_ordinal","held_named")
EPS=1e-9


def make_inputs(data, reader, rule, scale=None):
    _,_,route=scores(data,reader,"flexible",weights_mask())
    if scale is None:
        scale=float(route.square().mean().sqrt())
        if scale<EPS:
            raise ValueError("No article variation in the fit source")
    r=route.unsqueeze(-1).expand(*route.shape,2)/scale
    s=torch.tensor(rule,dtype=torch.float64).expand_as(r)
    targets=(1-2*data[-1]).unsqueeze(-1)*torch.tensor([1.,-1.],dtype=torch.float64)
    return (r,s,targets),scale


def make_score_terms(r,s,weights):
    ones=torch.ones_like(r)
    combined=torch.stack((torch.stack((r,s,ones),dim=-1),
                          torch.stack((r*s,r,ones),dim=-1),
                          torch.stack((r,torch.zeros_like(r),ones),dim=-1)),dim=-2)
    inward=combined@weights[:12].view(3,4)
    ordinary=inward[...,0,:]
    even=ordinary*torch.tanh(ordinary*.5)
    features=torch.stack((ordinary,ordinary+even,ordinary+ordinary.square(),
                          inward[...,1,:],inward[...,2,:]*s.unsqueeze(-1)),dim=-2)
    return features,even


def readout(r,s,weight,head,mode="full"):
    terms,even=make_score_terms(r,s,weight)
    all_scores=terms@weight[12:]
    if mode=="remove_even":
        return all_scores[...,0]
    if mode=="only_even":
        return even@weight[12:]
    return all_scores[...,HEADS.index(head)]


def mask_objective(r,s,gold,weights,choice):
    terms,_=make_score_terms(r,s,weights)
    scores=terms@weights[12:]
    losses=F.softplus(-scores*gold.unsqueeze(-1)).reshape(-1,len(HEADS)).mean(0)
    return losses@choice


def behavior(score,gold,mirror=None):
    correct=score*gold>EPS
    result={
        "strict":correct.all(dim=(-1,-2,-3)).double().mean(0).tolist(),
        "point":correct.double().mean(dim=(0,2,3,4)).tolist(),
        "nll":F.softplus(-score*gold).mean(dim=(0,2,3,4)).tolist(),
        "gold_margin":(score*gold).mean(dim=(0,2,3,4)).tolist(),
    }
    if mirror is not None:
        mirror_correct=mirror*(-gold)>EPS
        result["strict_mirror_pair"]=(correct&mirror_correct).all(dim=(-1,-2,-3)).double().mean(0).tolist()
        residual=(score+mirror).square().mean(dim=(0,2,3,4)).sqrt()
        rms=score.square().mean(dim=(0,2,3,4)).sqrt().clamp(min=EPS)
        result["candidate_exchange_residual"]=(residual/rms).tolist()
    return result


def grid(weights,head,mode="full",save=False):
    side=torch.linspace(-2,2,65,dtype=torch.float64)
    axis=torch.linspace(-1.2,1.2,65,dtype=torch.float64)
    r,s=torch.meshgrid(side,axis,indexing="xy")
    score=readout(r,s,weights,head,mode).numpy()
    truth=(r*s).numpy()
    nonzero=np.abs(truth)>EPS
    anchors=((13,16),(13,48),(51,16),(51,48))
    anchor_scores=[float(score[index]) for index in anchors]
    report={"quadrant_agreement":float(np.mean((score[nonzero]*truth[nonzero])>EPS)),
            "anchor_score":anchor_scores,"components":{}}
    for level in (0.,.05):
        delta=max(EPS,level*np.sqrt(np.mean(score**2)))
        for sign in (-1,1):
            regions,n=label(sign*score>delta)
            report["components"][f"{level}:{sign}"]={
                "count":int(n),"anchor_labels":[int(regions[index]) for index in anchors]}
    if save:
        report["sample"]=score.tolist()
    return report


def provenance(fit_file):
    old=signed(fit_file,SOURCE_LOCK)
    if old["study"]!="kam-order-flexible-binding-v1" or old["manifest"]!=MANIFEST:
        raise ValueError("Wrong trained English correspondence reader")
    return {seed:torch.tensor(old["records"][f"{seed}:flexible"]["128"]["weight"],dtype=torch.float64)
            for seed in SEEDS}


def measure(data,weights,head,intensity=False):
    r,s,gold=data
    rank=readout(r,s,weights,head)
    swap=readout(-r,s,weights,head)
    result={"full":behavior(rank,gold,swap)}
    if head=="silu":
        for mode in ("remove_even","only_even"):
            result[mode]=behavior(readout(r,s,weights,head,mode),gold,readout(-r,s,weights,head,mode))
    if intensity:
        result["geometry"]=grid(weights,head,save=intensity=="sample")
    return result


def fit(args,roster,readers,rule,identity):
    training=panel(roster["train"],FIT_FORMS)
    development=panel(roster["validation"],FIT_FORMS)
    result={}
    for seed,reader in readers.items():
        data,scale=make_inputs(training,reader,rule)
        dev,_=make_inputs(development,reader,rule,scale)
        rng=np.random.default_rng(seed+1000)
        batches=rng.integers(len(data[0]),size=(AGES[-1],24))
        starting=torch.from_numpy(rng.normal(0.,.18,16))
        starting[12:]=0.
        result[str(seed)]={"scale":scale,"arms":{}}
        for i,head in enumerate(HEADS):
            weight=nn.Parameter(starting.clone())
            optim=torch.optim.AdamW([weight],lr=.02,weight_decay=.01)
            choice=torch.eye(len(HEADS),dtype=torch.float64)[i]
            history={}
            for age in range(AGES[-1]+1):
                if age in AGES:
                    with torch.no_grad():
                        history[age]={"weights":weight.tolist(),"dev":measure(dev,weight,head)["full"]}
                if age<AGES[-1]:
                    x,y,g=(part[batches[age]] for part in data)
                    optim.zero_grad(set_to_none=True)
                    mask_objective(x,y,g,weight,choice).backward()
                    optim.step()
            result[str(seed)]["arms"][head]=history
    return {**identity,"records":result}


def integration(curve):
    edges=np.log2(AGES[1:])
    values=np.asarray(curve)[1:]
    return float(np.trapezoid(values,x=edges)/(edges[-1]-edges[0]))


@torch.no_grad()
def held(args,roster,readers,rule,identity):
    frozen=signed(args.fit_lock,args.fit_sha)
    if any(frozen.get(k)!=v for k,v in identity.items()):
        raise ValueError("Wrong staged composition fit")
    output={}
    for role in ("hotpot-unseen-train","test"):
        panel_once=panel(roster[role],HELD_FORMS)
        fits={}
        differences=[]
        for seed,reader in readers.items():
            rec=frozen["records"][str(seed)]
            held,_=make_inputs(panel_once,reader,rule,rec["scale"])
            r,s,gold=held
            result={head:{age:measure(held,torch.tensor(weights["weights"],dtype=torch.float64),head,
                                      intensity=("sample" if seed==SEEDS[0] and role=="hotpot-unseen-train" and
                                                 int(age) in (1,4,16,64,256) else True))
                          for age,weights in track.items()} for head,track in rec["arms"].items()}
            area={head:integration([result[head][str(a)]["full"]["strict"][0] for a in AGES])
                  for head in HEADS}
            differences.append(area["silu"]-area["affine"])
            fits[str(seed)]={"arms":result,"ordinal_learning_area":area,
                             "product_oracle":behavior(r*s,gold,-r*s)}
        differences=np.array(differences)
        draws=np.random.default_rng(734419).integers(len(SEEDS),size=(20000,len(SEEDS)))
        output[role]={"families":len(roster[role]),"forms":HELD_FORMS,"fits":fits,
                      "mean_delta_learning_area":float(differences.mean()),"delta_by_seed":differences.tolist(),
                      "paired_interval":np.quantile(differences[draws].mean(1),[.025,.975]).tolist()}
    return {**identity,"fit_sha":args.fit_sha,"results":output}


def main(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    readers=provenance(args.reader_fit)
    identity={"study":STUDY,"source_lock":SOURCE_LOCK,"manifest":MANIFEST,
              "script":sha(Path(__file__)),"ages":list(AGES),"heads":list(HEADS)}
    if args.phase=="held":
        # Authenticate the fit before reading source material for the held phase.
        lock=signed(args.fit_lock,args.fit_sha)
        if any(lock.get(k)!=v for k,v in identity.items()):
            raise ValueError("Wrong sealed head fit before held materialization")
    _,roster=source(args.manifest,args.inputs)
    terms,coefficient=rules()
    rule=[rule_sign(terms,coefficient,text) for text in CHOICE]
    if not math.isclose(rule[0],-rule[1],abs_tol=EPS) or rule[0]<0:
        raise ValueError("Original observable instruction gate changed")
    output=(fit if args.phase=="fit" else held)(args,roster,readers,rule,identity)
    with args.output.open("xb") as write:
        write.write(packed(output))
    print(sha(args.output),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("fit","held"))
    for field in ("manifest","inputs","reader_fit","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--fit-lock",type=Path)
    cli.add_argument("--fit-sha")
    main(cli.parse_args())
