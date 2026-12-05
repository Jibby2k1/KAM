"""Fit the prior reader with an independently fitted agreement counter in its slot."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F

from auditor import draw_pair, forecast
from counter import fitted_agreement, prefix
from learn import AGES, AGREE, ARMS, BATCH, make, metrics, pack
from model import revise
from run import digest, model_digest, serial
from source import FIT, SEEDS


def labels_and_inputs(seed, device):
    n = BATCH * AGES[-1]
    lanes = draw_pair(seed,n,24,FIT)
    rng = np.random.default_rng(np.random.SeedSequence((709671,seed)))
    paired = rng.permutation(n) < n//2
    data = dict(lanes["paired"],second=np.where(paired[:,None],lanes["paired"]["second"],
                                               lanes["separate"]["second"]))
    aux = rng.random((n,24)) < np.asarray(AGREE)[data["audit_type"],None]
    par,ll,i = fitted_agreement(seed)
    counter,_ = prefix(data,par,paired[:,None])
    return (pack(data,paired,device),torch.as_tensor(data["target"],dtype=torch.float32,device=device),
            torch.as_tensor(aux,dtype=torch.float32,device=device),counter,digest([*data.values(),paired,aux]),par,ll,i)


def forward(model,x,counter):
    context, reports, source, sign, hazard, _ = x
    prev = F.pad(reports[:,:-1],(0,0,1,0))
    v,_ = model.encoder(torch.cat((context,prev),2))
    q = model.agreement(v)[...,0].sigmoid()
    slot = (counter-.72)*4
    raw = model.fact(torch.cat((v,slot[...,None]),2))
    read = (6*torch.tanh(raw/6)).gather(2,source[...,None])[...,0]*sign
    f = torch.full_like(hazard,.5)
    seq = []
    for step in read.unbind(1):
        f = revise(f,step,hazard)
        seq.append(f)
    return torch.stack(seq,1),q


def fit(root, previous, seed, d):
    dest = root/str(seed)
    dest.mkdir(exist_ok=False)
    x,y,a,c,pin,params,ll,ap = labels_and_inputs(seed,d)
    ref = json.loads((previous/str(seed)/"fit.safe.json").read_bytes())
    assert pin == ref["fit_sha256"]
    counter = torch.as_tensor(c,dtype=torch.float32,device=d)
    model=make("explicit",seed,d)
    assert model_digest(model)==ref["arms"]["explicit"]["initial"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.003)
    checkpoints={}
    for step in range(AGES[-1]+1):
        if step in AGES:
            p=dest/f"counter-{step}.pt"
            torch.save({"age":step,"weights":model.state_dict()},p)
            checkpoints[step]=sha256(p.read_bytes()).hexdigest()
        if step==AGES[-1]:
            break
        s=slice(step*BATCH,(step+1)*BATCH)
        fact,quality=forward(model,tuple(v[s] for v in x),counter[s])
        risk=F.binary_cross_entropy(fact,y[s])+.4*F.binary_cross_entropy(quality,a[s])
        optimizer.zero_grad(set_to_none=True)
        risk.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
    serial(dest/"fit.safe.json",{"seed":seed,"tape_sha256":pin,"counter_rates":params.tolist(),
                                 "counter_log_likelihood":ll,"counter_counts_sha256":ap,"ages":checkpoints})


def hold_panel():
    primary=draw_pair(65320112,3072,40)
    return dict(primary,correlated=draw_pair(65320137,3072,40,copy_error=.52)["paired"])


@torch.inference_mode()
def hold(root,previous,seed,d):
    dest=root/str(seed)
    ref=(previous/str(seed)/"fit.safe.json").read_bytes()
    pin=(dest/"fit.safe.json").read_bytes()
    a,b=json.loads(ref),json.loads(pin)
    assert a["fit_sha256"]==b["tape_sha256"]
    panels=hold_panel()
    tests={}
    for k,p in panels.items():
        paired=k!="separate"
        q,aq=forecast(p,paired,.52 if k=="correlated" else 0.)
        xc=pack(p,np.full(len(q),paired),d)
        c,_=prefix(p,b["counter_rates"],paired)
        tests[k]=(p,q,aq,xc,torch.as_tensor(c,dtype=torch.float32,device=d))
    results={}
    for arm in (*ARMS,"counter"):
        m=make(arm if arm!="counter" else "explicit",seed,d).eval()
        ages={}
        for at in AGES:
            loc=(dest if arm=="counter" else previous/str(seed))/f"{arm}-{at}.pt"
            sig=(b["ages"] if arm=="counter" else a["arms"][arm]["ages"])[str(at)]
            assert sha256(loc.read_bytes()).hexdigest()==sig
            ledger=torch.load(loc,weights_only=True,map_location=d)
            assert ledger["age"]==at
            m.load_state_dict(ledger["weights"])
            stats={}
            for k,(p,q,aq,x,counter) in tests.items():
                y,t=forward(m,x,counter) if arm=="counter" else m(x)
                tab=metrics(y.cpu().numpy(),t.cpu().numpy(),q,aq,p)
                if arm=="counter":
                    erased,_=forward(m,x,torch.full_like(counter,sum(b["counter_rates"])/2))
                    tab["erase_regret"]=metrics(erased.cpu().numpy(),t.cpu().numpy(),q,aq,p)["fact_regret"]
                stats[k]=tab
            ages[at]=stats
        results[arm]=ages
    serial(dest/"held.safe.json",{"seed":seed,"source_hashes":{k:digest(p.values()) for k,p in panels.items()},
                                  "new_lock":sha256(pin).hexdigest(),"parent_lock":sha256(ref).hexdigest(),
                                  "results":results})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("role",choices=("fit","held"))
    p.add_argument("root",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cpu" if a.cpu else "cuda")
    (fit if a.role=="fit" else hold)(a.root,a.previous,a.seed,device)
