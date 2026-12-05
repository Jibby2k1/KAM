"""Fit agreement-only mixtures and intervene on the learned quality channel."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch

from auditor import draw_pair, forecast
from learn import AGREE, AGES, BATCH, metrics, make, pack, panel_set
from model import revise
from run import digest, serial
from source import FIT, SEEDS

STARTS = ((.52,.76),(.61,.84),(.54,.93),(.69,.94))


def posterior(counts, n, probs):
    low, high = np.asarray(probs, dtype=float)
    l = counts*np.log(low/high)+(n-counts)*np.log((1-low)/(1-high))
    return 1./(1.+np.exp(-l))


def fitted_agreement(seed):
    size = BATCH*AGES[-1]
    tapes=draw_pair(seed,size,24,FIT)
    p=tapes["paired"]
    paired=np.random.default_rng(np.random.SeedSequence((709671,seed))).permutation(size)<size//2
    both = p["audit_seen"][paired]
    matches = (p["first"]==p["second"])[paired]
    n = both.sum(1)
    agree = (both & matches).sum(1)
    experiments = []
    for run in STARTS:
        probs = np.asarray(run)
        for _ in range(1200):
            ref=posterior(agree,n,probs)
            prob=np.clip([np.dot(w,agree)/np.dot(w,n) for w in (ref,1-ref)],.501,.99)
            if np.max(abs(prob-probs))<1e-11:
                probs=prob
                break
            probs=prob
        assert probs[0]<probs[1]
        a,b=(agree*np.log(p)+(n-agree)*np.log1p(-p) for p in probs)
        ll=float(np.logaddexp(a,b).sum()-len(n)*np.log(2))
        experiments.append((ll,probs))
    l,p=max(experiments,key=lambda r:r[0])
    return p, l, digest((n,agree))


def prefix(data, probs, independent=True):
    available = data["audit_seen"] & independent
    n=available.cumsum(1)
    x=(available & (data["first"]==data["second"])).cumsum(1)
    pp=posterior(x,n,probs)
    expected=pp*probs[0]+(1-pp)*probs[1]
    return expected, pp


def hold_row(p, q, aq, model, arm, prob, device):
    lane = arm!="separate"
    x=pack(p, np.full(len(q),lane),device)
    pred, raw_qual, _, raw_fact, raw_scalar=model(x,trace=True)
    ez, ez_post=prefix(p,prob,lane)
    target_scalar=torch.as_tensor((ez-.72)*4,dtype=raw_scalar.dtype,device=device)
    amended=raw_fact+(target_scalar-raw_scalar)[...,None]*model.fact.weight[:,-1]
    weights=6*torch.tanh(amended/6)
    step=weights.gather(2,x[2][...,None])[...,0]*x[3]
    h=x[4]
    f=torch.full_like(h,.5)
    outcome=[]
    for effect in step.unbind(1):
        f=revise(f,effect,h)
        outcome.append(f)
    original=metrics(pred.cpu().numpy(),raw_qual.cpu().numpy(),q,aq,p)
    replayed=metrics(torch.stack(outcome,1).cpu().numpy(),ez,q,aq,p)
    # Counter calibration uses its own fitted component posterior, without a known-rate inversion.
    truth=p["audit_type"]
    replayed["counter_brier_fitted_posterior"]=float(np.square(ez_post[:,-1]-truth).mean())
    replayed["counter_accuracy_fitted_posterior"]=float(((ez_post[:,-1]>=.5)==truth).mean())
    return {"native":original,"counter_inserted":replayed}


@torch.inference_mode()
def run(root, result):
    out={}
    device=torch.device("cpu")
    torch.set_num_threads(1)
    tests=panel_set()
    ref={k:forecast(v,k!="separate",.52 if k=="correlated" else 0.) for k,v in tests.items()}
    for seed in SEEDS:
        p=root/str(seed)
        seal=(p/"fit.safe.json").read_bytes()
        ledger=json.loads(seal)
        cp=p/"explicit-640.pt"
        assert sha256(cp.read_bytes()).hexdigest()==ledger["arms"]["explicit"]["ages"]["640"]
        model=make("explicit",seed,device).eval()
        model.load_state_dict(torch.load(cp,weights_only=True,map_location=device)["weights"])
        stats,ll,pin=fitted_agreement(seed)
        out[seed]={"agreement_rates":stats.tolist(),"train_count_sha256":pin,"train_log_evidence":ll,
                   "fit_receipt_sha256":sha256(seal).hexdigest(),
                   "roles":{k:hold_row(x,*ref[k],model,k,stats,device) for k,x in tests.items()}}
    serial(result,out)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    run(a.checkpoint_root,a.output)
