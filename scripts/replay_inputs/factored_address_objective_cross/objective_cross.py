"""Cross a fixed retrieval-radius schedule with probability and log losses."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from completion import HELD, KNOWN, lag, predictions
from optimizer import (CHECKS, METHODS, N, RATE, RIDGE, STEPS, TEST_DESIGN, TRAIN_DESIGN,
                       WIDTH, assess, probabilities, schedule, sha)

HERE = Path(__file__).resolve().parent
FLOOR = .02
RUNS = tuple((objective,s) for objective in ("mass","nll") for s in METHODS if s!="wide")


def get(p):
    return json.loads(p.read_bytes())


def save(p,data):
    with p.open("x") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def objective(params,x,m,tau,criterion):
    _,gap,w=probabilities(params,x,tau)
    raw=(w[:,:,None,:]@m)[:,:,0]
    prob=(1-FLOOR)*raw+FLOOR/8
    partial=2*tau*w*(gap-(w*gap).sum(axis=-1,keepdims=True))
    dmass=(1-FLOOR)*(partial[:,:,None,:]@m)[:,:,0]
    if criterion=="nll":
        loss=-np.log(prob).mean(axis=(1,2))
        derivative=(dmass/prob).mean(axis=-1)
    else:
        assert criterion=="mass"
        loss=-prob.mean(axis=(1,2))
        derivative=dmass.mean(axis=-1)
    g=-(derivative@x)/x.shape[0]+2*RIDGE*params
    return loss+RIDGE*(params**2).sum(axis=-1),g


def fixture():
    rng=np.random.default_rng(415)
    p=rng.normal(0,.02,(2,11))
    X=TRAIN_DESIGN[:6]
    m=rng.integers(0,2,(2,6,WIDTH,5)).astype(np.float64)
    m[:,:,:,0]=0
    err={}
    for criterion in ("mass","nll"):
        peak=0
        for tau in (.004,.02,.09,.5):
            _,g=objective(p,X,m,tau,criterion)
            for j in range(11):
                q=np.zeros_like(p)
                q[:,j]=1e-5
                finite=(objective(p+q,X,m,tau,criterion)[0]-objective(p-q,X,m,tau,criterion)[0])/2e-5
                peak=max(peak,float(abs(finite-g[:,j]).max()))
        assert peak<1e-8
        err[criterion]=peak
    return err


def fit(params,masked,loss,range_schedule):
    p=params.copy()
    first=np.zeros_like(p)
    second=first.copy()
    path=schedule(range_schedule)
    checkpoints={}
    for step in range(STEPS+1):
        tau=path[min(step,STEPS-1)]
        current,g=objective(p,TRAIN_DESIGN,masked,tau,loss)
        if step in CHECKS:
            measured,_=assess(p,lag(KNOWN),TRAIN_DESIGN)
            checkpoints[str(step)]={"tau":float(tau),"train_loss":float(current.mean()),
                                    "known":measured,"mean_grad":float(np.linalg.norm(g,axis=1).mean())}
        if step==STEPS:
            return p,checkpoints
        t=step+1
        first=.9*first+.1*g
        second=.999*second+.001*g*g
        p-=RATE*(first/(1-.9**t))/(np.sqrt(second/(1-.999**t))+1e-8)


def train_data():
    tr=np.random.default_rng(8980011)
    x=tr.integers(0,8,(N,len(KNOWN),16,WIDTH),dtype=np.uint8)
    actual=np.take_along_axis(x,lag(KNOWN)[None,:,None,None],axis=-1)[...,0]
    error=tr.random(actual.shape)<.15
    replacement=tr.integers(1,8,actual.shape,dtype=np.uint8)
    y=np.where(error,(actual+replacement)%8,actual)
    return x,y


def fit_all(root):
    preflight=fixture()
    x,y=train_data()
    masks=np.ascontiguousarray((x==y[...,None]).transpose(0,1,3,2),dtype=np.float64)
    init=np.random.default_rng(8980071).normal(0,.01,(N,11))
    weights={}
    summary={}
    for method,rad in RUNS:
        p,course=fit(init,masks,method,rad)
        label=f"{method}__{rad}"
        weights[label]=p
        summary[label]={"course":course,"parameter_sha256":sha(p.tobytes())}
        print("Fit",label,flush=True)
    np.savez(root/"private-weights.npz",**weights)
    save(root/"fit-seal.json",{"protocol_sha256":sha((HERE/"protocol.json").read_bytes()),
                               "runner_sha256":sha(Path(__file__).read_bytes()),
                               "preflight_errors":preflight,
                               "fit_context_sha256":sha(x.tobytes()),"train_labels_sha256":sha(y.tobytes()),
                               "initial_sha256":sha(init.tobytes()),"weights_sha256":sha((root/"private-weights.npz").read_bytes()),
                               "outcomes":summary,"held_contents_generated":False})


def evaluate(root):
    lock=get(root/"fit-seal.json")
    assert lock["runner_sha256"]==sha(Path(__file__).read_bytes()) and not lock["held_contents_generated"]
    assert lock["protocol_sha256"]==sha((HERE/"protocol.json").read_bytes())
    assert lock["weights_sha256"]==sha((root/"private-weights.npz").read_bytes())
    te=np.random.default_rng(8980051)
    data=te.integers(0,8,(N,len(HELD),128,WIDTH),dtype=np.uint8)
    actual_lag=lag(HELD)
    y=np.take_along_axis(data,actual_lag[None,:,None,None],axis=-1)[...,0]
    reduced=np.ascontiguousarray((data==y[...,None]).transpose(0,1,3,2),dtype=np.float64)
    pfile=np.load(root/"private-weights.npz")
    delta={}
    flags={}
    summary={}
    for key in sorted(pfile.files):
        params=pfile[key]
        assert sha(params.tobytes())==lock["outcomes"][key]["parameter_sha256"]
        known,_=assess(params,lag(KNOWN),TRAIN_DESIGN)
        report,guess=assess(params,actual_lag,TEST_DESIGN)
        pred=np.take_along_axis(data,guess[...,None,None],axis=-1)[...,0]
        nll,_=objective(params,TEST_DESIGN,reduced,.5,"nll")
        nll=nll-RIDGE*(params**2).sum(-1)
        report.update(exact_answer=float((pred==y).mean()),conditional_nll=float(nll.mean()),
                      conditional_ppl=float(np.exp(nll.mean())))
        summary[key]={"known":known,"test":report}
        flags[key]=(guess==actual_lag).all(axis=1).astype(np.int8)
    for method in ("mass","nll"):
        delta[method]=flags[f"{method}__warm_to_narrow"]-flags[f"{method}__narrow"]
    idx=np.random.default_rng(4941071).integers(0,N,(8192,N))
    paired={}
    for name,d in {**delta,"nll_minus_mass_interaction":delta["nll"]-delta["mass"]}.items():
        paired[name]={"delta":float(d.mean()),"interval":np.quantile(d[idx].mean(-1),(.025,.975)).tolist()}
    primary=paired["nll"].copy()
    primary["known_floor"]=summary["nll__warm_to_narrow"]["known"]["exact_hard_address"]
    primary["pass"]=primary["delta"]>=.20 and primary["interval"][0]>0 and primary["known_floor"]>=.75
    x,label=train_data()
    assert sha(x.tobytes())==lock["fit_context_sha256"] and sha(label.tobytes())==lock["train_labels_sha256"]
    _,ref=predictions(x,label)
    choose=ref["compositional_median"]
    pred=np.take_along_axis(data,choose[...,None,None],axis=-1)[...,0]
    summary["rectangle"]={"held_all_eight":float((choose==actual_lag).all(1).mean()),
                          "held_answer":float((pred==y).mean())}
    save(root/"aggregate.json",{"units":N,"fit_seal_sha256":sha((root/"fit-seal.json").read_bytes()),
                                "held_data_sha256":sha(data.tobytes()),"primary":primary,
                                "paired":paired,"arms":summary})
    print(primary,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fixture","fit","evaluate"))
    p.add_argument("--work",type=Path)
    args=p.parse_args()
    if args.stage=="fixture":
        print(fixture())
    elif args.stage=="fit":
        args.work.mkdir()
        fit_all(args.work)
    else:
        evaluate(args.work)
