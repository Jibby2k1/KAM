"""Evaluate locked read rules using immutable local probabilities and candidate tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from aggregate import paired
from capture_local import DOMAINS
from train import SEEDS,sha,write

G=(.03324692364810315,.086)
ETA=(.316037864240066,.294)
DOSE=(0.,1/64,1/32,1/16,1/8,1/4,1/2,1.)
BETA=1/32
CELLS=("ss","pp","sp","ps") # current expert, previous expert
STRATA=("all","supported","joint_correct","wrong_record")


def tape_distribution(tape):
    value,second,age,depth=(tape[k] for k in ("value","second","age","depth"))
    y=tape["windows"][:,65:]
    valid=depth>0
    score=.75*depth-.40*np.log1p(age/8.)
    score=np.where(valid,score,-10000.)
    weights=np.exp(score-score.max(-1,keepdims=True))*valid
    normal=weights.sum(-1,keepdims=True)
    weights/=np.where(normal>0,normal,1.)
    match=(value==y[...,None])
    c=(weights*match).sum(-1)
    old=weights[:,:-1,:]
    hit=second[:,:-1,:]==y[:,1:,None]
    marginal=(old*hit).sum(-1)
    joint=(old*match[:,:-1,:]*hit).sum(-1)
    d=c[:,:-1]
    conditional=np.divide(joint,d,out=np.zeros_like(joint),where=d>0)
    pad=lambda a:np.pad(a,((0,0),(1,0)))
    observed=pad(d)>0
    distribution={"mass":c,"any":valid.any(-1),"hard":pad(conditional),"independent":pad(marginal),
                  "supported":observed,"joint_correct":pad(joint)>0,
                  "wrong_record":observed&(pad(joint)==0)&(pad(marginal)>0)}
    return distribution


def readings(current, previous, record, g, eta):
    c=record["mass"]
    fresh_coefficient=g*record["any"]
    now=(1-fresh_coefficient)*current+fresh_coefficient*c
    hist=(1-fresh_coefficient)*previous+fresh_coefficient*c
    posterior=fresh_coefficient[:,:-1]*c[:,:-1]/hist[:,:-1]
    gate=np.pad(eta*posterior,((0,0),(1,0)))
    base=(1-gate)*now
    hard=base+gate*record["hard"]
    independent=base+gate*record["independent"]
    no=~record["supported"]
    np.testing.assert_array_equal(hard[no],now[no])
    np.testing.assert_array_equal(independent[no],now[no])
    return now,hard,independent,gate


def probe():
    record=tape_distribution({
        "windows":np.array([([0]*65+[7,8,9]+[0]*61)]),
        "value":np.pad(np.array([[[7,4],[4,4],[9,9]]]),((0,0),(0,61),(0,0))),
        "second":np.pad(np.array([[[8,9],[9,8],[1,4]]]),((0,0),(0,61),(0,0))),
        "depth":np.pad(np.array([[[3,3],[3,3],[3,3]]]),((0,0),(0,61),(0,0))),
        "age":np.pad(np.array([[[12,12],[12,12],[12,12]]]),((0,0),(0,61),(0,0))),
    })
    local=np.full((1,64),.1)
    fresh,hard,ind,gate=readings(local,local,record,*[G[0],ETA[0]])
    assert gate[0,1]>0 and gate[0,2]==0 and hard[0,1]>ind[0,1]>fresh[0,1]
    larger=np.where(record["supported"],.3,.5)
    a,b=.23,.59
    mix=lambda t:np.log1p(t*(larger-1))
    assert np.all(mix(.4*a+.6*b)>=.4*mix(a)+.6*mix(b)-1e-14)
    finite=mix(1e-6)/1e-6
    np.testing.assert_allclose(finite,larger-1,atol=1e-6,rtol=0)


def load(root):
    source=json.loads((root/"source-receipt.json").read_text())
    lock=sha(root/"lock.json")
    local={}
    checks={}
    for arm in ("pretrained",*(str(s) for s in SEEDS)):
        path=root/f"{arm}-capture.json"
        receipt=json.loads(path.read_text())
        if receipt["lock"]!=lock or receipt["code"]!=sha(Path(__file__).with_name("capture_local.py")):
            raise ValueError("changed probability capture")
        checks[arm]=sha(path)
        local[arm]={}
        for label in DOMAINS:
            arr=root/f"{arm}-{label}.npz"
            if sha(arr)!=receipt["domains"][label]["sha256"]:
                raise ValueError("captured probabilities changed")
            with np.load(arr) as f:
                local[arm][label]=np.exp(f["logp"].astype(np.float64))
    converted={}
    for label in DOMAINS:
        path=root/f"{label}.npz"
        if sha(path)!=source["domains"][label]["sha256"]:
            raise ValueError("candidate tape changed")
        with np.load(path) as data:
            record=tape_distribution(data)
            groups=np.repeat(data["groups"],64)
        experts={arm:all_arms[label] for arm,all_arms in local.items()}
        if any(v.size!=len(groups) for v in experts.values()):
            raise ValueError("changed target count")
        converted[label]=record,groups,experts
    return converted,checks


def pack_domain(record,groups,experts,mask=None):
    view=np.ones(len(groups),bool) if mask is None else mask
    selectors={"all":view}
    selectors.update({k:record[k].ravel()&view for k in STRATA[1:]})
    units={key:np.unique(groups[select],return_inverse=True)[1] for key,select in selectors.items()}
    counts={key:np.bincount(inverse) for key,inverse in units.items()}
    def sums(x,k):
        return np.bincount(units[k],weights=x.ravel()[selectors[k]],minlength=len(counts[k]))
    result={}
    for seed in SEEDS:
        pm=experts["pretrained"]
        sm=experts[str(seed)]
        arrays={"p":pm,"s":sm}
        rows={}
        for tag in CELLS:
            for i,g in enumerate(G):
                for j,eta in enumerate(ETA):
                    fresh,hard,ind,gate=readings(arrays[tag[0]],arrays[tag[1]],record,g,eta)
                    ratio=ind/hard-1.
                    hard_nll=-np.log(hard); ind_nll=-np.log(ind)
                    backoff=np.log1p(BETA*ratio)
                    gain={k:sums(backoff,k) for k in STRATA}
                    rows[f"{tag}{i}{j}"]={
                        **gain,"curve":[sums(np.log1p(d*ratio),"all") if d<1 else sums(hard_nll-ind_nll,"all") for d in DOSE],
                        "derivative":sums(ratio,"all"),
                        "gate":sums(gate,"all"),
                        "plain":sums(-np.log(arrays[tag[0]]),"all"),
                        "fresh":sums(-np.log(fresh),"all"),
                        "hard":sums(hard_nll,"all"),
                        "independent":sums(ind_nll,"all"),
                        "backoff":sums(hard_nll-backoff,"all"),
                    }
        result[seed]=rows
    return counts,result


def effect(tables,k,fn):
    return paired([(count[k],np.stack([fn(by_seed[z]) for z in SEEDS])) for count,by_seed in tables])


def average_cells(tables):
    cells={}
    for tag in CELLS:
        for i in range(2):
            for j in range(2):
                cell=f"{tag}{i}{j}"
                effects={k:effect(tables,k,lambda s:s[cell][k]) for k in STRATA}
                curve=[effect(tables,"all",lambda s:s[cell]["curve"][a])["gain"] for a in range(len(DOSE))]
                loss={k:effect(tables,"all",lambda s:s[cell][k])["gain"] for k in
                      ("plain","fresh","hard","independent","backoff")}
                effects.update(curve_gains=curve,nll=loss,perplexity={k:float(np.exp(v)) for k,v in loss.items()},
                               gate=effect(tables,"all",lambda s:s[cell]["gate"])["gain"],
                               derivative=effect(tables,"all",lambda s:s[cell]["derivative"])["gain"])
                cells[cell]=effects
    c={}
    for combo in ("00","11"):
        c[f"expert_{combo}"]=effect(tables,"all",lambda s:s["ss"+combo]["all"]-s["pp"+combo]["all"])
        c[f"current_{combo}"]=effect(tables,"all",lambda s:(
            s["ss"+combo]["all"]-s["ps"+combo]["all"]+s["sp"+combo]["all"]-s["pp"+combo]["all"])/2)
        c[f"previous_{combo}"]=effect(tables,"all",lambda s:(
            s["ss"+combo]["all"]-s["sp"+combo]["all"]+s["ps"+combo]["all"]-s["pp"+combo]["all"])/2)
    for model in ("pp","ss"):
        c[f"gates_{model}"]=effect(tables,"all",lambda s:s[model+"11"]["all"]-s[model+"00"]["all"])
        c[f"fresh_gate_{model}"]=effect(tables,"all",lambda s:(
            s[model+"10"]["all"]-s[model+"00"]["all"]+s[model+"11"]["all"]-s[model+"01"]["all"])/2)
        c[f"retained_scale_{model}"]=effect(tables,"all",lambda s:(
            s[model+"01"]["all"]-s[model+"00"]["all"]+s[model+"11"]["all"]-s[model+"10"]["all"])/2)
    return {"cells":cells,"contrasts":c}


def summarize(root):
    capture,checks=load(root)
    processed={name:pack_domain(*x) for name,x in capture.items()}
    separate={}
    for label in ("economics","philosophy"):
        x=capture["dev"]; separate[label]=pack_domain(*x,np.char.startswith(x[1],f"{label}:"))
    reports={name:average_cells([table]) for name,table in {**processed,**separate}.items()}
    reports["books"]=average_cells([processed["verne"],processed["dumas"]])
    criteria={}
    for cohort in ("fomc","books"):
        item=reports[cohort]
        tested={"gate_change":item["contrasts"]["gates_pp"],"positive_final":item["cells"]["pp11"]["all"]}
        criteria[cohort]={key:res["gain"]>=.001 and res["ci95"][0]>0 for key,res in tested.items()}
    write(root/"summary.json",{"panels":reports,"gate_only_rescue":all(all(d.values()) for d in criteria.values()),
                               "criteria":criteria,"g":G,"eta":ETA,"backoff":BETA,"dose":DOSE,"receipts":checks})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?",type=Path)
    p.add_argument("--fixture",action="store_true")
    a=p.parse_args()
    probe()
    if a.fixture:
        print("Causal read, exact unsupported equality, mixture concavity and derivative fixture pass.")
    else:
        summarize(a.root)
