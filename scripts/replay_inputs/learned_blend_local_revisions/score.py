"""Seal dev-only threshold selection, then score all locked held checkpoints."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from analyze import summarize
from data import tape_digest
from reference import group_weights, interval, load, logloss
from learned_train import AGES, CANDIDATES, CONTROLS, HARD, SOFT, SEEDS, digest


def write(path,data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def gather(root,role):
    tapes = [load(root/"tapes",role,i) for i in range(4)]
    train = [tape_digest(load(root/"tapes","train",i)) for i in range(4)]
    pins = [tape_digest(d) for d in tapes]
    rows, items, fits = {}, [], {}
    for seed in SEEDS:
        pred = {}
        for fold in range(4):
            key = f"{fold}-{seed}"
            p = root/"models"/key
            f = json.loads((p/"fit.json").read_bytes())
            r = json.loads((p/f"{role}.json").read_bytes())
            assert (f["fold"],f["seed"],f["tape"],f["exposure"]) == (fold,seed,train[fold],24576)
            assert {v["parameters"] for v in f["arms"].values()} == {1186}
            assert len({v["initial"] for v in f["arms"].values()})==1
            assert r["tape"]==pins[fold] and r["fit"]==digest(p/"fit.json")
            assert r["predictions"]==digest(p/f"{role}.npz")
            fits[key]=r["fit"]
            items.append({"fit":f,role:r})
            with np.load(p/f"{role}.npz",allow_pickle=False) as z:
                for label in z.files:
                    pred.setdefault(label,[]).append(z[label])
        for k,v in pred.items():
            rows.setdefault(k,[]).append(np.concatenate(v))
    return {k:np.stack(v) for k,v in rows.items()}, tapes, items, fits


def select(root):
    rows, tapes, ledger, fits = gather(root,"dev")
    q,y = (np.concatenate([d[k] for d in tapes]) for k in ("q","labels"))
    w = group_weights(q)
    objective = {a:float((logloss(rows[f"{a}:256"],y[:,0])@w).mean()) for a in CANDIDATES}
    winners = {k:min(opts,key=lambda a:(objective[a],a)) for k,opts in (("hard",HARD),("soft",SOFT))}
    thresholds = {family:{str(z["fit"]["fold"]):z["fit"]["arms"][name]["threshold"] for z in ledger}
                  for family,name in winners.items()}
    thresholds["anchor"] = {str(v["fit"]["fold"]):v["fit"]["arms"]["learned"]["anchor"] for v in ledger}
    write(root/"selection.json",dict(selected=winners,thresholds=thresholds,dev_nll=objective,
                                    fits=fits,dev_receipts=ledger))


def compare(values, reference, alternate, y, q):
    d = logloss(values[reference],y) - logloss(values[alternate],y)
    result = interval(d.mean(0),q)
    seeds = (d @ group_weights(q)).tolist()
    width = 2.7764451052*stdev(seeds)/len(seeds)**.5
    return dict(result, seed=seeds, seed_95_fixed_quarters=[mean(seeds)-width,mean(seeds)+width])


def report(root):
    lock = json.loads((root/"selection.json").read_bytes())
    rows, tapes, receipts, fits = gather(root,"test")
    assert fits==lock["fits"]
    q,y,shock,ids = [np.concatenate([d[k] for d in tapes]) for k in ("q","labels","shock","sources")]
    y=y[:,0]
    fractions = {key:rows[f"{key}_fraction"][0] for key in ("hard","soft")}
    for key in fractions:
        assert np.all(rows[f"{key}_fraction"]==fractions[key])
        expected = []
        for fold,data in enumerate(tapes):
            r = 4*np.abs(data["signed"]).max(1)
            t = lock["thresholds"][key][str(fold)]
            if key=="hard":
                expected.append(r>=t)
            else:
                v,d = data["augmented"].T.astype(float)
                logits = (np.log(np.maximum(r,.001)/t)+.5*(d-v))/SOFT[lock["selected"]["soft"]][1]
                expected.append(1/(1+np.exp(-logits)))
        np.testing.assert_allclose(fractions[key],np.concatenate(expected),rtol=0,atol=3e-7)
    for age in AGES:
        coef = rows[f"coefficients:{age}"].reshape(len(SEEDS),4,4)
        expected=[]
        for fold,data in enumerate(tapes):
            anchor=lock["thresholds"]["anchor"][str(fold)]
            r=4*np.abs(data["signed"]).max(1)
            v,d=data["augmented"].T.astype(float)-np.log(2.)
            size=np.log(np.maximum(r,.001)/anchor)
            feats=np.column_stack((np.ones(len(r)),size,v,d))
            logits=4*size-2*v+2*d+coef[:,fold,:]@feats.T
            expected.append(1/(1+np.exp(-logits)))
        np.testing.assert_allclose(rows[f"weight:{age}"],np.concatenate(expected,axis=1),rtol=0,atol=5e-7)
    covid=np.isin(q,[8081,8082])
    masks=dict(all=np.ones(len(q),bool),shock=shock,ordinary=~shock,covid=covid,
               shock_excluding_covid=shock&~covid)
    results={}
    for key,mask in masks.items():
        qt,yt=q[mask],y[mask]
        w=group_weights(qt)
        controls=(*CONTROLS,"hard","soft","learned")
        alt=("cap","bypass","prior","constant")
        values={k:v[:,mask] for k,v in rows.items() if k.split(":")[0] in (*controls,*alt)}
        curves={arm:{str(age):summarize(values[f"{arm}:{age}"],yt,qt) for age in AGES}
                for arm in controls}
        contrasts={arm:compare(values,f"{arm}:256","learned:256",yt,qt)
                   for arm in (*controls[:-1],*alt)}
        routing={a:dict(quarter_weighted_mean=float(w@f[mask]),
                        quantiles=np.quantile(f[mask],[.1,.5,.9]).tolist()) for a,f in fractions.items()}
        routing["learned"]={}
        for age in AGES:
            weight=rows[f"weight:{age}"][:,mask]
            by_seed=(weight@w).tolist()
            routing["learned"][str(age)]=dict(mean=mean(by_seed),seed=by_seed,
                                           quantiles=np.quantile(weight,[.1,.5,.9]).tolist())
        results[key]=dict(rows=int(mask.sum()),quarter_count=len(set(qt)),ids=len(set(ids[mask].ravel())),
                          routing=routing,curves=curves,contrasts=contrasts,
                          interventions={a:summarize(values[f"{a}:256"],yt,qt) for a in alt})
    results["coefficients"]={str(age):rows[f"coefficients:{age}"].reshape(len(SEEDS),4,4).tolist()
                             for age in AGES}
    results["training_constant"] = rows["train_fraction_mean"].tolist()
    results["primary"] = {key:results["shock"]["contrasts"][key]["nll_gain"]>=.01 and
                              results["shock"]["contrasts"][key]["four_quarter_block_95"][0]>0.
                          for key in ("hard","soft")}
    results["primary"]["ordinary_preservation"] = (results["ordinary"]["contrasts"]["signed"]
                                                      ["four_quarter_block_95"][0]>-.01)

    write(root/"summary.json",results)
    write(root/"held-receipts.json",receipts)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("select","report"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    (select if a.phase=="select" else report)(a.root)
