"""Freeze and compare mention-local temporal binding with independent pooling."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def stage_hash(root, name):
    return hashlib.sha256((root/f"{name}.npz").read_bytes()).hexdigest()


def fit_head(train):
    include=(train["meta"][:,2]==0)&(train["valid"]&train["gold"]).any(axis=1)
    x,valid,gold=(train[k][include] for k in ("x","valid","gold"))
    targets=(gold&valid).astype(float)
    targets/=targets.sum(axis=1,keepdims=True)
    def loss(w):
        logits=np.where(valid,x@w,-1e4)
        errors=(softmax(logits,axis=1)-targets)/len(x)
        nll=np.mean(logsumexp(logits,axis=1)-(targets*logits).sum(axis=1))
        return nll+0.005*np.dot(w,w),np.einsum("ri,rij->j",errors,x)+0.01*w
    solved=minimize(loss,np.ones(4),method="L-BFGS-B",jac=True,
                    bounds=[(0,None)]*3+[(None,None)],options={"ftol":1e-11,"maxiter":200})
    return solved.x,{"converged":bool(solved.success),"iterations":int(solved.nit),
                     "penalized_loss":float(solved.fun),"training_queries":int(include.sum())}


def read_scores(data,w,arm):
    x=data["x"]
    semantic=x[...,0]*w[0]+x[...,3]*w[3]
    temporal=x[...,1:3]@w[1:3]
    if arm=="frozen_qa":
        semantic=x[...,0];temporal=np.zeros_like(semantic)
    if arm=="year":
        semantic=np.zeros_like(semantic);temporal=x[...,1]+x[...,2]
    joint=semantic+temporal
    scores=[];best=[];lift=[];mixed=[]
    for cand in (0,1):
        enabled=(data["options"]==cand)&data["valid"]
        a=np.where(enabled,semantic,-1e4)
        b=np.where(enabled,temporal,-1e4)
        combo=np.where(enabled,joint,-1e4)
        joint_score=combo.max(axis=1)
        separate=np.where(enabled.any(axis=1),a.max(axis=1)+b.max(axis=1),-1e4)
        lift.append(separate-joint_score)
        mixed.append(np.abs(separate-joint_score)>1e-10)
        scores.append(separate if arm=="independent" else joint_score)
        best.append(combo.argmax(axis=1))
    return np.column_stack(scores),np.column_stack(best),np.column_stack(lift),np.column_stack(mixed)


ARMS=("frozen_qa","year","joint","independent")


def choose(scores, cutoff):
    top=scores.argmax(axis=1)
    difference=np.abs(scores[:,0]-scores[:,1])
    if cutoff is None:
        return np.full(len(top),2)
    return np.where((difference>=cutoff)&(difference>0),top,2)


def cutoff(scores,data):
    use=data["meta"][:,2]==0
    scores=scores[use]
    target=data["meta"][use,1]
    margin=np.abs(scores[:,0]-scores[:,1])
    best,threshold=0,None
    for cut in sorted(set(margin[margin>0]),reverse=True):
        pred=choose(scores,cut)
        count=int((pred!=2).sum())
        if ((pred!=2)&(pred!=target)).sum()*10<=len(target) and count>best:
            best,threshold=count,float(cut)
    return threshold


def freeze(root):
    train,dev=(np.load(root/f"{name}.npz") for name in ("train","dev"))
    weights,receipt=fit_head(train)
    freeze={"weights":weights.tolist(),"fitting":receipt,
            "train_hash":stage_hash(root,"train"),"dev_hash":stage_hash(root,"dev"),
            "cutoffs":{arm:cutoff(read_scores(dev,weights,arm)[0],dev) for arm in ARMS}}
    (root/"seal.json").write_text(json.dumps(freeze,indent=2,sort_keys=True)+"\n")


def bootstrap(article,values):
    _,groups=np.unique(article,return_inverse=True)
    n=np.bincount(groups)
    effects=np.bincount(groups,weights=values)
    rng=np.random.default_rng(1713)
    sample=rng.integers(0,len(n),size=(4000,len(n)))
    replay=effects[sample].sum(axis=1)/n[sample].sum(axis=1)
    return {"mean":float(values.mean()),"ci95":np.quantile(replay,[0.025,0.975]).tolist()}


def pair_rows(data,pred,where):
    vec=data["meta"][where]
    counts=np.unique(vec[:,0],return_counts=True)[1]
    if not np.all(counts==2):
        raise ValueError("unpaired panels")
    return pred[where].reshape(-1,2),vec[:,0].reshape(-1,2)[:,0]


def held(root):
    seal_path=root/"seal.json"
    receipt=json.loads(seal_path.read_text())
    for name in ("train","dev"):
        if stage_hash(root,name)!=receipt[f"{name}_hash"]:
            raise ValueError(f"stale seal on {name}")
    data=np.load(root/"test.npz")
    weights=np.array(receipt["weights"])
    article=data["articles"]
    results={"seal_sha256":hashlib.sha256(seal_path.read_bytes()).hexdigest(),"arms":{},
             "fit":receipt,"encoder":{s:json.loads((root/f"{s}-encoder.json").read_text())
                                     for s in ("train","dev","test")}}
    correct_pairs={}
    for arm in ARMS:
        scores,best,lift,mixed=read_scores(data,weights,arm)
        pred=choose(scores,receipt["cutoffs"][arm])
        output={}
        for view,name in enumerate(("native","year_removed","sham")):
            rows=data["meta"][:,2]==view
            reads,which=pair_rows(data,pred,rows)
            both=np.all(reads==np.array([0,1]),axis=1)
            if view==0:
                correct_pairs[arm]=both.astype(float)
            truth=data["meta"][rows,1]
            accepted=pred[rows]!=2
            chosen=np.clip(pred[rows],0,1)
            picked=best[rows][np.arange(len(chosen)),chosen]
            gold_occ=data["gold"][rows][np.arange(len(chosen)),picked]
            output[name]={
                "pairs":len(both),"both_correct":int(both.sum()),"accepted":int(accepted.sum()),
                "correct":int((pred[rows]==truth).sum()),
                "wrong":int((accepted&(pred[rows]!=truth)).sum()),
                "correct_annotated_occurrence":int((accepted&gold_occ).sum()),
                "same_value_on_both_queries":int(((reads[:,0]==reads[:,1])&(reads[:,0]!=2)).sum()),
            }
        y,_=pair_rows(data,pred,data["meta"][:,2]==1)
        sham,which=pair_rows(data,pred,data["meta"][:,2]==2)
        effect=((sham==[0,1]).astype(float)-(y==[0,1]).astype(float)).mean(axis=1)
        output["matched_sham_minus_year_removal"]=bootstrap(article[which],effect)
        native=data["meta"][:,2]==0
        single=np.column_stack([((data["options"]==c)&data["valid"]).sum(axis=1)==1 for c in (0,1)])
        raw_diff=(lift[:,1]-lift[:,0])[native]
        output["geometry"]={"native_cross_mention_maxima":int(mixed[native].sum()),
                            "singleton_max_diff":float(np.max(np.abs(lift[native][single[native]]))),
                            "candidate_contrast_difference_quantiles":np.quantile(raw_diff,[0,.05,.5,.95,1]).tolist()}
        results["arms"][arm]=output
    results["pair_contrasts"]={name:bootstrap(article,correct_pairs["joint"]-correct_pairs[name])
                               for name in ("year","frozen_qa","independent")}
    results["advance"] = all(results["pair_contrasts"][n]["mean"]>=0.05
                             and results["pair_contrasts"][n]["ci95"][0]>0 for n in ("year","frozen_qa"))
    (root/"results.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","held"));p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.stage=="fit":
        if (a.root/"test.npz").exists():
            raise RuntimeError("fit cannot run where held tensors exist")
        freeze(a.root)
    else:
        held(a.root)
