"""Fit lexical score residuals on OpenStax and evaluate strictly locked meeting tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from aggregate import SEEDS
from fit import array_hash, cache_probs, cache_view, get, held_counts, prior, train_rows, WIDTH
from mixture import switching
from read_model import audit, fit, likelihood, maps, score, smoothing, weights

LEXICAL_SHA = "311af8b77ef781732e9d6886fb9abd5c75df8ec7704c3efab6ac97e9b9026879"
PROTOCOL_SHA = "2e9579a4e0e041da637965433539a91dc3e4718d47990a76424102dd73438a7c"
YEARS=("2018","2019")
ARMS=("separable","interaction")
CONTRASTS={"interaction_over_fixed":("fixed_smoothed","interaction"),
           "separable_over_fixed":("fixed_smoothed","separable"),
           "interaction_over_separable":("separable","interaction"),
           "sham_cost":("interaction_sham","interaction"),
           "smoothing_gain":("fixed_plain","fixed_smoothed"),
           "fixed_over_uniform":("uniform","fixed_smoothed")}


def features(tape, previous, transitions):
    age=np.log1p(tape["lag"].astype(np.float64))/np.log(4097)
    length=(tape["length"].astype(np.float64)-2)/4
    values=tape["values"]
    present=tape["present"]
    support=np.zeros(values.shape,dtype=np.float64)
    for j in range(values.shape[1]):
        support[:,j]=((values[:,j,None]==values)&present).sum(axis=1)
    support/=np.maximum(present.sum(axis=1,keepdims=True),1)
    bigram=np.sqrt(transitions[previous[:,None],values])
    geom=np.stack((length,1-age,support,bigram),axis=-1)*present[...,None]
    legacy=np.stack((length,-age,length*(1-age)),axis=-1)
    return geom,legacy


def inputs(data,train,anchor):
    tape=cache_view(data,4096)
    context=train[:,:-1].ravel().astype(np.int64)
    target=train[:,1:].ravel().astype(np.int64)
    unigram=np.bincount(target,minlength=256)
    unigram=(unigram+.5)/(unigram.sum()+128)
    pairs=np.bincount(context*256+target,minlength=256**2).reshape(256,256)
    transitions=(pairs+8*unigram)/(pairs.sum(axis=1,keepdims=True)+8)
    previous=data["windows"][:,:-1].ravel()
    observed=data["windows"][:,1:].ravel()
    geom,legacy=features(tape,previous,transitions)
    # Scored labels are absent from the feature interface. Altering the tape's
    # unused window payload cannot change the weights for a fixed prefix.
    altered={**tape,"windows":tape["windows"] ^ np.uint8(41)}
    green,secondary=features(altered,previous,transitions)
    np.testing.assert_array_equal(geom,green)
    np.testing.assert_array_equal(legacy,secondary)
    total=len(data["windows"])
    k=tape["values"].shape[-1]
    present=tape["present"].reshape(total,WIDTH,k)
    labels=(tape["values"]==observed[:,None]).reshape(present.shape)
    old=legacy@np.asarray(anchor["caches"]["count_long"][:3])
    count=anchor["count"]
    base=np.exp(held_counts(train,data["windows"],count["order"],count["alpha_idx"])).reshape(total,WIDTH)
    return geom.reshape(*present.shape,4),old.reshape(present.shape),present,labels,base,unigram[observed].reshape(base.shape)


def context(old,original,seed):
    anchors=json.loads(original.read_text())
    if prior.stamp(original)!=LEXICAL_SHA or prior.stamp(old/"train.npz")!=anchors["previous_input_hashes"]["train"]:
        raise ValueError("frozen local or lexical expert changed")
    anchor=anchors["seeds"][str(seed)]
    train=train_rows(get(old,"train")["windows"],seed)
    if array_hash(train)!=anchor["train_sample"]:
        raise ValueError("count exposure changed")
    return train,anchor,anchors


def fit_stage(root,old,original,seed):
    if prior.stamp(root/"PROTOCOL.md")!=PROTOCOL_SHA:
        raise ValueError("locked design changed")
    train,anchor,anchors=context(old,original,seed)
    if prior.stamp(old/"dev.npz")!=anchors["previous_input_hashes"]["dev"]:
        raise ValueError("fitting tape changed")
    grad=audit()
    data=get(old,"dev")
    g,o,p,y,b,m=inputs(data,train,anchor)
    cache=(weights(o,p)*y).sum(axis=-1)
    independent,_,valid=cache_probs(cache_view(data,4096),anchor["caches"]["count_long"])
    np.testing.assert_allclose(cache.ravel(),independent,atol=1e-14,rtol=0)
    baseline,_=switching(b.ravel(),np.where(valid,.25*b.ravel()+.75*independent,b.ravel()),.04,.10,2/7)
    np.testing.assert_allclose(likelihood(b,cache,p.any(axis=-1),m,0.)[0].ravel(),baseline,atol=1e-13,rtol=0)
    epsilon=smoothing(b,cache,p.any(axis=-1),m)
    fitted={arm:fit(maps(g,arm),o,p,y,b,m,epsilon) for arm in ARMS}
    l,_=likelihood(b,cache,p.any(axis=-1),m,epsilon)
    out={"seed":seed,"protocol":PROTOCOL_SHA,"original_experts":LEXICAL_SHA,
         "smoothing":epsilon,"gradient_audit":grad,"dev_fixed_smoothed":float(l.mean()),"fits":fitted}
    prior.write(root/f"fit-{seed}.json",out)


def tally(data,losses,groups):
    names,ids=np.unique(np.repeat(data["chapter"],WIDTH),return_inverse=True)
    summary={}
    for name,mask in groups.items():
        valid=mask.ravel()
        summary[name]={"meetings":names.tolist(),"counts":np.bincount(ids[valid],minlength=len(names)).tolist(),
                       "sums":{a:np.bincount(ids[valid],weights=l.ravel()[valid],minlength=len(names)).tolist()
                               for a,l in losses.items()}}
    return summary


def geometry(g,p,y):
    x=g[p]
    tag=y[p]
    scale=np.linalg.svd(x-x.mean(axis=0),compute_uv=False)**2
    correct=x[tag].mean(axis=0)
    distractor=x[~tag].mean(axis=0)
    return {"candidates":len(x),"correct_candidates":int(tag.sum()),"pca_explained":(scale/scale.sum()).tolist(),
            "correct_centroid":correct.tolist(),"other_centroid":distractor.tolist()}


def rotate(data):
    v=data["4096_values"].copy()
    count=np.zeros(len(v),dtype=bool)
    for row in np.flatnonzero(((data["4096_lag"]>128)&(data["4096_length"]>0)).sum(axis=1)>1):
        indices=np.flatnonzero((data["4096_lag"][row]>128)&(data["4096_length"][row]>0))
        prior_values=v[row,indices].copy()
        v[row,indices]=np.roll(prior_values,1+row%(len(indices)-1))
        count[row]=not np.array_equal(prior_values,v[row,indices])
    return v,count


def seal(root):
    files={}
    for seed in SEEDS:
        p=root/f"fit-{seed}.json"
        f=json.loads(p.read_text())
        if f["seed"]!=seed or f["protocol"]!=PROTOCOL_SHA or f["original_experts"]!=LEXICAL_SHA:
            raise ValueError("fit differs from locked experiment")
        files[p.name]=prior.stamp(p)
    for filename in ("source-receipt.json","PROTOCOL.md"):
        files[filename]=prior.stamp(root/filename)
    prior.write(root/"fit-seal.json",{"files":files,"protocol":PROTOCOL_SHA,"original_experts":LEXICAL_SHA})


def score_stage(root,old,original,seed):
    locked=json.loads((root/"fit-seal.json").read_text())
    if locked["protocol"]!=PROTOCOL_SHA or locked["original_experts"]!=LEXICAL_SHA:
        raise ValueError("incorrect fit seal")
    for name,digest in locked["files"].items():
        if prior.stamp(root/name)!=digest:
            raise ValueError(f"sealed file changed: {name}")
    train,anchor,_=context(old,original,seed)
    f=json.loads((root/f"fit-{seed}.json").read_text())
    eps=f["smoothing"]
    origin=json.loads((root/"source-receipt.json").read_text())
    out={"seed":seed,"fit_seal":prior.stamp(root/"fit-seal.json"),"years":{}}
    for domain in YEARS:
        tape_id=origin["years"][domain]["tape_sha256"]
        if prior.stamp(root/f"{domain}.npz")!=tape_id:
            raise ValueError("held tape differs from sealed source receipt")
        d=get(root,domain)
        g,o,p,y,b,m=inputs(d,train,anchor)
        present=p.any(axis=-1)
        hits=(p&y).any(axis=-1)
        can_rerank=hits&np.any(p&~y,axis=-1)
        static_weights=weights(o,p)
        cp=(static_weights*y).sum(axis=-1)
        fixed,prior_state=likelihood(b,cp,present,m,eps)
        losses={"fixed_smoothed":fixed,"fixed_plain":likelihood(b,cp,present,m,0.)[0],
                "uniform":likelihood(b,(weights(np.zeros_like(o),p)*y).sum(axis=-1),present,m,eps)[0]}
        observations={}
        for arm in ARMS:
            t=np.asarray(f["fits"][arm]["weights"])
            L,state,cache,W=score(t,maps(g,arm),o,p,y,b,m,eps)
            losses[arm]=L
            if arm=="interaction":
                intervention_weights=W
            restored=(1-eps)*((1-.75*prior_state*present)*b+.75*prior_state*present*cache)+eps*m
            immediate=fixed+np.log(restored)
            following=-np.log(restored)-L
            np.testing.assert_allclose(immediate+following,fixed-L,atol=5e-15,rtol=0)
            oracle=(1-eps)*((1-.75*prior_state*present)*b+.75*prior_state*hits)+eps*m
            best=np.take_along_axis(y,np.argmax(W,axis=-1)[...,None],axis=-1)[...,0]
            fixed_best=np.take_along_axis(y,np.argmax(static_weights,axis=-1)[...,None],axis=-1)[...,0]
            observations[arm]={"cache_probability_when_target_present":float(cache[hits].mean()),
                               "fixed_cache_probability_when_target_present":float(cp[hits].mean()),
                               "first_candidate_accuracy_in_mixed":float(best[can_rerank].mean()),
                               "fixed_first_candidate_accuracy_in_mixed":float(fixed_best[can_rerank].mean()),
                               "mean_predictive_heavy_trust":float(state[present].mean()),
                               "fixed_predictive_heavy_trust":float(prior_state[present].mean()),
                               "posthoc_at_fixed_trust_oracle_gain":float((fixed+np.log(oracle)).mean()),
                               "posthoc_immediate_gain":float(immediate.mean()),
                               "posthoc_state_mediated_gain":float(following.mean())}
        change,changed=rotate(d)
        tokens=d["windows"][:,1:].ravel()
        sham_cache=(intervention_weights*(change==tokens[:,None]).reshape(p.shape)).sum(axis=-1)
        losses["interaction_sham"]=likelihood(b,sham_cache,present,m,eps)[0]
        groups={"all":np.ones(b.shape,bool),"has_target":hits,"mixed_candidates":can_rerank,
                "no_target":~hits,"no_cache":~present,"far_rotation_changed":changed.reshape(b.shape)}
        out["years"][domain]={"tape_sha256":tape_id,"tallies":tally(d,losses,groups),
                              "geometry":geometry(g,p,y),"observations":observations}
    prior.write(root/f"held-{seed}.json",out)


def aggregate(root):
    rows=[json.loads((root/f"held-{seed}.json").read_text()) for seed in SEEDS]
    seal_hash=prior.stamp(root/"fit-seal.json")
    if any(r["fit_seal"]!=seal_hash for r in rows):
        raise ValueError("different fit seals at aggregation")
    out={"fit_seal":seal_hash,"years":{}}
    for year in YEARS:
        ys=[r["years"][year] for r in rows]
        if len({r["tape_sha256"] for r in ys})!=1:
            raise ValueError("different held tapes at aggregation")
        groups={}
        for name in ys[0]["tallies"]:
            sets=[r["tallies"][name] for r in ys]
            counts=np.asarray(sets[0]["counts"])
            if any(not np.array_equal(counts,s["counts"]) or s["meetings"]!=sets[0]["meetings"] for s in sets):
                raise ValueError("inconsistent dependence units")
            active=counts>0
            n=counts[active]
            sums={k:np.asarray([r["sums"][k] for r in sets])[:,active] for k in sets[0]["sums"]}
            boot=np.random.default_rng(20963).integers(0,len(n),(6000,len(n)))
            contrasts={}
            for kind,(a,b) in CONTRASTS.items():
                delta=sums[a]-sums[b]
                mean=delta.mean(axis=0)
                samples=mean[boot].sum(axis=1)/n[boot].sum(axis=1)
                contrasts[kind]={"gain":float(mean.sum()/n.sum()),"ci95":np.quantile(samples,[.025,.975]).tolist(),
                                 "seed_gains":(delta.sum(axis=1)/n.sum()).tolist()}
            groups[name]={"bytes":int(n.sum()),"meetings":len(n),"contrasts":contrasts,
                          "nll":{k:float(v.mean(axis=0).sum()/n.sum()) for k,v in sums.items()}}
        out["years"][year]=groups
    out["advance"]=all(
        scores["all"]["contrasts"][k]["gain"]>=.005
        and scores["all"]["contrasts"][k]["ci95"][0]>0
        and min(scores["all"]["contrasts"][k]["seed_gains"])>0
        for scores in out["years"].values() for k in ("interaction_over_fixed","interaction_over_separable"))
    prior.write(root/"summary.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","seal","score","summary"))
    p.add_argument("root",type=Path)
    p.add_argument("old",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("--seed",choices=SEEDS,type=int)
    a=p.parse_args()
    if a.mode in ("fit","score") and a.seed is None:
        p.error("--seed is required for fit and score")
    if a.mode=="fit":
        fit_stage(a.root,a.old,a.original,a.seed)
    elif a.mode=="seal":
        seal(a.root)
    elif a.mode=="score":
        score_stage(a.root,a.old,a.original,a.seed)
    else:
        aggregate(a.root)
