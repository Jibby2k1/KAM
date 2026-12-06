"""Seal fitted heads before held scoring and quantify conditional causal effects."""
import argparse
from pathlib import Path

import numpy as np
import torch

from prepare import sha_file
from readout import BOUND, SEEDS, read, write
from state_fit import ARMS, HELD, Write, lexical, load, minibatch, mixture


CONTEXT=("context","reconstruction")
COMPARE=("adaptive","query","identity")


def signatures(root):
    feature={k:read(root/"features"/f"{k}.json") for k in ("train","validation",*HELD)}
    exemplar=feature["train"]
    keys=("basis","checkpoint")
    assert all(all(row[k]==exemplar[k] for k in keys) for row in feature.values())
    lock=dict(protocol=sha_file(root/"PROTOCOL.md"),code=sha_file(Path(__file__)),
              decoder=sha_file(root/"features"/"decoder.npy"),
              features={k:sha_file(root/"features"/f"{k}.json") for k in feature})
    assert lock["decoder"]==exemplar["decoder"]
    fits={}
    for s in SEEDS:
        fp=root/"fits"/f"{s}.json"
        f=read(fp)
        assert f["seed"]==s and f["train"]==lock["features"]["train"]
        assert f["validation"]==lock["features"]["validation"] and f["protocol"]==lock["protocol"]
        assert f["decoder"]==lock["decoder"]
        fits[str(s)]=sha_file(fp)
    return dict(lock,fits=fits)


def model_for(fit,width,device):
    values={k:torch.as_tensor(v,device=device) for k,v in fit["state"].items()}
    model=Write(width,values["scale"]).to(device)
    model.load_state_dict(values)
    return model.eval()


def geometry(d):
    mask=d["active"]
    rng=np.random.default_rng(601181)
    eligible=np.flatnonzero(mask.cpu().numpy())
    ids=rng.choice(eligible,size=min(1536,len(eligible)),replace=False)
    vals={k:d[k][ids].cpu().numpy().astype(np.float64) for k in ("query","source","sham","identity","teacher")}
    left=rng.integers(len(ids),size=12000)
    right=rng.integers(len(ids),size=len(left))
    use=left!=right
    left,right=left[use],right[use]
    stats={}
    for name,array in vals.items():
        x=array-array.mean(0)
        u,s,vt=np.linalg.svd(x,full_matrices=False)
        eigen=s**2
        distance=np.linalg.norm(x[left]-x[right],axis=-1)
        pca=u[:,:2]*s[:2]
        rp=x@np.linalg.qr(rng.normal(size=(x.shape[1],2)))[0]
        metrics={}
        for view,data in (("pca",pca),("random",rp)):
            small=np.linalg.norm(data[left]-data[right],axis=-1)
            metrics[view]=float(np.corrcoef(distance,small)[0,1])
        stats[name]=dict(participation=float(eigen.sum()**2/(eigen@eigen)),
             top_two_fraction=float(eigen[:2].sum()/eigen.sum()),distance_correlation=metrics,
             pca=pca[:240].round(5).tolist(),random=rp[:240].round(5).tolist())
    def cosine(a,b):
        a=a-a.mean(0)
        b=b-b.mean(0)
        return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
    stats["source_identity_cosine"]=cosine(vals["source"],vals["identity"])
    stats["source_sham_cosine"]=cosine(vals["source"],vals["sham"])
    return stats


def intervals(uid, bootstrap, seed_weights, obs, active):
    # Apply the same group and seed draws to every paired difference.
    numerator=np.stack([np.bincount(uid,weights=np.where(active,x,0.)) for x in obs],axis=1)
    denominator=np.bincount(uid,weights=active.astype(np.float64))
    z=bootstrap@numerator
    n=bootstrap@denominator
    enough=n>0
    sampling=z[enough].mean(1)/n[enough]
    sensitivity=(z[enough]*seed_weights[enough]).sum(1)/(len(SEEDS)*n[enough])
    return dict(mean=float(numerator.mean(1).sum()/denominator.sum()),
                ci=np.quantile(sampling,[.025,.975]).tolist(),
                seed_and_group_ci=np.quantile(sensitivity,[.025,.975]).tolist(),
                per_seed=(numerator.sum(0)/denominator.sum()).tolist(),
                count=int(denominator.sum()))


@torch.inference_mode()
def score(d,dec,fits):
    device=dec.device
    total=len(d["local"])
    _,uid=np.unique(d["group"],return_inverse=True)
    n=uid.max()+1
    rng=np.random.default_rng(893709)
    bootstrap=rng.multinomial(n,np.full(n,1/n),size=10000).astype(np.float64)
    seed_weights=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(bootstrap))
    loss={k:[] for k in ("local","full","lexical",*ARMS)}
    masses={k:[] for k in ARMS}
    edit={k:[] for k in CONTEXT}
    removal={k:[] for k in CONTEXT}
    joint={k:[] for k in CONTEXT}
    for seed in SEEDS:
        pred={k:[] for k in loss}
        fixed={k:[] for k in masses}
        changed={k:[] for k in CONTEXT}
        erased={k:[] for k in CONTEXT}
        moved={k:[] for k in CONTEXT}
        models={k:model_for(fits[seed]["arms"][k],dec.shape[1],device) for k in ARMS}
        for idx in torch.arange(total,device=device).split(1024):
            batch=minibatch(d,idx)
            for k in ("local","full"):
                pred[k].append(-batch[k].cpu().numpy())
            lp=mixture(batch,lexical(batch),.025*batch["active"]).log()
            pred["lexical"].append(-lp.cpu().numpy())
            for arm,m in models.items():
                p,a,_=m(batch,dec,arm)
                assert torch.all(p+1e-12 >= (1-BOUND)*batch["local"].exp())
                pred[arm].append(-p.log().cpu().numpy())
                fixed[arm].append(a.cpu().numpy())
                if arm in CONTEXT:
                    for chart,key in ((changed,"sham"),(erased,"identity")):
                        pp,_,delta=m(batch,dec,arm,override=batch[key])
                        bump=torch.bmm(dec[batch["menu"]],delta.unsqueeze(-1)).squeeze(-1)
                        dist=(batch["menu_lp"]+bump).masked_fill(~batch["menu_valid"],-torch.inf).softmax(-1)
                        clipped=mixture(batch,dist,a)
                        chart[arm].append((p.log()-clipped.log()).cpu().numpy())
                        if key=="sham":
                            moved[arm].append((p.log()-pp.log()).cpu().numpy())
                    same,_,_=models["identity"](batch,dec,"identity",override=batch["identity"])
                    plain,_,_=models["identity"](batch,dec,"identity")
                    torch.testing.assert_close(same,plain,rtol=0,atol=0)
        for k in loss:
            loss[k].append(np.concatenate(pred[k]))
        for k in masses:
            masses[k].append(np.concatenate(fixed[k]))
        for k in edit:
            edit[k].append(np.concatenate(changed[k]))
            removal[k].append(np.concatenate(erased[k]))
            joint[k].append(np.concatenate(moved[k]))
    loss={k:np.asarray(v) for k,v in loss.items()}
    hit=d["hit"].cpu().numpy()
    replace=d["replaced"].cpu().numpy()
    use=np.ones(total,dtype=bool)
    active={"all":use,"miss":~hit,"hit":hit,"replaceable":replace>0}
    delta={}
    for arm in CONTEXT:
        for label in ("all","miss","hit"):
            for baseline in COMPARE:
                delta[f"{arm}/{baseline}/{label}"]=intervals(uid,bootstrap,seed_weights,
                                         loss[baseline]-loss[arm],active[label])
        for name,obs in (("earlier_donor",edit),("identity_replacement",removal),("joint_donor_gate",joint)):
            for label in ("replaceable","miss"):
                selected=active[label] & active["replaceable"] if name in ("earlier_donor","joint_donor_gate") else active[label]
                delta[f"{arm}/{name}/{label}"]=intervals(uid,bootstrap,seed_weights,np.asarray(obs[arm]),selected)
    endpoints={k:{label:float(v[:,m].mean()) for label,m in active.items() if label!="replaceable"}
               for k,v in loss.items()}
    return dict(groups=int(n),targets=total,loss=endpoints,gains=delta,hit=float(hit.mean()),
                menu_recall=float(d["menu_gold"].any(1).float().mean()),sham_coverage=float((replace>0).mean()),
                sham_mass=float(replace.mean()),geometry=geometry(d),
                mean_mass={k:{l:float(np.asarray(v)[:,m].mean()) for l,m in active.items() if l!="replaceable"}
                           for k,v in masses.items()})


def run(root,seal):
    dec=torch.as_tensor(np.load(root/"features"/"decoder.npy",allow_pickle=False),device="cuda")
    results={}
    fits={s:read(root/"fits"/f"{s}.json") for s in SEEDS}
    for role in HELD:
        results[role]=score(load(root,role,"cuda"),dec,fits)
    gains=results["fresh"]["gains"]
    def passed(name,margin):
        m=gains[name]
        return m["mean"]>=margin and m["ci"][0]>0 and sum(e>0 for e in m["per_seed"])>=2
    decisions={}
    for arm in CONTEXT:
        decisions[arm]={m:passed(f"{arm}/{m}/all",.002) for m in COMPARE}
        decisions[arm].update(miss=passed(f"{arm}/identity/miss",.002),
                              intervention=passed(f"{arm}/earlier_donor/replaceable",0.))
    write(root/"result.json",dict(panels=results,seal=sha_file(seal),decisions=decisions,
          advance={k:all(v.values()) for k,v in decisions.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("seal","test"))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    known=signatures(a.root)
    path=a.root/"SEALED.json"
    if a.mode=="seal":
        assert not path.exists()
        write(path,known)
    else:
        assert read(path)==known
        run(a.root,path)
