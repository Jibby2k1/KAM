"""Seal relative readouts and evaluate on native and external held panels."""
import argparse
from pathlib import Path

import numpy as np

from prepare import TARGETS,sha_file
from readout import ARMS,SEEDS,features,intervene,load,prob,read,start,weights,write

TESTS=("test","book","fr")
ROLES=("train","validation",*TESTS)


def seal(root):
    mass=root/"run"/"MASS.json"
    lock=read(mass)
    assert lock["validation"]==sha_file(root/"features"/"validation.json")
    fits={}
    controls={}
    captured={}
    checkpoint=read(root/"CHECKPOINT_LOCK.json")["files"]["model.safetensors"]["sha256"]
    capture=sha_file(root/"capture.py")
    for role in ROLES:
        x=root/"features"/f"{role}.json"
        row=read(x)
        assert row["weights"]==checkpoint and row["code"]==capture
        native="transfer_" if role in ("book","fr") else ""
        assert row["tape"]==sha_file(root/f"{native}tape"/"receipt.json")
        assert row["bank"]==sha_file(root/f"{native}bank"/"receipt.json")
        captured[role]=sha_file(x)
    for seed in SEEDS:
        x=root/"run"/f"fit-{seed}.json"
        d=read(x)
        assert d["mass"]==sha_file(mass) and d["fit_stamp"]==captured["train"] and d["seed"]==seed
        fits[x.name]=sha_file(x)
        controls[seed]=d["arms"]
    return dict(protocol=sha_file(root/"PROTOCOL.md"),mass=sha_file(mass),fits=fits,captured=captured,
        checkpoint=checkpoint,code=sha_file(Path(__file__))),controls


def aggregates(a,z,boot,seed_weights):
    native=[]
    hybrid=[]
    for i in range(0,len(boot),512):
        b=boot[i:i+512]
        seed_weight=seed_weights[:,i:i+512]
        da,dy=a[:,b].sum(2),z[:,b].sum(2)
        for v,n,d in ((native,dy.sum(0),da.sum(0)),
                      (hybrid,(dy*seed_weight).sum(0),(da*seed_weight).sum(0))):
            ok=d>0
            v.extend((n[ok]/d[ok]).tolist())
    if not native:
        return None
    return dict(mean=float(z.sum()/a.sum()),ci=np.quantile(native,[.025,.975]).tolist(),
         seed_and_group_ci=np.quantile(hybrid,[.025,.975]).tolist(),
         per_seed=[float(q/n) if n else None for q,n in zip(z.sum(1),a.sum(1),strict=True)])


def panel(d,param,alpha):
    ids,j=np.unique(d["docs"],return_inverse=True)
    ident=np.bincount(j)
    rng=np.random.default_rng(813873)
    boot=rng.integers(len(ids),size=(20000,len(ids)))
    varied=rng.multinomial(3,np.full(3,1/3),size=len(boot)).T
    n=np.broadcast_to(ident,(3,len(ident)))
    active=d["valid"].any(1)
    hit=d["gold"].any(1)
    local=np.exp(d["local"].astype(np.float64))
    oracle=(1-alpha*active)*local+alpha*hit
    origin=start(d)
    lex=weights(d,origin)
    all_rows={}
    edits=[]
    geometry=[]
    for seed in SEEDS:
        observe=dict(local=-d["local"],full=-d["full"],lexical=-np.log(prob(d,lex,alpha)),oracle=-np.log(oracle))
        deltas={}
        for m in ARMS:
            r=features(d,m)@np.asarray(param[seed][m]["coef"])
            deltas[m]=r
            w=weights(d,origin+r)
            pp=prob(d,w,alpha)
            observe[m]=-np.log(pp)
            if m=="source":
                flag,cut,sham,restored=intervene(d,w,alpha)
                edits.append(np.column_stack((np.bincount(j,weights=flag),
                            np.bincount(j,weights=np.where(flag,cut,0.)),
                            np.bincount(j,weights=np.where(flag,sham,0.)))))
        v=d["valid"]
        vec=[]
        for m in ARMS:
            arr=deltas[m]
            avg=(arr*v).sum(1)/np.maximum(v.sum(1),1)
            vec.append((arr-avg[:,None])[v])
        k,k2=(np.linalg.norm(x) for x in vec)
        geometry.append(dict(score_cosine=float(vec[0]@vec[1]/(k*k2)) if k*k2 else None,
             query_rms=float(np.sqrt(np.mean(vec[0]**2))),source_rms=float(np.sqrt(np.mean(vec[1]**2)))))
        observe.update(source_over_query=observe["query"]-observe["source"],
                       source_over_lexical=observe["lexical"]-observe["source"],
                       lexical_over_local=observe["local"]-observe["lexical"],
                       oracle_over_lexical=observe["lexical"]-observe["oracle"],
                       full_over_oracle=observe["oracle"]-observe["full"])
        for name,v in observe.items():
            all_rows.setdefault(name,[]).append(np.bincount(j,weights=v))
    results={k:aggregates(n,np.asarray(v),boot,varied) for k,v in all_rows.items()}
    e=np.asarray(edits)
    return dict(metrics=results,geometry=geometry,targets=len(j),groups=len(ids),
         support=float(hit.mean()),causal=aggregates(e[:,:,0],e[:,:,1],boot,varied),
         causal_count=int(e[0,:,0].sum()),wrong_sham=aggregates(e[:,:,0],e[:,:,2],boot,varied))


def run(root,params,commit):
    mass=read(root/"run"/"MASS.json")
    diagnostics={}
    for role in TESTS:
        d=load(root,role)
        diagnostics[role]=panel(d,params,mass["mass_for_fit"])
    flags={}
    for role,res in diagnostics.items():
        flags[role]={}
        for comparison in ("source_over_query","source_over_lexical"):
            row=res["metrics"][comparison]
            flags[role][comparison]=row["mean"]>=.002 and row["ci"][0]>0 and sum(x>0 for x in row["per_seed"])>=2
    advance=not mass["diagnostic"] and all(all(x.values()) for x in flags.values())
    write(root/"run"/"result.json",dict(seal=sha_file(commit),panels=diagnostics,mass=mass,
                                     decisions=flags,advance=advance))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("seal","test"))
    a=p.parse_args()
    lock,params=seal(a.root)
    target=a.root/"run"/"SEALED.json"
    if a.mode=="seal":
        assert not target.exists()
        write(target,lock)
    else:
        assert read(target)==lock
        run(a.root,params,target)
