"""Score causal extension and fixed-weight evidence interventions."""
import argparse
from itertools import combinations
from pathlib import Path
import json
import hashlib

import numpy as np

G=.03324692364810315
RESERVE=.25
PRIMARY="full24"
CONTROL="local24"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,report):
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


def check(path,expected):
    assert sha(path)==expected,path
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def weights(bank):
    valid=bank[...,2]>0
    logw=np.where(valid,.75*bank[...,2]-.4*np.log1p(bank[...,1]/8.),-10000.)
    weight=np.exp(logw-logw.max(1,keepdims=True))*valid
    return weight/np.maximum(weight.sum(1,keepdims=True),1.)


def mass(bank,w,y,column=0):
    return ((bank[...,column]==y[:,None])*w).sum(1)


def blend(local,current,active):
    return (1-G*active)*local+G*current


def controlled_sham(far,w,y):
    changed=(far[...,0]!=far[...,3])&(w>0)
    selected=changed&(far[...,0]==y[:,None])
    incorrect=changed&(far[...,0]!=y[:,None])&(far[...,3]!=y[:,None])
    paired=np.zeros_like(selected)
    for i in np.flatnonzero(selected.any(1)):
        size=int(selected[i].sum())
        candidates=np.flatnonzero(incorrect[i])
        if len(candidates)<size:
            selected[i]=False
            continue
        removed=w[i,selected[i]].sum()
        options=list(combinations(candidates,size))
        best=min(options,key=lambda r:(abs(w[i,list(r)].sum()-removed),r))
        paired[i,list(best)]=True
    native_match=far[...,0]==y[:,None]
    mutated=far[...,3]==y[:,None]
    true_edit=np.where(selected,mutated,native_match)
    sham_edit=np.where(paired,mutated,native_match)
    np.testing.assert_array_equal(sham_edit,native_match)
    restored=np.where(selected,native_match,true_edit)
    np.testing.assert_array_equal(restored,native_match)
    return true_edit,sham_edit,restored,selected,paired


def compute(tape,captures,count,kinds):
    y=tape["y"]
    native=np.exp(captures["native128"].astype(float))
    aligned=np.exp(captures["aligned128"].astype(float))
    long=np.exp(captures["native512"].astype(float))
    short,full=tape["local"],tape["full"]
    distant,old=tape["far"],tape["outside512"]
    wl,wf,wd,wo=map(weights,(short,full,distant,old))
    sl=weights(short[:,:18])
    defined=lambda w:(w>0).any(1)
    ln,fn,dn,on=map(defined,(wl,wf,wd,wo))
    ls=defined(sl)
    a,b,c,d=(mass(bank,w,y) for bank,w in ((short,wl),(full,wf),(distant,wd),(old,wo)))
    local_share=np.where(ds:=ls&dn,1-RESERVE,ls.astype(float))
    far_share=np.where(ds,RESERVE,dn.astype(float))
    fixed=mass(short[:,:18],sl,y)*local_share
    clean=fixed+c*far_share
    far_sham=mass(distant,wd,y,column=3)
    full_sham=mass(full,wf,y,column=3)
    split_active=ls|dn
    true,sham,put_back,chosen,sham_chosen=controlled_sham(distant,wd,y)
    regroup=lambda match:blend(native,fixed+(wd*match).sum(1)*far_share,split_active)
    pred={"native128":native,"native512":long,"aligned128":aligned,"count":count,
          "local24":blend(native,a,ln),"full24":blend(native,b,fn),
          "full_sham":blend(native,full_sham,fn),"split18_6":blend(native,clean,split_active),
          "split_sham":blend(native,fixed+far_sham*far_share,split_active),
          "outside512":blend(native,d,on),"long_with_full":blend(long,b,fn),
          "full_oracle":blend(native,(b>0).astype(float),fn),
          "split_remove":regroup(true),"split_decoy":regroup(sham),"split_restored":regroup(put_back)}
    for p in pred.values():
        assert np.all(p>0.) and np.all(p<=1.)
    np.testing.assert_array_equal(pred["split18_6"],pred["split_decoy"])
    np.testing.assert_array_equal(pred["split18_6"],pred["split_restored"])
    wd_reserved=wd*far_share[:,None]
    selected=chosen.any(1)
    target_class=kinds[y]
    distant_full=(full[...,1]>128)&(full[...,0]==y[:,None])&(wf>0)
    return dict(
        probabilities=pred,
        support={"local":a>0,"full":b>0,"split":clean>0,"distant_reserve":c>0,"outside512":d>0,
                 "full_distant_only":(a==0)&distant_full.any(1),
                 "outside512_only_v_local":(a==0)&(d>0),
                 "name_or_number":np.isin(target_class,(2,3)),
                 "controlled_edits":selected,"has_far":dn,"full_has":fn},
        edit_mass=(wd_reserved*chosen).sum(1),decoy_mass=(wd_reserved*sham_chosen).sum(1),
    )


def estimate(documents,model_a,model_b,condition=None):
    values=[]
    for rows in documents.values():
        p=rows["probabilities"]
        selected=rows["support"].get(condition,np.ones(len(p[model_a]),bool))
        delta=np.log(p[model_a][selected]/p[model_b][selected])
        values.append([len(delta),float(delta.sum())])
    v=np.asarray(values)
    if v[:,0].sum()==0:
        return dict(gain=None,ci95=None,targets=0)
    ids=np.random.default_rng(119045).integers(len(v),size=(10000,len(v)))
    paired=v[ids].sum(1)
    draws=paired[:,1][paired[:,0]>0]/paired[:,0][paired[:,0]>0]
    return dict(gain=float(v[:,1].sum()/v[:,0].sum()),ci95=np.quantile(draws,[.025,.975]).tolist(),
                targets=int(v[:,0].sum()),documents=len(v))


def summarize(documents):
    keys=next(iter(documents.values()))["probabilities"].keys()
    def mean_nll(key):
        return -float(np.concatenate([np.log(r["probabilities"][key]) for r in documents.values()]).mean())
    nll={k:mean_nll(k) for k in keys}
    estimates={name:estimate(documents,name,CONTROL) for name in keys}
    secondary={
        "full_minus_sham":estimate(documents,PRIMARY,"full_sham"),
        "split_minus_sham":estimate(documents,"split18_6","split_sham"),
        "full_on_novel":estimate(documents,PRIMARY,CONTROL,"full_distant_only"),
        "outside512_on_novel":estimate(documents,"outside512",CONTROL,"outside512_only_v_local"),
        "full_on_capitalized_or_numeric":estimate(documents,PRIMARY,CONTROL,"name_or_number"),
        "full_in_long_minus_long":estimate(documents,"long_with_full","native512"),
        "long_minus_aligned_short":estimate(documents,"native512","aligned128"),
        "distant_removal":estimate(documents,"split18_6","split_remove","controlled_edits"),
        "distant_restoration":estimate(documents,"split_restored","split_remove","controlled_edits"),
        "matched_decoy":estimate(documents,"split18_6","split_decoy","controlled_edits"),
    }
    support={k:sum(int(v["support"][k].sum()) for v in documents.values())
             for k in next(iter(documents.values()))["support"]}
    edited=secondary["distant_removal"]["targets"]
    dosing=None if edited==0 else dict(
        targeted_mean=sum(float(r["edit_mass"].sum()) for r in documents.values())/edited,
        decoy_mean=sum(float(r["decoy_mass"].sum()) for r in documents.values())/edited,
        mean_absolute_difference=sum(float(np.abs(r["edit_mass"]-r["decoy_mass"]).sum())
                                     for r in documents.values())/edited)
    times={k:sum(r["timings"][k] for r in documents.values()) for k in ("native128","aligned128","native512")}
    max_peak={k:max(r["peak_bytes"].get(k,0) for r in documents.values()) for k in times}
    return dict(nll=nll,ppl={k:float(np.exp(v)) for k,v in nll.items()},against_local=estimates,
                pairwise=secondary,support=support,edited_mass=dosing,capture_seconds=times,capture_peak_bytes=max_peak,
                documents={k:dict(capture=r["receipt"], targets=len(r["probabilities"]["count"]),
                                  ordinal=estimate({k:r},PRIMARY,CONTROL),
                                  support={t:int(x.sum()) for t,x in r["support"].items()}) for k,r in documents.items()})


def run(work,output):
    lock=read(work/"SCORE_LOCK.json")
    for key,filename in (("capture","CAPTURE_LOCK.json"),("count_fit","COUNT_FIT.json"),("count","count_distant.py"),
                         ("score","score_distant.py"),("protocol","PROTOCOL.md"),("source","sources.json")):
        assert sha(work/filename)==lock[key],filename
    ch=read(work/"COUNT_HELD.json")
    assert ch["fit"]==lock["count_fit"] and ch["sources"]==lock["source"]
    count=check(work/"count-held.npz",ch["sha256"])
    plan=read(work/"sources.json")
    assert sha(work/"token-classes.npy")==plan["classes"]
    classes=np.load(work/"token-classes.npy",allow_pickle=False)
    summary={}
    passes={}
    for backbone in ("distil","neo"):
        docs={}
        for key,spec in plan["domains"].items():
            tape=check(work/f"tape-{key}.npz",spec["sha256"])
            receipt_path=work/f"{backbone}-{key}.json"
            meta=read(receipt_path)
            assert meta["tape"]==spec["sha256"] and meta["lock"]==lock["capture"]
            capture=check(work/f"{backbone}-{key}.npz",meta["sha256"])
            docs[key]=compute(tape,capture,count[key],classes)
            docs[key].update(timings=meta["wall_seconds"],peak_bytes=meta["peak_bytes"],receipt=sha(receipt_path))
        summary[backbone]={g:summarize({k:r for k,r in docs.items() if g=="all" or plan["domains"][k]["family"]==g})
                           for g in ("debates","books","all")}
        for genre in ("debates","books"):
            row=summary[backbone][genre]
            x=row["against_local"][PRIMARY]
            passes[f"{backbone}/{genre}"]=x["gain"]>=.001 and x["ci95"][0]>0 and row["pairwise"]["full_minus_sham"]["gain"]>0
    write(output,dict(summary=summary,decisions=passes,passes=all(passes.values()),lock=sha(work/"SCORE_LOCK.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.out)
