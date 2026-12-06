"""Opened-panel isolation of novel-suffix coverage from old-support reweighting."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_width import sha, write
from width_geometry import weights
from analyze_gate import ETA, G, readings, tape_distribution


def inspect(bank, x, y, local):
    cur=bank[:,1]
    narrow=np.pad(weights(cur[:,:12]),((0,0),(0,12)))
    wider=weights(cur)
    valid_old=cur[:,:12,3]>0
    already=((cur[:,:,0,None]==cur[:,None,:12,0]) & valid_old[:,None,:]).any(2)
    novel=wider*~already
    new_mass=novel.sum(1)
    protected=narrow*(1-new_mass[:,None])+novel
    np.testing.assert_allclose(protected.sum(1),wider.sum(1),atol=2e-15,rtol=0)
    match=cur[:,:,0]==y[:,None]
    new_hit=(novel*match).sum(1)>0
    old_hit=(narrow*match).sum(1)>0
    np.testing.assert_allclose((protected*match).sum(1)[new_hit],(wider*match).sum(1)[new_hit],atol=1e-15,rtol=0)
    narrow_tape={"windows":np.pad(np.stack([x[:,-1],y],axis=1),((0,0),(65,0)))}
    for i,key in enumerate(("value","second","age","depth")):
        narrow_tape[key]=bank[:,:,:12,i]
    cache=tape_distribution(narrow_tape)
    _,_,_,gates=readings(local,local,cache,G[0],ETA[0])
    gate=gates[:,1]
    common=(1-gate)*(1-G[0]*cache["any"][:,1])*local[:,1]+gate*cache["hard"][:,1]
    coefficient=(1-gate)*G[0]
    pwide=common+coefficient*(wider*match).sum(1)
    pprotected=common+coefficient*(protected*match).sum(1)
    np.testing.assert_allclose(pprotected[new_hit|~old_hit],pwide[new_hit|~old_hit],rtol=0,atol=1e-15)
    return dict(n=len(y), new_hits=int(new_hit.sum()), old_hits=int(old_hit.sum()),
                gain_sum=float(np.log(pprotected/pwide).sum()), novel_mass=float(new_mass.mean()))


def run(formats, out):
    src=json.loads((formats/"source-receipt.json").read_text())
    models={}
    for model in ("distil","neo"):
        by_date={}
        for date,row in src["domains"].items():
            a=formats/f"pairs-{date}.npz"
            b=formats/f"{model}-{date}.npz"
            receipt=json.loads((formats/f"{model}-{date}.json").read_text())
            assert sha(a)==row["sha256"] and sha(b)==receipt["sha256"]
            with np.load(a) as tape, np.load(b) as captured:
                by_date[date]={f:inspect(tape[f"{f}_bank"],tape[f"{f}_x"],tape["target"],
                                         np.exp(captured[f].astype(float))) for f in ("raw","flat")}
        totals={}
        for year in ("2025","2026"):
            totals[year]={}
            for form in ("raw","flat"):
                pieces=[v[form] for k,v in by_date.items() if k.startswith(year)]
                n=sum(p["n"] for p in pieces)
                totals[year][form]=dict(n=n,gain=sum(p["gain_sum"] for p in pieces)/n)
        models[model]=dict(totals=totals,dates=by_date)
    write(out,dict(models=models, scope="Opened formatting panels only. Equal novel-label probability by construction.",
                   source=sha(formats/"source-receipt.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("formats",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.formats,a.out)
