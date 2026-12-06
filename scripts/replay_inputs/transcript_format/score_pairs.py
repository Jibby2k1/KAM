"""Paired next-token scores on word-identical transcript formats."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_gate import ETA,G,readings,tape_distribution
from probe import numpy_data,sha

FORMATS=("raw","flat","speaker_seams","prose_seams")
CELLS=((12,12),(24,12),(12,24),(24,24))


def read_row(z, local, form):
    ctx=z[f"{form}_x"]
    targets=z["target"]
    bank=z[f"{form}_bank"]
    a=np.pad(np.stack([ctx[:,-1],targets],-1),((0,0),(65,0)))
    known={}
    for width in (12,24):
        maps={k:bank[:,:,:width,i] for i,k in enumerate(("value","second","age","depth"))}
        d=tape_distribution({**maps,"windows":a})
        fresh,fixed,_,gate=readings(local,local,d,G[0],ETA[0])
        known[width]=dict(fresh=fresh[:,1],fixed=fixed[:,1],gate=gate[:,1],hard=d["hard"][:,1],
                          hit=d["mass"][:,1]>0)
    projections={}
    for c,r in CELLS:
        previous=known[r]
        p=(1-previous["gate"])*known[c]["fresh"]+previous["gate"]*previous["hard"]
        if c==r:
            np.testing.assert_array_equal(p,previous["fixed"])
        projections[f"{c}_{r}"]=p
    base=projections["12_12"]
    advantage={k:np.log(v/base) for k,v in projections.items()}
    advantage["interaction"]=advantage["24_24"]-advantage["24_12"]-advantage["12_24"]
    h1,h2=(known[n]["hit"] for n in (12,24))
    assert not (h1&~h2).any()
    changed=advantage["24_12"]
    groups={"new_supported":~h1&h2, "old_supported_help":h1&(changed>0),
            "old_supported_hurt":h1&(changed<0),"unchanged":changed==0,
            "no_support_both":~h1&~h2&(changed!=0)}
    parts={k:dict(n=int(m.sum()),gain_sum=float(changed[m].sum())) for k,m in groups.items()}
    np.testing.assert_allclose(sum(v["gain_sum"] for v in parts.values()),changed.sum(),atol=1e-11,rtol=0)
    assert sum(v["n"] for v in parts.values())==len(targets)
    return dict(targets=len(targets),local_nll=float(-np.log(local[:,1]).mean()),
                nll={k:float(-np.log(v).mean()) for k,v in projections.items()},
                gain={k:float(v.mean()) for k,v in advantage.items()},
                reachability=parts)


def estimate(a,b=None):
    if b is not None:
        np.testing.assert_array_equal(a[:,0],b[:,0])
        a=np.stack([a[:,0],a[:,1]-b[:,1]],axis=-1)
    n=a[:,0].sum()
    rng=np.random.default_rng(904861)
    ix=rng.integers(len(a),size=(10000,len(a)))
    weighted=a[ix].sum(1)
    q=np.quantile(weighted[:,1]/weighted[:,0],[.025,.975]).tolist()
    return dict(gain=float(a[:,1].sum()/n),ci95=q,targets=int(n))


def run(work):
    rec=work/"source-receipt.json"
    manifest=json.loads(rec.read_text())
    lock=work/"LOCK.json"
    assert manifest["lock"]==sha(lock) and json.loads(lock.read_text())["protocol"]==sha(work/"PROTOCOL.md")
    summary={}
    per={}
    checks={}
    for model in ("distil","neo"):
        cohorts={}
        reports={}
        seals={}
        for date,d in manifest["domains"].items():
            path=work/f"{model}-{date}.json"
            seal=json.loads(path.read_text())
            assert seal["lock"]==sha(lock) and seal["source"]==sha(rec) and seal["tape"]==d["sha256"]
            x=numpy_data(work/f"{model}-{date}.npz",seal["sha256"])
            tape=numpy_data(work/f"pairs-{date}.npz",d["sha256"])
            reports[date]={k:read_row(tape,np.exp(x[k].astype(np.float64)),k) for k in FORMATS}
            seals[date]=sha(path)
        for y in ("2025","2026"):
            data=[v for k,v in reports.items() if k.startswith(y)]
            t=sum(d["raw"]["targets"] for d in data)
            keys=(*[f"{c}_{r}" for c,r in CELLS],"interaction")
            tables={form:{cell:np.asarray([[d[form]["targets"],d[form]["targets"]*d[form]["gain"][cell]]
                                          for d in data]) for cell in keys} for form in FORMATS}
            terms={f:{k:estimate(v) for k,v in rows.items()} for f,rows in tables.items()}
            changes={f:estimate(tables[f]["24_12"],tables["raw"]["24_12"]) for f in FORMATS if f!="raw"}
            matched_seam=estimate(tables["speaker_seams"]["24_12"],tables["prose_seams"]["24_12"])
            ppl={f:{c:float(np.exp(sum(d[f]["targets"]*d[f]["nll"][c] for d in data)/t))
                    for c in keys if c!="interaction"} for f in FORMATS}
            local_ppl={f:float(np.exp(sum(d[f]["targets"]*d[f]["local_nll"] for d in data)/t)) for f in FORMATS}
            cohorts[y]=dict(estimated=terms,format_minus_raw=changes,matched_seam_difference=matched_seam,
                            perplexity=ppl,local_perplexity=local_ppl,targets=t,transcripts=len(data))
        summary[model]=cohorts
        per[model]=reports
        checks[model]=seals
    pass_by_model={}
    for model,values in summary.items():
        q=values["2026"]["estimated"]["flat"]["24_12"]
        pass_by_model[model]=q["gain"]>=.001 and q["ci95"][0]>0
    return dict(source=sha(rec),scorer=sha(Path(__file__)),receipts=checks,
                pass_by_model=pass_by_model,passes=all(pass_by_model.values()),summary=summary,dates=per)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.work),sort_keys=True,indent=2)+"\n")
