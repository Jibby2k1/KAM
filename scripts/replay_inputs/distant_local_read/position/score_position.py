"""Read frozen matched offsets and prefix interventions on opened documents."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def checked(p,digest):
    assert sha(p)==digest,p
    with np.load(p,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def report(vectors):
    rows=np.array([[len(z),z.sum()] for z in vectors])
    indices=np.random.default_rng(719200).integers(len(rows),size=(10000,len(rows)))
    samples=rows[indices].sum(1)
    return dict(nll_increase=float(rows[:,1].sum()/rows[:,0].sum()),
                ci95=np.quantile(samples[:,1]/samples[:,0],[.025,.975]).tolist(),
                tokens=int(rows[:,0].sum()),documents=len(rows))


def run(parent,work,out):
    src=read(work/"sources.json")
    lock=read(work/"CAPTURE_LOCK.json")
    assert sha(work/"sources.json")==lock["source"]
    assert sha(work/"PROTOCOL.md")==lock["protocol"]
    assert sha(parent/"sources.json")==src["parent"]
    parent_docs=read(parent/"sources.json")["domains"]
    comparisons={f"offset{j}_vs_native128":(f"offset{j}","offset0") for j in (64,128,256,384)}
    comparisons.update(native512_vs_native128=("full","offset0"),donor_vs_native512=("donor","full"),
                       reordered_vs_native512=("blocks","full"),masked_vs_crop=("masked","offset384"))
    result={}
    for m in ("distil","neo"):
        docs={}
        parity={}
        for key,s in src["domains"].items():
            tape=checked(work/f"position-{key}.npz",s["tape"])
            receipt_file=work/f"{m}-{key}.json"
            receipt=read(receipt_file)
            assert receipt["lock"]==sha(work/"CAPTURE_LOCK.json") and receipt["tape"]==s["tape"]
            z=checked(work/f"{m}-{key}.npz",receipt["sha256"])
            parent_receipt=read(parent/f"{m}-{key}.json")
            assert s["parent"]==parent_receipt["tape"]==parent_docs[key]["sha256"]
            prior=checked(parent/f"{m}-{key}.npz",parent_receipt["sha256"])
            mask=float(np.max(np.abs(z["masked"]-z["offset384"])))
            absolute=max(float(np.max(np.abs(z[a]-prior[b][tape["rows"]])))
                         for a,b in (("offset0","native128"),("full","native512"),("offset384","aligned128")))
            parity[key]=dict(masked_crop_max_error=mask,parent_max_error=absolute,
                             receipt=sha(receipt_file))
            docs[key]={name:z[b].astype(float)-z[a].astype(float) for name,(a,b) in comparisons.items()}
        overall={}
        for group in ("books","debates","all"):
            s=[r for k,r in docs.items() if group=="all" or src["domains"][k]["family"]==group]
            overall[group]={k:report([r[k] for r in s]) for k in comparisons}
        result[m]=dict(summary=overall,parity=parity,masked_crop_pass=all(r["masked_crop_max_error"]<=.0002 for r in parity.values()),
                       parent_pass=all(r["parent_max_error"]<=.0002 for r in parity.values()))
    out.write_text(json.dumps(dict(scope="opened follow-up; document paired diagnostic",
                                   source=sha(work/"sources.json"),models=result),
                              indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","work","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.parent,a.work,a.out)
