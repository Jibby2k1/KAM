"""Cross causal candidate capacity with a fixed lexical read and an oracle."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from analyze_gate import G, ETA, readings, tape_distribution
from prepare_transfer import new_docs
from probe import numpy_data, sha

FIELDS=("value","second","age","depth")
ARMS=("original","more24","more48","diverse12")


def inventories(tokens, positions):
    out={k:np.zeros((len(positions),n,4),dtype=np.int32)
         for k,n in zip(ARMS,(12,24,48,12))}
    history={}
    row=0
    for t in range(max(1,positions[0]-2048),positions[-1]+1):
        keys=[tuple(tokens[t-d:t]) for d in range(min(4,t),0,-1)]
        if t==positions[row]:
            found={}
            for key in keys:
                for i in reversed(history.get(key,())):
                    if t-i>2048:
                        break
                    if t-i>=8:
                        found.setdefault(i,len(key))
                    if len(found)==48:
                        break
                if len(found)==48:
                    break
            records=[(tokens[i],tokens[i+1],t-i,depth) for i,depth in found.items()]
            if records:
                arr=np.asarray(records,dtype=np.int32)
                _,first=np.unique(arr[:,:2],axis=0,return_index=True)
                used=np.sort(first)
                remain=np.setdiff1d(np.arange(len(arr)),used)
                choice=np.concatenate([used,remain])[:12]
                for tag,width in zip(ARMS[:3],(12,24,48)):
                    x=arr[:width]
                    out[tag][row,:len(x)]=x
                d=arr[choice]
                out["diverse12"][row,:len(d)]=d
            row+=1
            if row==len(positions):
                break
        for key in keys:
            history.setdefault(key,deque(maxlen=24)).append(t)
    assert row==len(positions)
    return out


def candidate_tapes(initial, sources):
    n=len(initial["windows"])
    arr={k:np.zeros((n,64,width,4),dtype=np.int32) for k,width in zip(ARMS,(12,24,48,12))}
    checks=0
    for name, seq in sorted(sources.items()):
        where=np.flatnonzero(initial["groups"]==name)
        offsets={seq[j:j+129].astype(np.uint16).tobytes():j for j in range(0,len(seq)-128,64)}
        starts=np.asarray([offsets[x.astype(np.uint16).tobytes()] for x in initial["windows"][where]])
        target=(starts[:,None]+np.arange(65,129)).ravel()
        np.testing.assert_array_equal(seq[target],initial["windows"][where,65:].ravel())
        d=inventories(seq,target)
        for k,x in d.items():
            selected=x[...,3]>0
            start=target[:,None]-x[...,2]
            assert np.all(start[selected]+1<np.broadcast_to(target[:,None],start.shape)[selected])
            np.testing.assert_array_equal(seq[start[selected]],x[...,0][selected])
            np.testing.assert_array_equal(seq[start[selected]+1],x[...,1][selected])
            arr[k][where]=x.reshape(len(where),64,x.shape[1],4)
        for r in np.random.default_rng(854440).choice(len(target),2,replace=False):
            observed=target[r]
            mutated=seq.copy()
            mutated[observed:]=(mutated[observed:]+113)%50257
            probe=inventories(mutated,np.asarray([observed]))
            for k in d:
                np.testing.assert_array_equal(d[k][r],probe[k][0])
            checks+=1
    for i,field in enumerate(FIELDS):
        np.testing.assert_array_equal(arr["original"][...,i],initial[field])
    return arr,checks


def collect(panel, raw, roster, tok, tape, local):
    panels,trials=candidate_tapes(tape,new_docs(raw,tok,roster,panel))
    report={}
    truth=tape["windows"][:,65:]
    obs=tape_distribution(tape)
    prior_fresh, baseline, _, prior_gate=readings(local,local,obs,G[0],ETA[0])
    for k,a in panels.items():
        mats={field:a[...,i] for i,field in enumerate(FIELDS)}
        info=tape_distribution({**mats,"windows":tape["windows"]})
        fresh,retained,_,gate=readings(local,local,info,G[0],ETA[0])
        previous=mats["value"][:,:-1]
        compat=(previous==truth[:,:-1,None]) & (mats["depth"][:,:-1]>0)
        value=mats["second"][:,:-1]
        groups=(value[...,None]==value[...,None,:]) & compat[...,None,:]
        ambiguous=compat.sum(-1)>(groups & compat[..., :,None]).sum(-1).max(-1)
        amb=np.pad(ambiguous,((0,0),(1,0)))
        available=info["joint_correct"]
        ceiling=np.where(available,(1-gate)*fresh+gate,retained)
        x=np.log(retained/baseline)
        current_only=(1-prior_gate)*fresh+prior_gate*obs["hard"]
        retained_only=(1-gate)*prior_fresh+gate*info["hard"]
        g_current=np.log(current_only/baseline)
        g_retained=np.log(retained_only/baseline)
        g_cross=x-g_current-g_retained
        delta={g:[int(np.sum(tape["groups"]==g)*64),float(x[tape["groups"]==g].sum())]
               for g in sorted(set(tape["groups"]))}
        nll=float(-np.log(retained).mean())
        report[k]=dict(targets=int(local.size),first_hits=int((info["mass"]>0).sum()),
                       ambiguous=int(amb.sum()),available=int(available.sum()),
                       ambiguous_available=int((amb&available).sum()),
                       nll=nll,perplexity=float(np.exp(nll)),gain=float(x.mean()),
                       oracle_gain=float(np.log(ceiling/retained).mean()),groups=delta,
                       current_only_gain=float(g_current.mean()),retained_only_gain=float(g_retained.mean()),
                       residual_interaction=float(g_cross.mean()))
    return dict(arms=report,causal_replays=trials)


def paired(panels, key):
    rng=np.random.default_rng(62611)
    num,den=np.zeros(10000),np.zeros(10000)
    for p in panels:
        xy=np.asarray(list(p["arms"][key]["groups"].values()))
        draw=rng.integers(len(xy),size=(10000,len(xy)))
        den+=xy[draw,0].sum(1)
        num+=xy[draw,1].sum(1)
    return np.quantile(num/den,[.025,.975]).tolist()


def main(base, transfer):
    m=base/"subword-occurrence-write/model/tokenizer.json"
    lock=json.loads((transfer/"fit-lock.json").read_text())
    assert sha(m)==lock["tokenizer"]
    tok=Tokenizer.from_file(str(m))
    receipt=transfer/"landmark-receipt.json"
    locked=json.loads(receipt.read_text())
    roster=json.loads((transfer/"roster.json").read_text())
    panels={}
    for panel,s in locked["domains"].items():
        source=transfer/"raw"
        assert all(sha(source/f)==d for f,d in s["raw"].items())
        a=numpy_data(transfer/f"{panel}.npz",s["input_sha256"])
        rs=json.loads((transfer/f"local-{panel}.json").read_text())
        b=numpy_data(transfer/f"local-{panel}.npz",rs["sha256"])
        panels[panel]=collect(panel,source,roster,tok,a,np.exp(b["logp"].astype(np.float64)))
    return dict(source=sha(receipt),panels=panels,
                intervals={k:{a:paired([panels[d] for d in domain],a) for a in ARMS}
                           for k,domain in (("ecb",("ecb",)),("books",("dubois","keller")))})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("transfer",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.write_text(json.dumps(main(a.base,a.transfer),indent=2,sort_keys=True)+"\n")
