"""Register position-matched speech targets and causal banks under four formats."""
import argparse
import hashlib
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from coverage import FIELDS, inventories
from materialize import candidates, digest, window_digests
from prepare_capacity import transcript
from probe import sha

FORMATS=("raw","flat","speaker_seams","prose_seams")
WIDTH=128


def read_lines(path):
    page=BeautifulSoup(path.read_bytes(),"html.parser")
    box,=page.select("div.page-transcript")
    lines=[(n.name in ("h2","h3"),n.get_text(" ",strip=True)) for n in box.find_all(["h2","h3","p"])]
    usable=[(k,t) for k,t in lines if t and t!="Transcript"]
    assert sum(k for k,_ in usable)>10 and usable[0]==(True,"Michele Bullock")
    return usable


def render(lines,date):
    # All changes are one-byte substitutions at line joins.
    seams=[i for i in range(len(lines)-1) if lines[i][0] or lines[i+1][0]]
    prose=[i for i in range(len(lines)-1) if not(lines[i][0] or lines[i+1][0])]
    seen=min(len(seams),len(prose))
    order=lambda i:hashlib.sha256(f"seam-0923/{date}/{i}".encode()).hexdigest()
    choose={"raw":set(),"flat":set(range(len(lines)-1)),
            "speaker_seams":set(sorted(seams,key=order)[:seen]),"prose_seams":set(sorted(prose,key=order)[:seen])}
    out={}
    for name,edited in choose.items():
        out[name]="".join(t+(" " if i in edited else "\n") for i,(_,t) in enumerate(lines[:-1]))+lines[-1][1]
    assert all(len(v)==len(out["raw"]) and len(v.encode())==len(out["raw"].encode()) for v in out.values())
    return out,{k:len(v) for k,v in choose.items()},len(seams),len(prose)


def token_map(text, encoding, speech):
    result={}
    duplicates=set()
    for pos,(token,(a,b)) in enumerate(zip(encoding.ids,encoding.offsets)):
        body=text[a:b]
        first=a+len(body)-len(body.lstrip())
        last=a+len(body.rstrip())
        if last<=first or not speech[first:last].all() or not any(c.isalnum() for c in text[first:last]):
            continue
        key=(first,last,token)
        if key in result:
            duplicates.add(key)
        result[key]=pos
    for k in duplicates:
        del result[k]
    return result


def audit_bank(tokens,positions):
    queries=np.unique(np.concatenate([positions-1,positions]))
    a=inventories(tokens,queries)
    legacy=candidates(tokens,queries)
    for i,z in enumerate(legacy):
        np.testing.assert_array_equal(z,a["original"][...,i])
        np.testing.assert_array_equal(z,a["more24"][:,:12,i])
    values=a["more24"]
    mask=values[...,3]>0
    old=queries[:,None]-values[...,2]
    assert np.all(old[mask]+1<np.broadcast_to(queries[:,None],mask.shape)[mask])
    np.testing.assert_array_equal(tokens[old[mask]],values[...,0][mask])
    np.testing.assert_array_equal(tokens[old[mask]+1],values[...,1][mask])
    rows=np.random.default_rng(872965).choice(len(queries),min(6,len(queries)),replace=False)
    for j in rows:
        mutated=tokens.copy()
        mutated[queries[j]:]=(mutated[queries[j]:]+31)%50257
        probe=inventories(mutated,queries[j:j+1])
        np.testing.assert_array_equal(probe["more24"][0],values[j])
    take=np.stack((np.searchsorted(queries,positions-1),np.searchsorted(queries,positions)),axis=-1)
    return values[take],len(rows)


def bake(path,date,tok,neo,old_windows):
    lines=read_lines(path)
    assert lines and len(lines)>50
    text,changes,n_speaker,n_prose=render(lines,date)
    if date.startswith("2025-"):
        assert text["raw"]==transcript(path)
    speech=np.zeros(len(text["raw"]),dtype=bool)
    offset=0
    for h,t in lines:
        speech[offset:offset+len(t)]=not h
        offset+=len(t)+1
    enc={k:tok.encode(v,add_special_tokens=False) for k,v in text.items()}
    ids={k:np.asarray(v.ids,np.int32) for k,v in enc.items()}
    for k,v in text.items():
        np.testing.assert_array_equal(ids[k],neo.encode(v,add_special_tokens=False).ids)
    # Replay the same 24-window sampling design and avoid exact earlier fresh overlaps.
    raw=ids["raw"]
    eligible_starts=np.arange(0,len(raw)-128,64)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(date.encode()).digest()[:8],"big"))
    if len(eligible_starts)>24:
        eligible_starts=np.sort(rng.choice(eligible_starts,24,replace=False))
    fresh=date.startswith("2026-")
    blocked=[s for s in eligible_starts if fresh and digest(raw[s:s+129]) in old_windows]
    starts=np.asarray([s for s in eligible_starts if s not in set(blocked)])
    sampled=set((starts[:,None]+np.arange(65,129)).ravel())
    m={k:token_map(text[k],enc[k],speech) for k in FORMATS}
    selected=[x for x,v in sorted(m["raw"].items(),key=lambda q:q[1])
              if v in sampled and all(x in m[k] and m[k][x]>=WIDTH for k in FORMATS)]
    assert selected, date
    targets=np.asarray([x[2] for x in selected])
    counts={}
    tensors={}
    for k in FORMATS:
        f=ids[k]
        t=np.asarray([m[k][s] for s in selected])
        assert np.all(np.diff(t)>0)
        np.testing.assert_array_equal(f[t],targets)
        observed=f[t-1]
        bank,n_checks=audit_bank(f,t)
        capture=f[t[:,None]+np.arange(-WIDTH,0)]
        np.testing.assert_array_equal(capture[:,-1],observed)
        tensors[f"{k}_x"]=capture.astype(np.uint16)
        tensors[f"{k}_bank"]=bank.astype(np.uint16)
        counts[k]={"stream_tokens":len(f),"causal_replays":n_checks,"changes":changes[k],
                   "records":int((bank[...,3]>0).sum())}
    return {**tensors,"target":targets.astype(np.uint16)},dict(
        targets=len(selected),raw_sampled_targets=len(sampled),seam_counts=[n_speaker,n_prose],
        excluded_exact_windows=len(blocked),formats=counts),raw


def main(base,previous,port,work):
    f=work/"LOCK.json"
    lock=json.loads(f.read_text())
    assert lock["prepare"]==sha(Path(__file__)) and lock["protocol"]==sha(work/"PROTOCOL.md")
    assert lock["roster"]==sha(work/"roster.json") and lock["previous"]==sha(previous/"source-receipt.json")
    tokpath=base/"subword-occurrence-write/model/tokenizer.json"
    assert sha(tokpath)==lock["tokenizer"]
    token=Tokenizer.from_file(str(tokpath))
    neo=Tokenizer(BPE.from_file(str(port/"gpt-neo/vocab.json"),str(port/"gpt-neo/merges.txt")))
    neo.pre_tokenizer=ByteLevel(add_prefix_space=False)
    neo.add_special_tokens(["<|endoftext|>"])
    raw=work/"raw"
    prior=json.loads((previous/"source-receipt.json").read_text())["domains"]["rba"]["raw"]
    roster=json.loads((work/"roster.json").read_text())
    report={"lock":sha(f),"domains":{}}
    seen=set()
    for d in sorted(roster):
        path=raw/f"{d}.html"
        if d.startswith("2025-"):
            assert sha(path)==prior[path.name]
        tensors,metrics,ids=bake(path,d,token,neo,seen)
        seen.update(window_digests({d:ids}))
        dest=work/f"pairs-{d}.npz"
        np.savez_compressed(dest,**tensors)
        report["domains"][d]={**metrics,"sha256":sha(dest),"raw_sha256":sha(path)}
    (work/"source-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("port",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    main(a.base,a.previous,a.port,a.work)
