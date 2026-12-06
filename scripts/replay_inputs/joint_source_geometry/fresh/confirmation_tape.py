"""Audit every held local suffix against every offset in the fitted tape."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from native_tape import SPAN,TARGETS,block_keys,save,sha,write


def scan(work,original,strong,signed,verifier,utility,out,exe):
    manifest=json.loads((work/"clean-receipt.json").read_text())
    orig=json.loads((original/"receipt.json").read_text())
    earlier=(original.parent/"transfer",strong/"source",signed/"source",verifier/"source",utility)
    known=set()
    known_authors=set()
    for root in earlier:
        documents=json.loads((root/"clean-receipt.json").read_text())["documents"]
        known.update(documents)
        known_authors.update(x["metadata"][0].casefold() for key,x in documents.items()
                             if key.startswith("book-"))
        audit=root/"title-audit.json"
        if audit.exists():
            known_authors.update(x["Author"].strip().casefold()
                                 for x in json.loads(audit.read_text()).values()
                                 if isinstance(x,dict) and "Author" in x)
    assert known.isdisjoint(manifest["documents"])
    assert known_authors.isdisjoint(x["author"].casefold() for x in manifest["documents"].values()
                                    if x["kind"]=="book")
    groups={}
    idx={}
    queries=set()
    for i,(ident,meta) in enumerate(sorted(manifest["documents"].items())):
        body=work/"clean"/f"{ident}.txt"
        assert sha(body)==meta["body_sha256"]
        raw=body.read_bytes()
        choices=np.arange(SPAN,len(raw)-TARGETS+1,128)
        rng=np.random.default_rng(914837+i)
        positions=rng.permutation(choices)[:min(192,len(choices))]
        pool=[raw[t-SPAN:t+TARGETS] for t in positions]
        queries.update(k for item in pool for k in block_keys(item))
        idx[i]=dict(document=ident,kind=meta["kind"])
        groups[i]=pool
    with tempfile.TemporaryDirectory(prefix="kam-long-overlap-") as td:
        temp=Path(td)
        a,b,c=[temp/v for v in ("queries","train","shared")]
        a.write_bytes(b"".join(sorted(queries)))
        previous=original.parent/"transfer"/"tape"
        prior=json.loads((previous/"receipt.json").read_text())
        assert prior["original"]==sha(original/"receipt.json")
        assert set(manifest["documents"]).isdisjoint(k["document"] for k in prior["ids"].values())
        old=[(original/f"{role}.npz", orig["roles"][role]["sha256"])
             for role in ("train","validation","test")]
        old.extend((previous/f"{role}.npz", prior["roles"][role]["sha256"]) for role in ("book","crec"))
        for older,roles in ((strong/"held_tape",("book","crec")),(signed/"tape",("wiki","crec")),(verifier/"new_tape",("book","crec")),(utility/"tape",("book","fr"))):
            prior_tape=json.loads((older/"receipt.json").read_text())
            assert prior_tape["original"]==sha(original/"receipt.json")
            old.extend((older/f"{role}.npz",prior_tape["roles"][role]["sha256"]) for role in roles)
        with b.open("wb") as output:
            for tape,digest in old:
                assert sha(tape)==digest
                with np.load(tape,allow_pickle=False) as inp:
                    inp["raw"].tofile(output)
        output=subprocess.run([exe,a,b,c],text=True,check=True,capture_output=True)
        checks,total,shared=map(int,output.stdout.split())
        raw=c.read_bytes()
        assert len(raw)==shared*128 and total==len(queries)
        reserved={raw[i:i+128] for i in range(0,len(raw),128)}
        assert reserved<=queries
    per_kind={"fr":[],"book":[]}
    accepted=0
    for g,pool in groups.items():
        kept=[]
        for item in pool:
            keys=block_keys(item)
            if reserved.isdisjoint(keys):
                reserved.update(keys)
                kept.append((g,item))
            if len(kept)==128:
                break
        assert len(kept)>=96, idx[g]
        per_kind[idx[g]["kind"]].extend(kept)
        idx[g]["examples"]=len(kept)
        accepted+=len(kept)
    out.mkdir(mode=0o700,exist_ok=False)
    roles={r:save(out,r,rows) for r,rows in per_kind.items()}
    assert sum(a["examples"] for a in roles.values())==accepted
    assert all(a["articles"]>=6 for a in roles.values())
    write(out/"receipt.json",dict(roles=roles,original=sha(original/"receipt.json"),ids=idx,
                                  sources=sha(work/"clean-receipt.json"),older_offsets_checked=checks,
                                  candidate_suffixes=total,exact_older_overlap=shared))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("strong",type=Path)
    p.add_argument("signed",type=Path)
    p.add_argument("verifier",type=Path)
    p.add_argument("utility",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("scanner",type=Path)
    a=p.parse_args()
    scan(a.root,a.original,a.strong,a.signed,a.verifier,a.utility,a.out,a.scanner.resolve())
