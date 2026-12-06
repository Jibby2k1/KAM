"""Attribute the fixed capacity gain to speaker labels, transcript prose and separators."""
import argparse
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer

from prepare_capacity import transcript
from probe import numpy_data, sha
from score_capacity import capacity_bounds, distribution


def labels(path,tok):
    page=BeautifulSoup(path.read_bytes(),"html.parser")
    box,=page.select("div.page-transcript")
    raw=[(n.name,n.get_text(" ",strip=True)) for n in box.find_all(["h3","p"])]
    raw=[(k,t) for k,t in raw if t]
    text="\n".join(t for _,t in raw)
    assert text==transcript(path)
    chars=np.zeros(len(text),dtype=np.int8)
    offset=0
    for k,t in raw:
        chars[offset:offset+len(t)]=[0 if c.isspace() else (1 if k=="h3" else 2) for c in t]
        offset+=len(t)+1
    assert offset==len(text)+1
    a=tok.encode(text,add_special_tokens=False)
    roles=np.array([max(chars[s:e],default=0) for s,e in a.offsets],dtype=np.int8)
    return np.asarray(a.ids,np.int32),roles


def audit(base,path):
    model=base/"subword-occurrence-write/model/tokenizer.json"
    tok=Tokenizer.from_file(str(model))
    receipt=path/"source-receipt.json"
    m=json.loads(receipt.read_text())["domains"]["rba"]
    narrow=numpy_data(path/"rba.npz",m["sha256"])
    wide=numpy_data(path/"wide-rba.npz",m["wide"])
    out=path/"results.json"
    run=json.loads(out.read_text())
    assert run["source_receipt"]==sha(receipt)
    role=np.empty(narrow["windows"][:,65:].shape,dtype=np.int8)
    for name in sorted(set(narrow["groups"])):
        raw=path/f"raw/{name}.html"
        assert sha(raw)==m["raw"][f"{name}.html"]
        seq,labels_=labels(raw,tok)
        lookup={seq[j:j+129].astype(np.uint16).tobytes():j for j in range(0,len(seq)-128,64)}
        ix=np.flatnonzero(narrow["groups"]==name)
        idx=np.array([lookup[w.astype(np.uint16).tobytes()] for w in narrow["windows"][ix]])
        windows=idx[:,None]+np.arange(65,129)
        np.testing.assert_array_equal(seq[windows],narrow["windows"][ix,65:])
        role[ix]=labels_[windows]
    results={}
    for model in ("distil","neo"):
        rec=path/f"{model}-rba.json"
        assert sha(rec)==run["captures"][model]["rba"]
        capture=json.loads(rec.read_text())
        x=numpy_data(path/f"{model}-rba.npz",capture["arrays"])
        local=np.exp(x["logp"].astype(np.float64))
        n=distribution(narrow,local)
        w=distribution(wide,local)
        new=(1-n["gate"])*w["fresh"]+n["gate"]*n["hard"]
        diff=np.log(new/n["fixed"])
        by={}
        for i,tag in enumerate(("separator","speaker_label","speech_body")):
            d={}
            for g in sorted(set(narrow["groups"])):
                valid=(narrow["groups"]==g)[:,None]&(role==i)
                d[g]=[int(valid.sum()),float(diff[valid].sum())]
            e=capacity_bounds([{"x":d}],"x")
            e["gain_contribution_all_targets"]=float(diff[role==i].sum()/role.size)
            by[tag]=e
        np.testing.assert_allclose(sum(c["gain_contribution_all_targets"] for c in by.values()),
                                   run["capacity"][model]["transcripts"]["24_12"]["gain"],atol=1e-14,rtol=0)
        results[model]=by
    return dict(results=sha(out),scope="descriptive decomposition of frozen transcript scores",strata=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("work",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    a.out.write_text(json.dumps(audit(a.base,a.work),indent=2,sort_keys=True)+"\n")
