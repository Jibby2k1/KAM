"""Build source-separated natural transfer tapes with no model execution."""
import argparse
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer

from materialize import book, digest, pack, window_digests
from prepare import tokenize
from prepare_dose import ARMS, shortened
from prepare_states import layout as landmarks
from prepare_fresh import PREVIOUS, definition as older_source
from prepare_held import MONTHS, minutes
from probe import PANELS, sha, sources

DOMAINS=("ecb","dubois","keller")
BOOKS={"dubois":r"(?m)^Of Our Spiritual Strivings\s*$","keller":r"(?m)^CHAPTER I\s*$"}


def ecb(path):
    page=BeautifulSoup(path.read_bytes(),"html.parser")
    main=page.find("main")
    tags=main.find_all(("h2","h3","h4","p"))
    text=[" ".join(x.get_text(" ",strip=True).split()) for x in tags]
    a,=[i for i,x in enumerate(text) if x.startswith("1. Review of financial")]
    b,=[i for i,x in enumerate(text) if x.startswith(("Meeting of the ECB’s Governing Council",
                                                       "Meeting of the ECB's Governing Council"))]
    assert b-a>40 and any("Monetary policy decisions and communication" in t for t in text[a:b])
    return "\n".join(t for t in text[a:b] if t)


def new_docs(raw, tok, names, panel):
    if panel=="ecb":
        return {k:tokenize(tok,ecb(raw/f"{k}.html")) for k in sorted(names["ecb"])}
    return book(raw/f"{panel}.txt",BOOKS[panel],tok)


def cosine_modes(a):
    query=a["window"][a["query"]]
    key=a["window"][a["keys"]]
    parts=(query,key,shortened(query,6),shortened(key,6))
    tokens,reindex=np.unique(np.concatenate(parts),axis=0,return_inverse=True)
    q,k,q6,k6=np.split(reindex,np.cumsum([len(x) for x in parts])[:-1])
    use={"key6":(q,k6),"query6":(q6,k),"both6":(q6,k6)}
    qid,kid=zip(*(use.get(arm,(q,k)) for arm in ARMS))
    return {"tokens":tokens,"q":np.stack(qid),"k":np.stack(kid),"mask":a["candidate"],
            "row":a["row"],"step":a["step"],"names":np.asarray(ARMS)}


def prepare(base, context, regime, out):
    lock=json.loads((out/"fit-lock.json").read_text())
    assert lock["protocol"]==sha(out/"PROTOCOL.md")
    assert lock["scoring_fit"]==sha(regime/"fit-lock.json") and lock["preparation"]==sha(Path(__file__))
    raw=out/"raw"
    names=json.loads((out/"roster.json").read_text())
    assert len(names["ecb"])==8 and sha(out/"roster.json")==lock["roster"]
    model=base/"subword-occurrence-write/model"
    assert sha(model/"tokenizer.json")==lock["tokenizer"]
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    before=base/"common-pretrained-identity"
    old=json.loads((before/"held-source.json").read_text())
    seen=set()
    for folder in ("openstax-source","openstax-switch"):
        data=json.loads((base/folder/"documents.json").read_text())
        docs={f"{label}/{k}":tokenize(tok,v) for label,chapter in data.items()
              if isinstance(chapter,dict) for k,v in chapter.items() if isinstance(v,str)}
        seen.update(window_digests(docs))
    for name in PANELS:
        seen.update(window_digests(sources(base,name,tok,old)))
    contrast=base/"contrastive-adaptation"
    contrast_receipt=json.loads((contrast/"held-source.json").read_text())
    for month in MONTHS:
        path=contrast/f"raw/{month}.html"
        assert sha(path)==contrast_receipt["domains"]["england"]["raw"][month]["sha256"]
        seen.update(window_digests({month:tokenize(tok,minutes(path))}))
    older=context/"fresh"
    older_rc=json.loads((older/"landmark-receipt.json").read_text())
    for role in ("minutes2023","darwin","mill"):
        assert all(sha(older/"raw"/f)==h for f,h in older_rc["domains"][role]["raw"].items())
        seen.update(window_digests(older_source(older/"raw",tok,role)))
    receipt={"domains":{},"protocol":lock["protocol"],"fit_lock":sha(out/"fit-lock.json"),"prior":{}}
    for name in PREVIOUS:
        folder=base/name
        f=folder/("held-source.json" if name in ("retained-joint","common-pretrained-identity","contrastive-adaptation")
                  else "source-receipt.json")
        receipt["prior"][name]=sha(f)
        prior=json.loads(f.read_text())
        for role,info in (prior.get("domains") or prior["sources"]).items():
            tape=folder/f"{role}.npz"
            assert sha(tape)==info["sha256"]
            with np.load(tape) as d:
                seen.update(digest(row.astype(np.int32,copy=False)) for row in d["windows"])
    capture_receipt={"domains":{},"protocol":lock["protocol"],"lock":sha(out/"LOCK.json")}
    for name in DOMAINS:
        docs=new_docs(raw,tok,names,name)
        entry=pack(out,name,docs,24 if name=="ecb" else 8,seen)
        seen.update(window_digests(docs))
        with np.load(out/f"{name}.npz") as tape:
            bundle=cosine_modes(landmarks(dict(tape),docs))
        # Unused slots are identical to the full reference and require no extra states.
        dest=out/f"input-{name}.npz"
        np.savez_compressed(dest,**bundle)
        raw_names=([f"{date}.html" for date in sorted(names["ecb"])] if name=="ecb" else [f"{name}.txt"])
        record={"input_sha256":entry["sha256"],"sha256":sha(dest)}
        capture_receipt["domains"][name]=record
        receipt["domains"][name]={**entry,**record,
            "compatible":int(bundle["mask"].sum()),"ambiguous":len(bundle["row"]),
            "raw":{f:sha(raw/f) for f in raw_names}}
    (out/"landmark-receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    (out/"input-receipt.json").write_text(json.dumps(capture_receipt,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("context",type=Path)
    cli.add_argument("regime",type=Path)
    cli.add_argument("work",type=Path)
    a=cli.parse_args()
    prepare(a.base,a.context,a.regime,a.work)
