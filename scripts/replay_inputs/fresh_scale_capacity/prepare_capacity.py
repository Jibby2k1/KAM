"""Seal fresh texts, nested cache tapes and jointly scored causal landmarks."""
import argparse
import json
from pathlib import Path

from bs4 import BeautifulSoup
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from coverage import FIELDS, candidate_tapes
from materialize import book, digest, pack, window_digests
from prepare import tokenize
from prepare_fresh import PREVIOUS, definition
from prepare_held import MONTHS, minutes
from prepare_states import layout
from prepare_transfer import new_docs
from probe import sha, sources

PANELS=("rba","adams","twain","jacobs")
BOOKS={"adams":r"(?m)^CHAPTER I\s*$","twain":r"(?m)^CHAPTER I\.\s*$","jacobs":r"(?m)^\s+I\. Childhood\s*$"}


def transcript(path):
    page=BeautifulSoup(path.read_bytes(),"html.parser")
    box,=page.select("div.page-transcript")
    header,=[node for node in box.find_all("h2") if node.get_text(" ",strip=True)=="Transcript"]
    assert header
    nodes=box.find_all(["h3","p"])
    texts=[node.get_text(" ",strip=True) for node in nodes]
    assert len(texts)>60 and len(box.find_all("h3"))>10 and texts[0]=="Michele Bullock"
    return "\n".join(s for s in texts if s)


def docs(raw,tok,roster,panel):
    if panel=="rba":
        return {date:tokenize(tok,transcript(raw/f"{date}.html")) for date in sorted(roster["transcripts"])}
    return book(raw/f"{panel}.txt",BOOKS[panel],tok)


def exclusions(base,context,regime,tok):
    common=base/"common-pretrained-identity"
    opened=json.loads((common/"held-source.json").read_text())
    seen=set()
    receipts={}
    for name in ("openstax-source","openstax-switch"):
        path=base/f"{name}/documents.json"
        receipts[name]=sha(path)
        roles=json.loads(path.read_text())
        tokens={f"{role}/{k}":tokenize(tok,v) for role,chapters in roles.items()
                if isinstance(chapters,dict) for k,v in chapters.items() if isinstance(v,str)}
        seen.update(window_digests(tokens))
    for panel in ("england","vanloon","washington"):
        seen.update(window_digests(sources(base,panel,tok,opened)))
    old=base/"contrastive-adaptation"
    manifest=json.loads((old/"held-source.json").read_text())
    for month in MONTHS:
        f=old/f"raw/{month}.html"
        assert sha(f)==manifest["domains"]["england"]["raw"][month]["sha256"]
        seen.update(window_digests({month:tokenize(tok,minutes(f))}))
    earlier=context/"fresh"
    ledger=json.loads((earlier/"landmark-receipt.json").read_text())
    for panel in ("minutes2023","darwin","mill"):
        assert all(sha(earlier/"raw"/f)==h for f,h in ledger["domains"][panel]["raw"].items())
        seen.update(window_digests(definition(earlier/"raw",tok,panel)))
    last=regime/"transfer"
    ledger=json.loads((last/"landmark-receipt.json").read_text())
    roster=json.loads((last/"roster.json").read_text())
    for panel in ("ecb","dubois","keller"):
        assert all(sha(last/"raw"/f)==h for f,h in ledger["domains"][panel]["raw"].items())
        seen.update(window_digests(new_docs(last/"raw",tok,roster,panel)))
    for name in PREVIOUS:
        folder=base/name
        path=folder/("held-source.json" if name in ("retained-joint","common-pretrained-identity","contrastive-adaptation")
                     else "source-receipt.json")
        receipts[name]=sha(path)
        old=json.loads(path.read_text())
        for role,bits in (old.get("domains") or old["sources"]).items():
            tape=folder/f"{role}.npz"
            assert sha(tape)==bits["sha256"]
            with np.load(tape) as f:
                seen.update(digest(w.astype(np.int32,copy=False)) for w in f["windows"])
    return seen,receipts


def prepare(base,context,regime,port,work):
    lock=json.loads((work/"LOCK.json").read_text())
    files=(("protocol",work/"PROTOCOL.md"),("roster",work/"roster.json"),("prepare",Path(__file__)),
           ("prior_source",regime/"transfer/landmark-receipt.json"),("scale",port/"rescale-audit.json"))
    assert all(lock[k]==sha(p) for k,p in files)
    model=port/"gpt-neo"
    parity=json.loads((port/"tokenizer-parity.json").read_text())
    assert all(sha(model/k)==parity["sha256"][k] for k in ("vocab.json","merges.txt"))
    tokenfile=base/"subword-occurrence-write/model/tokenizer.json"
    assert sha(tokenfile)==parity["original_tokenizer"]
    tok=Tokenizer.from_file(str(tokenfile))
    neo=Tokenizer(BPE.from_file(str(model/"vocab.json"),str(model/"merges.txt")))
    neo.pre_tokenizer=ByteLevel(add_prefix_space=False)
    neo.add_special_tokens(["<|endoftext|>"])
    raw=work/"raw"
    roster=json.loads((work/"roster.json").read_text())
    seen,prior=exclusions(base,context,regime,tok)
    manifest={"domains":{},"lock":sha(work/"LOCK.json"),"prior":prior}
    for panel in PANELS:
        t=docs(raw,tok,roster,panel)
        n=docs(raw,neo,roster,panel)
        assert t.keys()==n.keys()
        for g in t:
            np.testing.assert_array_equal(t[g],n[g])
        meta=pack(work,panel,t,24 if panel=="rba" else 8,seen)
        seen.update(window_digests(t))
        original=work/f"{panel}.npz"
        with np.load(original) as f:
            a=dict(f)
        banks,probes=candidate_tapes(a,t)
        wide={**a,**{key:banks["more24"][...,i].astype(a[key].dtype) for i,key in enumerate(FIELDS)}}
        assert all(np.array_equal(wide[k][...,:12],a[k]) for k in FIELDS)
        out=work/f"wide-{panel}.npz"
        np.savez_compressed(out,**wide)
        lm=layout(wide,t)
        capture=work/f"landmarks-{panel}.npz"
        np.savez_compressed(capture,**{k:lm[k] for k in ("window","query","keys","candidate","row","step")})
        names=[f"{d}.html" for d in sorted(roster["transcripts"])] if panel=="rba" else [f"{panel}.txt"]
        manifest["domains"][panel]={**meta,"wide":sha(out),"landmarks":sha(capture),
                                   "full_tokens":sum(map(len,t.values())),"bank_replays":probes,
                                   "wide_records":int((wide["depth"]>0).sum()),"ambiguous_24":len(lm["row"]),
                                   "raw":{n:sha(raw/n) for n in names}}
    (work/"source-receipt.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("context",type=Path)
    p.add_argument("regime",type=Path)
    p.add_argument("port",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    prepare(a.base,a.context,a.regime,a.port,a.work)
