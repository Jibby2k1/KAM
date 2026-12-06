"""Materialize the already registered source roles without running a model."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from materialize import book, digest, pack, window_digests
from prepare_held import MONTHS, minutes
from probe import PANELS, sha, sources
from prepare import tokenize
from prepare_states import layout

BOOKS={"darwin":("944",r"(?m)^CHAPTER I\.?\s+(?:\n\s*)?ST[.] JAGO"),
       "mill":("10378",r"(?m)^CHAPTER I\.?\s+(?:\n\s*)?CHILDHOOD")}
PREVIOUS=("subword-occurrence-write","subword-expert-cross","subword-span-filter","span-filter-modern",
          "retained-joint","retained-cross","gate-factorial","adaptive-backoff",
          "common-pretrained-identity","contrastive-adaptation")


def definition(raw, tok, name):
    if name=="minutes2023":
        return {month:tokenize(tok,minutes(raw/f"{month}.html")) for month in MONTHS}
    code, match=BOOKS[name]
    return book(raw/f"{code}.txt",match,tok)


def source_lock(parent, run):
    fit=json.loads((run/"fit-lock.json").read_text())
    assert fit["protocol"]==sha(run/"PROTOCOL.md")
    assert fit["preparation"]==sha(Path(__file__))
    model=parent/"subword-occurrence-write/model"
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    assert sha(model/"tokenizer.json")==fit["tokenizer"]
    previous=parent/"common-pretrained-identity"
    contrast=parent/"contrastive-adaptation"
    old_receipt=json.loads((previous/"held-source.json").read_text())
    old_open=parent/"openstax-source/documents.json"
    assert sha(old_open)==old_receipt["original_text_sha256"][0]
    data=json.loads(old_open.read_text())
    seen=window_digests({name:tokenize(tok,text) for name,text in data["train"].items()})
    for label in PANELS:
        seen.update(window_digests(sources(parent,label,tok,old_receipt)))
    for month in MONTHS:
        raw=contrast/f"raw/{month}.html"
        receipt=json.loads((contrast/"held-source.json").read_text())
        assert sha(raw)==receipt["domains"]["england"]["raw"][month]["sha256"]
        seen.update(window_digests({month:tokenize(tok,minutes(raw))}))
    receipts={}
    for name in PREVIOUS:
        folder=parent/name
        file=folder/("held-source.json" if name in ("retained-joint","common-pretrained-identity","contrastive-adaptation")
                     else "source-receipt.json")
        receipts[name]=sha(file)
        rec=json.loads(file.read_text())
        for label,data in (rec.get("domains") or rec["sources"]).items():
            path=folder/f"{label}.npz"
            assert sha(path)==data["sha256"]
            with np.load(path) as array:
                seen.update(digest(w.astype(np.int32,copy=False)) for w in array["windows"])
    result={"protocol":sha(run/"PROTOCOL.md"),"fit_lock":sha(run/"fit-lock.json"),
            "prepare_code":sha(Path(__file__)),"previous_sources":receipts,"domains":{}}
    raw=run/"raw"
    for name in ("minutes2023","darwin","mill"):
        docs=definition(raw,tok,name)
        meta=pack(run,name,docs,24 if name=="minutes2023" else 8,seen)
        seen.update(window_digests(docs))
        candidate_path=run/f"{name}.npz"
        with np.load(candidate_path) as stored:
            arrays=layout(dict(stored),docs)
        dest=run/f"landmarks-{name}.npz"
        np.savez_compressed(dest,**arrays)
        files=tuple(f"{m}.html" for m in MONTHS) if name=="minutes2023" else (f"{BOOKS[name][0]}.txt",)
        result["domains"][name]={**meta,"input_sha256":meta["sha256"],"sha256":sha(dest),
            "raw":{f:sha(raw/f) for f in files},"ambiguous":len(arrays["row"]),
            "unique_prefixes":len(arrays["window"]),"compatible_records":int(arrays["candidate"].sum()),
            "changed_sham_keys":int(arrays["replaced"].sum())}
    (run/"landmark-receipt.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior_root",type=Path)
    cli.add_argument("run",type=Path)
    a=cli.parse_args()
    source_lock(a.prior_root,a.run)
