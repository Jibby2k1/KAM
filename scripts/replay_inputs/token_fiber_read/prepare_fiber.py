"""Qualify new subject families and generate the locked causal 24-record tape."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from materialize import window_digests
from prepare_capacity import exclusions
from prepare_pairs import audit_bank, read_lines
from prepare_width import book, collapse, exact_overlap, fed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True)+"\n")


def new_fed(path):
    pages = [page.extract_text() for page in PdfReader(path).pages]
    bodies = []
    for i, page in enumerate(pages, 1):
        header = re.search(rf"(?m)^Page {i} of {len(pages)}\s*$", page)
        assert header and (i == len(pages) or len(page) > 300), path
        bodies.append(page[header.end():])
    front = re.search(r"CHAI\s*R\s*(?:POWELL|MAN\s+WARSH)\.", bodies[0])
    assert front, path
    bodies[0] = bodies[0][front.start():]
    bodies[0] = re.sub(r"CHAI\s+RMAN", "CHAIRMAN", bodies[0], count=1)
    return collapse(" ".join(bodies))


def historical_text(width):
    rba = width.parent
    original = json.loads((width/"held-roster.json").read_text())
    replacement = width/"replacement"
    added = json.loads((replacement/"held-roster.json").read_text())
    previous = json.loads((width/"sources.json").read_text())["domains"]
    for key,row in previous.items():
        if key.startswith("rba-"):
            path = rba/"raw"/(key.removeprefix("rba-")+".html")
            assert sha(path)==row["source"]
            yield key, collapse(" ".join(t for _,t in read_lines(path)))
        elif key.startswith("old-"):
            path = rba.parent/"raw"/(key.removeprefix("old-")+".txt")
            assert sha(path)==row["source"]
            yield key, book(path)
        else:
            path = width/"raw"/original[key]["file"]
            assert sha(path)==row["source"]
            yield key, (fed(path) if row["genre"]=="press" else book(path))
    for key,row in added.items():
        path = replacement/"raw"/row["file"]
        reg = json.loads((replacement/"sources.json").read_text())["domains"]
        assert sha(path)==reg[key]["source"]
        yield key, book(path)


def run(base, width, work):
    prior=width.parent.parent
    port=prior.parent
    regime=port.parent
    context=regime.parent
    tok_file=base/"subword-occurrence-write/model/tokenizer.json"
    tok=Tokenizer.from_file(str(tok_file))
    other=Tokenizer(BPE.from_file(str(port/"gpt-neo/vocab.json"),str(port/"gpt-neo/merges.txt")))
    other.pre_tokenizer=ByteLevel(add_prefix_space=False)
    other.add_special_tokens(["<|endoftext|>"])
    ids=lambda text:np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype=np.int32)
    old, historical_receipts = exclusions(base,context,regime,tok)
    inherited={k:ids(t) for k,t in historical_text(width)}
    old.update(window_digests(inherited))
    all_rows=json.loads((work/"held-roster.json").read_text())
    ready={}
    rejected={}
    by_role={"press":0,"books":0}
    for key,row in sorted(all_rows.items()):
        raw=work/"raw"/row["file"]
        text=new_fed(raw) if row["style"]=="fed" else book(raw)
        tokens=ids(text)
        np.testing.assert_array_equal(tokens,other.encode(text,add_special_tokens=False).ids)
        hist=window_digests({key:tokens})
        matches=len(hist&old)
        basic=dict(source=sha(raw),tokens=len(tokens),windows=len(hist),overlap=matches,
                   role="held",genre=row["genre"],url=row["url"])
        if matches:
            rejected[key]=basic
            continue
        seed = int.from_bytes(hashlib.sha256(f"fiber-dec05/{key}".encode()).digest()[:8],"big")
        start=1024 if row["genre"]=="books" else 128
        t=np.sort(np.random.default_rng(seed).choice(np.arange(start,len(tokens)),1536,replace=False))
        ctx=tokens[t[:,None]+np.arange(-128,0)]
        matches128=exact_overlap([x.astype(np.uint16) for x in inherited.values()],
                                {x.astype(np.uint16).tobytes() for x in ctx})
        if matches128:
            rejected[key]={**basic,"overlap128":len(matches128)}
            continue
        bank,checks=audit_bank(tokens,t)
        path=work/f"tape-{key}.npz"
        np.savez_compressed(path,x=ctx.astype(np.uint16),bank=bank.astype(np.uint16),y=tokens[t].astype(np.uint16))
        ready[key]={**basic,"sha256":sha(path),"targets":len(t),"causal_checks":checks,"overlap128":0}
        by_role[row["genre"]]+=1
        print(key,len(tokens),len(t),flush=True)
    assert all(count>=5 for count in by_role.values()), (by_role,rejected)
    write(work/"sources.json",dict(domains=ready,rejected=rejected,counts=by_role,
                                  inherited_domains=sorted(inherited),historical=historical_receipts,
                                  prior_width=sha(width/"HOLDOUT_SEAL.json"),tokenizer=sha(tok_file)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("base","width","work"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.base,a.width,a.work)
