"""Create causal next-byte tapes from hash-pinned federal court PDFs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from pypdf import PdfReader

from cache_tape import prepare,WIDTH
from fit import get,prior
from fresh_tape import hashes
from transfer import SOURCES,chapters,normalize
from capture import select

HEADER=re.compile(r"^(?:Page Proof Pending Publication|Cite as: .*|\d+\s+[A-Z0-9 &,.'’\-]+ v\. [A-Z0-9 &,.'’\-]+|OCTOBER TERM, 20\d\d(?: \d+)?|\d+)$")
SECTION=re.compile(r"^(?:Syllabus|Opinion of the Court|Per Curiam|Statement of .+)$")


def text_from_pdf(path):
    pages=PdfReader(path).pages
    text=[]
    skipped=0
    for i, page in enumerate(pages):
        raw=page.extract_text()
        if i==0 and re.match(r"^\s*PRELIMINARY PRINT",raw):
            skipped+=1
            continue
        paras=[]
        buf=[]
        for line in raw.splitlines():
            line=" ".join(line.split())
            if not line:
                if buf:
                    paras.append(" ".join(buf))
                    buf=[]
                continue
            if HEADER.fullmatch(line) or SECTION.fullmatch(line):
                continue
            if buf and re.search(r"[A-Za-z]-$",buf[-1]) and re.match(r"^[a-z]",line):
                buf[-1]=buf[-1][:-1]+line
            else:
                buf.append(line)
        if buf:
            paras.append(" ".join(buf))
        text.extend(p for p in paras if p)
    if len(" ".join(text).encode())<256:
        raise ValueError(f"empty or unusable PDF {path}")
    return text,len(pages),skipped


def gather_prior(old,switch,gutenberg):
    previous=set()
    for path in (old/"documents.json",switch/"documents.json"):
        for source in json.loads(path.read_text()).values():
            for text in source.values():
                previous.update(normalize(p) for p in text.splitlines())
    for _,(number,count,pattern,stop,_sha) in SOURCES.items():
        raw=(gutenberg/f"{number}.txt").read_text(encoding="utf-8-sig")
        for _,paras in chapters(raw,count,pattern,stop):
            previous.update(normalize(p) for p in paras)
    windows=set()
    for root,names in ((old,("train","dev","test_government","test_history")),
                       (switch,("economics","philosophy","writing")),(gutenberg,tuple(SOURCES))):
        for name in names:
            windows.update(hashes(get(root,name)["windows"]))
    return previous,windows


def build(root,old,switch,gutenberg):
    raw=root/"raw"
    cohort=select(raw)
    locked=json.loads((raw/"selection.json").read_text())
    if cohort!=locked:
        raise ValueError("official PDF cohort differs from selection")
    old_paragraphs,seen_windows=gather_prior(old,switch,gutenberg)
    by_term={}
    counts=Counter()
    pdf_hashes=set()
    for term, subset in locked["subsets"].items():
        by_term[term]={}
        for row in subset:
            name=row["name"]
            path=raw/f"{name}.pdf"
            digest=prior.stamp(path)
            if digest in pdf_hashes:
                raise ValueError("identical PDFs in the held cohort")
            pdf_hashes.add(digest)
            paras,pages,skipped=text_from_pdf(path)
            counts.update(normalize(p) for p in paras)
            by_term[term][name]=(paras,{**row,"pdf_sha256":digest,"pages":pages,"cover_pages_removed":skipped})
    out={"index_hashes":cohort["index_hashes"],"extractor":"pypdf 6.4.2 plain","terms":{}}
    for term,docs in by_term.items():
        clean={}
        cases=[]
        for name,(paras,meta) in docs.items():
            keep=[p for p in paras if normalize(p) not in old_paragraphs and counts[normalize(p)]==1]
            clean[name]="\n".join(keep)
            cases.append({**meta,"excluded_paragraphs":len(paras)-len(keep),
                          "clean_bytes":len(clean[name].encode()),
                          "clean_sha256":hashlib.sha256(clean[name].encode()).hexdigest()})
        tape,checks=prepare(clean,term)
        keep=[]
        for row in tape["windows"]:
            digest=hashlib.sha256(row.tobytes()).hexdigest()
            keep.append(digest not in seen_windows)
            seen_windows.add(digest)
        keep=np.array(keep)
        pack={k:v[keep] if k in ("windows","chapter") else v[keep.repeat(WIDTH)] for k,v in tape.items()}
        if len(set(pack["chapter"]))!=len(cases):
            raise ValueError("a selected PDF has no clean windows after auditable exclusions")
        path=root/f"{term}.npz"
        np.savez_compressed(path,**pack)
        out["terms"][term]={"case_count":len(cases),"cases":cases,"excluded_windows":int((~keep).sum()),
                            "bytes":int(keep.sum()*WIDTH),"causality_fixtures":checks,"tape_sha256":prior.stamp(path)}
    prior.write(root/"source-receipt.json",out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","switch","gutenberg"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    build(a.root,a.old,a.switch,a.gutenberg)
