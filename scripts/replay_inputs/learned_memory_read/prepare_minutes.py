"""Extract official meeting prose and create hash-locked causal cache tapes."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np

from cache_tape import prepare, WIDTH
from fit import get, prior
from fresh_tape import hashes
from prepare_opinions import gather_prior, text_from_pdf
from transfer import normalize

YEARS=("2018","2019")
SITE="https://www.federalreserve.gov/monetarypolicy/"


def headings(raw,year):
    html=(raw/f"index-{year}.html").read_text()
    selected=sorted(set(re.findall(rf"fomcminutes{year}\d{{4}}\.htm",html)))
    if len(selected)!=8:
        raise ValueError(f"unexpected number of official meeting minutes in {year}")
    return selected


def read(path):
    doc=BeautifulSoup(path.read_bytes(),"html.parser")
    body=doc.find(id="article")
    if body is None or "Minutes of the Federal Open Market Committee" not in body.get_text(" ",strip=True):
        raise ValueError(f"missing minutes article: {path.name}")
    for node in body.select("script, style, sup"):
        node.decompose()
    return [" ".join(p.get_text(" ",strip=True).split()) for p in body.find_all("p") if p.get_text(strip=True)]


def build(root,old,new,gutenberg,court):
    prior_paragraphs,seen_windows=gather_prior(old,new,gutenberg)
    court_raw=court/"raw"
    for pdf in sorted(court_raw.glob("term*.pdf")):
        text,_,_=text_from_pdf(pdf)
        prior_paragraphs.update(normalize(p) for p in text)
    for term in ("term23","term24"):
        seen_windows.update(hashes(get(court,term)["windows"]))
    raw=root/"raw"
    cohorts={y:headings(raw,y) for y in YEARS}
    if raw.joinpath("selection.txt").read_text().splitlines()!=sorted(sum(cohorts.values(),[])):
        raise ValueError("held source differs from the locked index list")
    docs={n:read(raw/n) for names in cohorts.values() for n in names}
    repeats=Counter(normalize(p) for d in docs.values() for p in d)
    out={"years":{}}
    for year,names in cohorts.items():
        clean={}
        cases=[]
        for n in names:
            retained=[p for p in docs[n] if repeats[normalize(p)]==1 and normalize(p) not in prior_paragraphs]
            name=n.removeprefix("fomcminutes").removesuffix(".htm")
            clean[name]="\n".join(retained)
            cases.append({"id":name,"url":SITE+n, "raw_sha256":prior.stamp(raw/n),
                          "paragraphs":len(retained),"excluded_paragraphs":len(docs[n])-len(retained),
                          "clean_sha256":hashlib.sha256(clean[name].encode()).hexdigest()})
        tape,refs=prepare(clean,year)
        valid=[]
        for i in tape["windows"]:
            digest=hashlib.sha256(i.tobytes()).hexdigest()
            valid.append(digest not in seen_windows)
            seen_windows.add(digest)
        valid=np.asarray(valid)
        pack={k:v[valid] if k in ("windows","chapter") else v[valid.repeat(WIDTH)] for k,v in tape.items()}
        if len(set(pack["chapter"]))!=len(cases):
            raise ValueError("meeting disappeared during deduplication")
        path=root/f"{year}.npz"
        np.savez_compressed(path,**pack)
        out["years"][year]={"index_url":SITE+f"fomchistorical{year}.htm",
                           "index_sha256":prior.stamp(raw/f"index-{year}.html"),
                           "meetings":cases,"bytes":int(valid.sum()*WIDTH),
                           "causal_reference_checks":refs,"excluded_windows":int((~valid).sum()),
                           "tape_sha256":prior.stamp(path)}
    prior.write(root/"source-receipt.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","new","gutenberg","court"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.root,a.old,a.new,a.gutenberg,a.court)
