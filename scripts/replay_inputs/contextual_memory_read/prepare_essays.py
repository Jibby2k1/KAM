"""Pin Yale essay bodies and prepare causal contextual reads without running models."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np

from cache_tape import prepare
from context_tape import augment
from fit import get, prior
from fresh_tape import hashes
from prepare_opinions import gather_prior, text_from_pdf
from prepare_minutes import read as read_minutes
from transfer import normalize

COHORT={"hamilton":(1,6,7,8,9,11,12,13),"madison":(10,14,37,39,41,42,43,44)}
URL="https://avalon.law.yale.edu/18th_century/"


def read_essay(path,author):
    html=path.read_text(encoding="utf-8-sig")
    start=re.search(r"<p>\s*To the People of the State of New York:\s*</p>",html,re.I)
    if start is None:
        raise ValueError(f"missing salutation: {path.name}")
    if re.search(rf"\b{author}\b",html[max(0,start.start()-1400):start.start()],re.I) is None:
        raise ValueError(f"unexpected attribution: {path.name}")
    paras=[]
    for fragment in re.findall(r"<p\b[^>]*>(.*?)</p>",html[start.end():],re.I|re.S):
        item=" ".join(BeautifulSoup(fragment,"html.parser").get_text(" ",strip=True).split())
        if item.upper().strip(". ")=="PUBLIUS":
            break
        if item:
            paras.append(item)
    if len(paras)<4:
        raise ValueError(f"too few essay paragraphs: {path.name}")
    return paras


def build(root,old,switch,gutenberg,court,minutes):
    prior_para,seen=gather_prior(old,switch,gutenberg)
    for pdf in sorted((court/"raw").glob("term*.pdf")):
        para,_,_=text_from_pdf(pdf)
        prior_para.update(normalize(p) for p in para)
    for month in sorted((minutes/"raw").glob("fomcminutes*.htm")):
        prior_para.update(normalize(p) for p in read_minutes(month))
    for folder,names in ((court,("term23","term24")),(minutes,("2018","2019"))):
        for name in names:
            seen.update(hashes(get(folder,name)["windows"]))
    sources={}
    global_paragraphs=Counter()
    for author,ids in COHORT.items():
        records={}
        for i in ids:
            name=f"fed{i:02}.asp"
            path=root/"raw"/name
            para=read_essay(path,author)
            global_paragraphs.update(normalize(p) for p in para)
            records[f"fed{i:02}"]=(para,{"url":URL+name,"raw_sha256":prior.stamp(path)})
        sources[author]=records
    receipt={}
    for author,records in sources.items():
        documents={}
        docs=[]
        for name,(para,info) in records.items():
            keep=[p for p in para if normalize(p) not in prior_para and global_paragraphs[normalize(p)]==1]
            documents[name]="\n".join(keep)
            docs.append({**info,"essay":name,"excluded_paragraphs":len(para)-len(keep),
                         "body_sha256":hashlib.sha256(documents[name].encode()).hexdigest()})
        native,fixtures=prepare(documents,author)
        keep=[]
        for w in native["windows"]:
            hash_=hashlib.sha256(w.tobytes()).hexdigest()
            keep.append(hash_ not in seen)
            seen.add(hash_)
        keep=np.asarray(keep)
        folded,record=augment(documents,native,keep)
        if len(set(folded["chapter"]))!=len(records):
            raise ValueError("held essay vanished")
        output=root/f"{author}.npz"
        np.savez_compressed(output,**folded)
        receipt[author]={**record,"context_sha256":prior.stamp(output),"essays":docs,
                         "exact_window_exclusions":int((~keep).sum()),"brute_fixtures":fixtures}
    prior.write(root/"held-source.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","switch","gutenberg","court","minutes"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.root,a.old,a.switch,a.gutenberg,a.court,a.minutes)
