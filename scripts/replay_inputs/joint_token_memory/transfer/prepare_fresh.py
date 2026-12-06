"""Prepare and audit fixed Gutenberg author and Federal Register issue holds."""
import argparse
import csv
import hashlib
from datetime import date,datetime
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from xml.etree import ElementTree as ET

import numpy as np
from tokenizers import Tokenizer

from bank import build
from prepare import KEY,TARGETS,WINDOW,sha_file,token_keys
from train import read,write


BODY={"RULES","PRORULES","NOTICES","NEWPART","PRESDOC","PRESDOCS"}
BLOCK={"P","HD","FP","LI","SUBJECT"}
START=re.compile(r"^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*\s*$",re.M)
END=re.compile(r"^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*\s*$",re.M)


def text_from(e):
    if e.tag in {"PRTPAGE","CNTNTS"}:
        return
    if e.tag in BLOCK and not any(a.tag in BLOCK for a in e.iter() if a is not e):
        if s:="".join(e.itertext()).strip():
            yield s
        return
    for child in e:
        yield from text_from(child)


def normalize(s):
    s=unicodedata.normalize("NFC",s).replace("\u00ad","")
    s=re.sub(r"[^\S\n]+"," ",s)
    s=re.sub(r" *\n *","\n",s)
    return re.sub(r"\n{3,}","\n\n",s).strip()


def from_book(path,author,title):
    raw=path.read_text(encoding="utf-8-sig")
    lo,hi=START.search(raw),END.search(raw)
    assert lo and hi and lo.end()<hi.start(),path.name
    header=raw[:lo.start()]
    match=re.search(r"(?m)^Author:\s*(.+)$",header)
    proper=re.search(r"(?m)^Title:\s*(.+)$",header)
    assert match and match.group(1).strip()==author,path.name
    assert proper and proper.group(1).strip().startswith(title),path.name
    return normalize(raw[lo.end():hi.start()]),proper.group(1).strip()


def from_issue(path,day):
    root=ET.parse(path).getroot()
    assert root.tag=="FEDREG"
    days={datetime.strptime(t.text.strip(),"%A, %B %d, %Y").date() for t in root.findall("DATE")}
    assert days=={date.fromisoformat(day)},(path.name,days)
    entries=[s for a in root if a.tag in BODY for s in text_from(a)]
    assert len(entries)>=100,path.name
    return normalize("\n\n".join(entries)),day


def pool(path,tok):
    rows={}
    source={}
    with (path/"SOURCES.tsv").open(newline="") as stream:
        roster=list(csv.reader(stream,delimiter="\t"))
    assert len(roster)==16
    assert len({author for kind,_,author,_ in roster if kind=="book"})==8
    for k,i,author,title in roster:
        name=f"{k}-{i}"
        assert name not in rows
        if k=="book":
            p=path/"raw"/f"{name}.txt"
            content,title=from_book(p,author,title)
            url=f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
        else:
            assert k=="fr"
            p=path/"raw"/f"{name}.xml"
            content,title=from_issue(p,i)
            url=f"https://www.govinfo.gov/bulkdata/FR/{i[:4]}/{i[5:7]}/FR-{i}.xml"
        seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")
        ids=np.asarray(tok.encode(content,add_special_tokens=False).ids,dtype="<u2")
        starts=np.arange(0,len(ids)-WINDOW+1,TARGETS)
        assert len(starts)>=64,(name,len(starts))
        picked=np.random.default_rng(seed).permutation(starts)[:min(384,len(starts))]
        rows[name]=[ids[j:j+WINDOW] for j in picked]
        source[name]=dict(author=author,title=title,url=url,sha256=sha_file(p),source_tokens=len(ids))
    return rows,source


def audit(data,prior):
    keys={key for windows in data.values() for row in windows for key in token_keys(row)}
    receipts={}
    with TemporaryDirectory() as space:
        a,b,c=[Path(space)/x for x in ("queries","earlier","matches")]
        a.write_bytes(b"".join(sorted(keys)))
        earlier=0
        with b.open("wb") as f:
            for k in ("tape","transfer_tape"):
                receipt=read(prior/k/"receipt.json")
                for role,d in sorted(receipt["roles"].items()):
                    p=prior/k/f"{role}.npz"
                    assert sha_file(p)==d["sha256"]
                    with np.load(p,allow_pickle=False) as obj:
                        tokens=obj["tokens"].astype("<u2",copy=False)
                        f.write(tokens.tobytes())
                        earlier+=len(tokens)
                    receipts[f"{k}/{role}"]=d["sha256"]
        offsets,unique,overlap=map(int,subprocess.run(
            [prior/"exact_audit",a,b,c],check=True,text=True,capture_output=True).stdout.split())
        assert offsets==earlier*(WINDOW-KEY+1) and unique==len(keys)
        raw=c.read_bytes()
        assert len(raw)==overlap*2*KEY
        blocked={raw[i:i+2*KEY] for i in range(0,len(raw),2*KEY)}
    return blocked,dict(earlier=receipts,earlier_offsets=offsets,candidate_prefixes=unique,exact_overlap=overlap)


def run(prior,study):
    registry=study/"transfer"
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    assert max(tok.get_vocab().values())<65536
    rows,receipts=pool(registry,tok)
    excluded,checked=audit(rows,prior)
    out=registry/"tape"
    out.mkdir()
    by_role={"book":[],"fr":[]}
    for name,candidates in sorted(rows.items()):
        accepted=0
        rejected=0
        for t in candidates:
            keys=token_keys(t)
            if not excluded.isdisjoint(keys):
                rejected+=1
                continue
            excluded.update(keys)
            by_role[name.split("-",1)[0]].append((name,t))
            accepted+=1
            if accepted==64:
                break
        assert accepted==64,(name,accepted,rejected)
        receipts[name].update(windows=accepted,exact_prefix_rejections=rejected)
    roles={}
    for role,examples in by_role.items():
        items,tokens=zip(*examples,strict=True)
        p=out/f"{role}.npz"
        np.savez(p,tokens=np.stack(tokens),hosts=items)
        roles[role]=dict(sha256=sha_file(p),windows=len(items),targets=len(items)*TARGETS,groups=len(set(items)))
        assert len(items)==512 and roles[role]["groups"]==8
    write(out/"receipt.json",dict(roles=roles,sources=receipts,audit=checked,
          roster=sha_file(registry/"SOURCES.tsv"),tokenizer=sha_file(prior/"tokenizer.json")))
    build(out,registry/"bank")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("study",type=Path)
    a=p.parse_args()
    run(a.prior,a.study)
