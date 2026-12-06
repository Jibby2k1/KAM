"""Normalize official Senate layouts and plain-text books without model scores."""
import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET

XML = "{http://www.w3.org/1999/xhtml}"
START = re.compile(r"(?im)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*\s*$")
END = re.compile(r"(?im)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*\s*$")
SENATE_START = re.compile(r"The Senate (?:met at|was called|reassembled)")


def hash_bytes(x):
    return hashlib.sha256(x).hexdigest()


def congress(path,pdftotext):
    xml=subprocess.run([pdftotext,"-q","-enc","UTF-8","-bbox-layout",str(path),"-"],
                       check=True,capture_output=True).stdout
    root=ET.fromstring(xml)
    texts, words, leftover = [],0,0
    columns=(45.,222.,399.)
    pages=list(root.iter(XML+"page"))
    for page in pages:
        assert abs(float(page.get("width"))-612)<1 and abs(float(page.get("height"))-792)<1
        ordered=[]
        for block in page.iter(XML+"block"):
            lx,rx,y0,y1=(float(block.get(k)) for k in ("xMin","xMax","yMin","yMax"))
            if not (37<=y0<=740 and 39<=lx<570 and y1<=742):
                continue
            col=min(2,max(0,int((lx-40)//177)))
            if rx>columns[col]+173:
                leftover+=sum(1 for _ in block.iter(XML+"word"))
                continue
            lines=[" ".join((w.text or "") for w in row.iter(XML+"word")) for row in block.iter(XML+"line")]
            para=re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", "\n".join(lines)).replace("\n"," ")
            if para.strip() not in {"", "f"}:
                ordered.append((col,y0,para.strip()))
                words+=len(para.split())
        texts.extend(item[2] for item in sorted(ordered))
    body="\n".join(texts)
    first=SENATE_START.search(body)
    if not first or len(pages)<2 or leftover>words*.12:
        raise ValueError("unqualified page geometry or missing opening proceeding")
    return body[first.start():], dict(pages=len(pages),body_words_before_trim=words,
                                           excluded_crosscolumn_words=leftover)


def book(raw):
    start=START.search(raw)
    end=END.search(raw)
    if not start or not end or start.end()>=end.start():
        raise ValueError("missing unique readable publisher boundary")
    return raw[start.end():end.start()], {}


def normalize(s):
    s=unicodedata.normalize("NFC",s).replace("\u00ad","")
    s=s.replace("\r\n","\n")
    s=re.sub(r"[^\S\n]+"," ",s)
    s=re.sub(r" *\n *","\n",s)
    return re.sub(r"\n{3,}","\n\n",s).strip().encode()


def main(work,pdf):
    records={}
    failures={}
    counts={"crec":0,"book":0}
    out=work/"clean"
    out.mkdir(mode=0o700,exist_ok=True)
    for line in (work/"SOURCE_ROSTER.tsv").read_text().splitlines():
        kind, ident, *meta=line.split("\t")
        if counts[kind]>=8:
            continue
        key=f"{kind}-{ident}"
        path=work/"raw"/f"{key}.{'pdf' if kind=='crec' else 'txt'}"
        try:
            raw=path.read_bytes()
            text,metrics=congress(path,pdf) if kind=="crec" else book(raw.decode("utf-8-sig"))
            body=normalize(text)
            if len(body)<48000 or body.count(b"\xef\xbf\xbd")>5:
                raise ValueError("too little qualified text or replacement characters")
        except (OSError, ValueError, subprocess.CalledProcessError, ET.ParseError) as cause:
            failures[key]=str(cause)
            continue
        (out/f"{key}.txt").write_bytes(body)
        records[key]=dict(source_sha256=hash_bytes(raw), body_sha256=hash_bytes(body),kind=kind,
                          bytes=len(body), metadata=meta, **metrics)
        counts[kind]+=1
    assert min(counts.values())>=6
    (work/"clean-receipt.json").write_text(json.dumps(dict(documents=records,counts=counts,failures=failures),
                                                       indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pdftotext")
    a=p.parse_args()
    main(a.root,a.pdftotext)
