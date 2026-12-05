"""Build a book-held native prose corpus in publisher chapter order."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from xml.etree import ElementTree as ET

BOOKS={
    "osbooks-introduction-sociology":"train_and_dev",
    "osbooks-psychology":"train_and_dev",
    "osbooks-us-history":"test_history",
    "osbooks-american-government":"test_government",
}
SKIP={"exercise","problem","solution","figure","caption","table","list",
      "note","footnote","abstract","metadata","example","equation","media","title"}


def local(node):
    return node.tag.split("}")[-1]


def child(node,name):
    return next(x for x in node if local(x)==name)


def prose(node):
    # Inline emphasis and links keep their visible text. Structural notes
    # and mathematical markup are removed while preserving trailing prose.
    pieces=[node.text or ""]
    for ch in node:
        if local(ch) not in SKIP and not ch.tag.startswith("{http://www.w3.org/1998/Math/MathML}"):
            pieces.append(prose(ch))
        pieces.append(ch.tail or "")
    return "".join(pieces)


def paragraphs(node):
    for ch in node:
        name=local(ch)
        if name in SKIP:
            continue
        if name=="para":
            value=" ".join(unicodedata.normalize("NFC",prose(ch)).split())
            if len(value)>=80 and sum(c.isalpha() for c in value)>=35:
                yield value
        else:
            yield from paragraphs(ch)


def digest_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def modules(collection):
    def leaves(group):
        content=child(group,"content")
        direct=[ch.attrib["document"] for ch in content if local(ch)=="module"]
        children=[ch for ch in content if local(ch)=="subcollection"]
        if direct and children:
            raise ValueError("ambiguous collection container")
        if direct:
            yield prose(child(group,"title")),direct
        for sub in children:
            yield from leaves(sub)
    top=child(collection,"content")
    chapters=(item for group in top if local(group)=="subcollection" for item in leaves(group))
    for i,(chapter,ordered) in enumerate(chapters):
        yield i,chapter,ordered


def extract(root,out):
    books={}
    canon=Counter()
    license={}
    for repo in BOOKS:
        source=root/"raw"/repo
        collection,=sorted((source/"collections").glob("*.collection.xml"))
        record=ET.parse(collection).getroot()
        metadata=child(record,"metadata")
        license[repo]=next(x.attrib["url"] for x in metadata.iter() if local(x)=="license")
        chapters=[]
        seen=set()
        for i,title,ordered in modules(record):
            if seen.intersection(ordered) or len(set(ordered))!=len(ordered):
                raise ValueError(f"duplicate publisher module {repo}/{i}")
            seen.update(ordered)
            data=[]
            for module in ordered:
                doc=ET.parse(source/"modules"/module/"index.cnxml").getroot()
                for paragraph in paragraphs(child(doc,"content")):
                    signature=" ".join(unicodedata.normalize("NFKC",paragraph).casefold().split())
                    data.append((signature,paragraph))
                    canon.update([signature])
            chapters.append((i,title,ordered,data))
        books[repo]=chapters
    docs={s:{} for s in ("train","dev","test_history","test_government")}
    receipt={}
    for repo,chapters in books.items():
        count=Counter()
        qualified=[]
        for i,title,m,data in chapters:
            unique=[para for sig,para in data if canon[sig]==1]
            count["duplicate_paragraphs_removed"]+=len(data)-len(unique)
            if len(unique)<5:
                count["short_chapters_excluded"]+=1
                continue
            qualified.append((i,title,m,unique))
        dev_chapters=set()
        if BOOKS[repo]=="train_and_dev":
            dev_chapters={i for i,*_ in sorted(qualified,key=lambda r:digest_text(f"{repo}/{r[0]}"))[:4]}
        for i,title,m,unique in qualified:
            split=("dev" if i in dev_chapters else "train") if dev_chapters else BOOKS[repo]
            name=f"{repo}:{i:02}"
            text="\n".join(unique)
            docs[split][name]=text
            count[f"{split}_chapters"]+=1
            count[f"{split}_bytes"]+=len(text.encode())
        receipt[repo]={
            "chapters":len(chapters),"license":license[repo],
            "collection_order_sha256":digest_text(json.dumps([(i,t,m) for i,t,m,_ in chapters],ensure_ascii=False)),
            "extraction":count,
        }
    out.write_text(json.dumps(docs,ensure_ascii=False,separators=(",",":"))+"\n")
    return {"book_audit":receipt,"documents_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    print(json.dumps(extract(a.root,a.out),indent=2,sort_keys=True))
