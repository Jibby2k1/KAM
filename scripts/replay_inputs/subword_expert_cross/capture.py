"""Build fresh book-level transfer tapes with the previous causal cache builder."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from prepare import SOURCES as EARLIER, TOKENIZER, book, norm, sha, tape, tokenize, write

AUTHORS={
    "bronte":("1260","13414dee2951c3ee731d76d2ffd822016b2479c892162760c5d0eb2aa5fa7631"),
    "wells":("35","2892e919000e17c83e1dac51b30f4675db50536b644d7579fe8a89bb399a9bdc"),
    "thoreau":("205","2d9a76a2e3e8195c69430516ebd33c4d0757a53ad432ff6186b7b794e6fe99f9"),
}
WALDEN=("Economy","Where I Lived, and What I Lived For","Reading","Sounds","Solitude","Visitors",
        "The Bean-Field","The Village","The Ponds","Baker Farm","Higher Laws","Brute Neighbors",
        "House-Warming","Former Inhabitants and Winter Visitors","Winter Animals","The Pond in Winter","Spring","Conclusion")


def parse(raw,author,digest):
    if sha(raw)!=digest:
        raise ValueError("book digest changed")
    data=raw.read_text(encoding="utf-8-sig").split("*** START OF THE PROJECT GUTENBERG EBOOK",1)[1]
    data=data.split("*** END OF THE PROJECT GUTENBERG EBOOK",1)[0]
    if author=="bronte":
        headings=list(re.finditer(r"^CHAPTER ([IVXLCDM]+)[ \t]*$",data,re.M))
        expected=37
        end=len(data)
    elif author=="wells":
        headings=list(re.finditer(r"^ [IVXLCDM]+\.[ \t]*\n[^\n]+$|^ Epilogue[ \t]*$",data,re.M))
        # The table of contents also has an indented epilogue entry.
        headings=[m for m in headings if m.start()>headings[1].start() or m==headings[1]]
        expected=17
        end=len(data)
    else:
        titles="|".join(re.escape(s) for s in WALDEN)
        headings=list(re.finditer(rf"^(?:{titles})[ \t]*$",data,re.M))
        expected=len(WALDEN)
        finish=list(re.finditer(r"^ON THE DUTY OF CIVIL DISOBEDIENCE[ \t]*$",data,re.M))
        end=finish[-1].start()
    if len(headings)!=expected or headings[-1].end()>=end:
        raise ValueError(f"unexpected body structure for {author}: {len(headings)}")
    docs={}
    for i,m in enumerate(headings):
        stop=headings[i+1].start() if i+1<len(headings) else end
        t=re.sub(r"\[Illustration:[^\]]*\]", "", data[m.end():stop], flags=re.I)
        if i+1==len(headings):
            t=re.split(r"(?im)^\s*THE END[ \t]*$",t)[0]
        docs[f"{author}:{i+1:02d}"]=[" ".join(p.split()) for p in re.split(r"\n\s*\n",t) if p.strip()]
    return docs


def prepare(root,previous,old,new,first_gutenberg):
    tok_path=previous/"model"/"tokenizer.json"
    if sha(tok_path)!=TOKENIZER:
        raise ValueError("different GPT-2 tokenizer")
    tok=Tokenizer.from_file(str(tok_path))
    prior_sources=json.loads((previous/"source-receipt.json").read_text())
    existing=np.load(previous/"count-train.npz")
    if sha(previous/"count-train.npz")!=prior_sources["count_sha256"]:
        raise ValueError("count tokenizer tape changed")
    delims=existing["delimiters"]
    seen=set()
    for name,r in prior_sources["sources"].items():
        src=previous/f"{name}.npz"
        if sha(src)!=r["sha256"]:
            raise ValueError("previous subword tape changed")
        for row in np.load(src)["windows"]:
            seen.add(hashlib.sha256(row.tobytes()).hexdigest())
    for tokens in np.split(existing["ids"],existing["ends"][:-1]):
        seen.update(hashlib.sha256(tokens[i:i+129].tobytes()).hexdigest() for i in range(len(tokens)-128))
    opened=[]
    for folder in (old,new):
        for batch in json.loads((folder/"documents.json").read_text()).values():
            opened.extend(p for text in batch.values() for p in text.splitlines())
    for author,(num,n,pattern,digest) in EARLIER.items():
        opened.extend(p for _,v in book(previous/"raw"/f"{num}.txt",author,n,pattern,digest) for p in v)
    for num in ("1342","2701","23"):
        opened.extend(re.split(r"\n\s*\n",(first_gutenberg/f"{num}.txt").read_text(encoding="utf-8-sig")))
    old_paragraphs={norm(x) for x in opened if x.strip()}
    candidates={author:parse(root/"raw"/f"{num}.txt",author,digest) for author,(num,digest) in AUTHORS.items()}
    frequency=Counter(norm(p) for batch in candidates.values() for doc in batch.values() for p in doc)
    records={}
    for author,chapters in candidates.items():
        trimmed={k:[p for p in texts if norm(p) not in old_paragraphs and frequency[norm(p)]==1]
                 for k,texts in chapters.items()}
        packed,fixtures,overlap=tape({k:"\n".join(v) for k,v in trimmed.items()},tok,delims,seen,12)
        path=root/f"{author}.npz"
        np.savez_compressed(path,**packed)
        number,digest=AUTHORS[author]
        records[author]={"sha256":sha(path),"source_sha256":digest,"source_url":f"https://www.gutenberg.org/ebooks/{number}",
                         "chapters":len(chapters),"targets":len(packed["windows"])*64,"future_brute_fixtures":fixtures,
                         "exact_overlap_exclusions":overlap,
                         "excluded_paragraphs":sum(len(v)-len(trimmed[k]) for k,v in chapters.items())}
    write(root/"source-receipt.json",{"tokenizer_sha256":TOKENIZER,"previous_source_sha256":sha(previous/"source-receipt.json"),
                                    "sources":records})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","previous","old","new","first_gutenberg"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    prepare(a.root,a.previous,a.old,a.new,a.first_gutenberg)
