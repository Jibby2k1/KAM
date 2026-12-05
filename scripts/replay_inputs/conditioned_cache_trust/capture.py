"""Pin official source identities without consulting model predictions."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import urljoin


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.cells=[]
        self.cell=None
        self.href=None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells=[]
            self.href=None
        if tag == "td":
            self.cell=[]
        if tag == "a":
            href = dict(attrs).get("href","")
            if re.fullmatch(r"/opinions/(23|24)pdf/[\w.-]+\.pdf", href):
                self.href=href

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag=="td" and self.cell is not None:
            self.cells.append(" ".join(" ".join(self.cell).split()))
            self.cell=None
        if tag=="tr" and self.href and len(self.cells)>=4:
            self.rows.append((self.href,self.cells[2],self.cells[1]))


def sha(s):
    return hashlib.sha256(s).hexdigest()


def select(raw):
    subsets={}
    index_hashes={}
    seen=set()
    for term in ("23","24"):
        index=raw/f"index-{term}.html"
        data=index.read_bytes()
        index_hashes[term]=sha(data)
        reader=Index()
        reader.feed(data.decode("utf-8-sig"))
        ranked=sorted(set(reader.rows),key=lambda row:sha(row[0].encode()))
        subset=[]
        for path,docket,date in ranked:
            if not path.startswith(f"/opinions/{term}pdf/"):
                continue
            key=re.sub(r"\s+","",docket.casefold())
            if not key or key in seen:
                continue
            seen.add(key)
            subset.append({"name":f"term{term}-{Path(path).stem}","url":urljoin("https://www.supremecourt.gov",path),
                           "docket":docket,"date":date})
            if len(subset)==24:
                break
        if len(subset)!=24:
            raise ValueError(f"insufficient eligible opinions in {term}")
        subsets[f"term{term}"]=subset
    return {"index_hashes":index_hashes,"subsets":subsets}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    a=p.parse_args()
    out=select(a.raw)
    (a.raw/"selection.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    for rows in out["subsets"].values():
        for row in rows:
            print(row["name"],row["url"])
