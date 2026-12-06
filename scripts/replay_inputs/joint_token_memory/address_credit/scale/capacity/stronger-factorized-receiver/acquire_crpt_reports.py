"""Snapshot dated public House committee reports from the 2026 GovInfo sitemap."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET

PATTERN=re.compile(r"^https://www\.govinfo\.gov/app/details/(CRPT-119hrpt[0-9]+)$")
PUBLISHED=re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December) (\d{1,2}), 2026\b")
TITLE_BLOCKED=re.compile(r"\b(?:weapon\w*|munition\w*|defense|cyber\w*|intelligence|fentanyl|terror\w*|military|atomic|biosecurity)\b",re.I)


class ReportText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.depth=0
        self.body=[]

    def handle_starttag(self,tag,attrs):
        if tag=="pre":
            self.depth+=1

    def handle_endtag(self,tag):
        if tag=="pre":
            self.depth-=1

    def handle_data(self,data):
        if self.depth:
            self.body.append(data)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def fetch(url,path):
    if not path.exists():
        partial=path.with_suffix(".partial")
        subprocess.run(
            ["curl","--compressed","-fLsS","--connect-timeout","6","--max-time","24","--retry","1",
             "--proto","=https","-o",str(partial),url],check=True,stdout=subprocess.DEVNULL,
             stderr=subprocess.DEVNULL,
        )
        partial.replace(path)


def record(root,package):
    url=f"https://www.govinfo.gov/content/pkg/{package}/html/{package}.htm"
    raw=root/f"{package}.html"
    try:
        fetch(url,raw)
    except subprocess.CalledProcessError:
        return dict(package=package,url=url,rejected="unavailable")
    page=ReportText()
    page.feed(raw.read_text(errors="replace"))
    data="".join(page.body)
    stamp=PUBLISHED.search(data[:1800])
    if not stamp:
        return dict(package=package,url=url,rejected="publication date missing",html=sha(raw))
    published=datetime.strptime(stamp[0],"%B %d, %Y").date().isoformat()
    if published>"2026-12-06":
        return dict(package=package,url=url,rejected="after source cutoff",html=sha(raw))
    header=data[:stamp.start()]
    title_lines=[x.strip() for x in header.splitlines()
                 if len(x.strip())>7 and re.fullmatch(r"[A-Z0-9 ,;–—()'&.-]+",x.strip())
                 and not re.search(r"HOUSE OF REPRESENTATIVES|^[ =_-]+$",x.strip())]
    title=" ".join(title_lines)
    if not title or TITLE_BLOCKED.search(title):
        return dict(package=package,url=url,rejected="excluded or missing title",html=sha(raw))
    # Pick the first continuous narrative after the table of contents if present.
    # Exclude any trailing bill-text appendix; no internal filtering or joining.
    contents=re.search(r"(?m)^\s*CONTENTS\s*$",data[:12000])
    start=stamp.end() if contents is None else contents.end()
    if contents:
        headings=list(re.finditer(r"(?m)^ {8,36}(?:Purpose and Summary|Summary|Background and Need for Legislation)\s*$",
                                  data[start:]))
        if not headings:
            return dict(package=package,url=url,rejected="narrative start missing",html=sha(raw))
        start+=headings[0].start()
    body=data[start:]
    appendix=re.search(r"(?im)^\s*(?:changes in existing law made by the bill(?:, as reported)?|appendix [a-z0-9].*)\s*$",body)
    if appendix:
        body=body[:appendix.start()]
    chunks=[" ".join(x.split()) for x in re.split(r"\n\s*\n",body)]
    body="\n\n".join(x for x in chunks if x)
    if len(body)<8500:
        return dict(package=package,url=url,rejected="short report",html=sha(raw))
    path=root/"text"/f"{package}.txt"
    path.write_text(body+"\n")
    return dict(package=package,url=url,title=title,published=published,html=sha(raw),
                text_file=path.name,text_sha256=sha(path),chars=len(body))


def run(root):
    sitemap=root/"index.xml"
    root_xml=ET.parse(sitemap).getroot()
    ids=set()
    for node in root_xml.findall(".//{*}loc"):
        match=PATTERN.fullmatch(node.text or "")
        if match:
            ids.add(match[1])
    selected=sorted(ids,key=lambda s: sha256(("kam-2026-house-audit-"+s).encode()).digest())[:160]
    assert len(selected)==160
    (root/"text").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(lambda package:record(root,package),selected))
    receipt=dict(sitemap="https://www.govinfo.gov/sitemap/CRPT_2026_sitemap.xml",sha256=sha(sitemap),
                 census=len(ids),code=sha(Path(__file__)),records=rows)
    (root/"CRPT_ACQUIRED.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Census",len(ids),"first",len(rows),"text qualified",sum("text_file" in x for x in rows))


if __name__=="__main__":
    run(Path(sys.argv[1]))
