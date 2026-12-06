"""Snapshot official NASA OIG candidate pages and their linked public PDFs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urljoin, urlsplit


class AuditPage(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.pdfs = set()
        self.dates = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            u = urlsplit(urljoin(self.page,a["href"]))
            if u.scheme=="https" and u.hostname=="oig.nasa.gov" and u.path.lower().endswith(".pdf"):
                self.pdfs.add(u._replace(query="",fragment="").geturl())
        if tag == "meta" and a.get("property")=="article:published_time":
            self.dates.add(a["content"][:10])
        if tag == "time" and a.get("datetime"):
            self.dates.add(a["datetime"][:10])


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def fetch(url,path):
    if path.is_file():
        return
    stage=path.with_suffix(path.suffix+".partial")
    subprocess.run(["curl","--compressed","--fail","--silent","--show-error","--location",
                    "--proto","=https","--connect-timeout","8","--max-time","60","--retry","1",
                    "-o",str(stage),url],check=True)
    stage.replace(path)


def fetch_page(entry,root):
    slug=entry["slug"]
    page=root/f"{slug}.html"
    fetch(entry["url"],page)
    content=page.read_text(errors="replace")
    parsed=AuditPage(entry["url"])
    parsed.feed(content)
    if not parsed.dates:
        month=r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) [0-9]{1,2}, 202[56]\b"
        found=re.findall(month,content)
        if found:
            parsed.dates.add(datetime.strptime(found[0],"%b %d, %Y").date().isoformat())
    if len(parsed.dates)!=1:
        return dict(entry,error="publication date ambiguous",page_sha256=checksum(page),dates=sorted(parsed.dates))
    published=parsed.dates.pop()
    if not date(2025,1,1)<=date.fromisoformat(published)<=date(2026,12,6):
        return dict(entry,error="publication date outside range",published=published,page_sha256=checksum(page))
    if not parsed.pdfs:
        return dict(entry,error="no official PDF",published=published,page_sha256=checksum(page))
    pdfs=[]
    for i,url in enumerate(sorted(parsed.pdfs)):
        pdf=root/f"{slug}-{i}.pdf"
        fetch(url,pdf)
        with pdf.open("rb") as f:
            assert f.read(5)==b"%PDF-"
        pdfs.append(dict(url=url,path=pdf.name,sha256=checksum(pdf),bytes=pdf.stat().st_size))
    return dict(entry,published=published,page_sha256=checksum(page),pdfs=pdfs)


def run(catalog,root):
    root.mkdir(parents=True,exist_ok=True)
    metadata=json.loads(catalog.read_text())
    items=[x for x in metadata["documents"] if x["eligible"]]

    def acquire(item):
        try:
            return fetch_page(item,root)
        except (subprocess.CalledProcessError, AssertionError, ValueError) as e:
            return dict(item,error=str(e))

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(acquire,items))
    receipt=dict(catalog_sha256=metadata["catalog_sha256"],candidates_sha256=checksum(catalog),
                 records=rows)
    (root/"source.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(f"{sum('pdfs' in x for x in rows)}/{len(rows)} candidate pages with verified PDF headers")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
