"""Extract public audit text page by page from a frozen download receipt."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pypdf

REPORT = re.compile(r"\bIG[-‐‑–—](2[567])[-‐‑–—]([0-9]{3})\b",re.I)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def extract(args):
    root, repeated, row = args
    options=[]
    for pdf in row.get("pdfs",[]):
        if repeated[pdf["sha256"]]>1:
            continue
        source=root/pdf["path"]
        assert checksum(source)==pdf["sha256"]
        try:
            reader=pypdf.PdfReader(source)
            if len(reader.pages)<12:
                continue
            front=[p.extract_text() or "" for p in reader.pages[:4]]
        except (pypdf.errors.DependencyError, pypdf.errors.PdfReadError):
            continue
        match=REPORT.search(" ".join(front))
        if match:
            report=f"IG-{match[1]}-{match[2]}"
            options.append((len(reader.pages),report,pdf,reader,front))
    if not options:
        return dict(page=row["url"],reason=row.get("error","no extracted report ID with at least 12 pages"))
    _, report, pdf,reader, front=max(options,key=lambda opt:(opt[0],opt[1]))
    pages=front+[p.extract_text() or "" for p in reader.pages[4:]]
    out=root/"pages"/f"{row['slug']}.json"
    out.write_text(json.dumps(pages,ensure_ascii=False)+"\n")
    return dict(id=report,page=row["url"],published=row["published"],pdf_url=pdf["url"],
                pdf_sha256=pdf["sha256"],pages=len(pages),pages_file=out.name,pages_sha256=checksum(out))


def run(root):
    source=root/"source.json"
    raw=json.loads(source.read_text())
    repeated=Counter(x["sha256"] for row in raw["records"] for x in row.get("pdfs",[]))
    (root/"pages").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(extract,[(root,repeated,row) for row in raw["records"]]))
    records=[r for r in rows if "id" in r]
    assert len({r["id"] for r in records})==len(records)
    receipt=dict(source_sha256=checksum(source),reader=f"pypdf {pypdf.__version__}",
                 records=records,unqualified=[r for r in rows if "id" not in r])
    (root/"pages"/"EXTRACTED.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Extracted",len(records),[(r["id"],r["pages"]) for r in records])
    assert len(records)>=12


if __name__=="__main__":
    run(Path(sys.argv[1]))
