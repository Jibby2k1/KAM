"""Collect only the three official forms of each prospectively selected edition."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from metadata import HOST, ORIGIN, VERSION, sha

MAX_TOTAL=45*2**20
MAX_INDIVIDUAL=3*2**20


def request(url):
    req=Request(url,headers={"User-Agent":"KAM research reproducibility source audit"})
    with urlopen(req,timeout=35) as reply:
        info=urlparse(reply.url)
        assert reply.status==200 and info.scheme=="https" and info.hostname==HOST
        raw=reply.read(MAX_INDIVIDUAL+1)
    if len(raw)>MAX_INDIVIDUAL:
        raise ValueError("One document exceeds the frozen individual fetch ceiling")
    assert b"<?xml" in raw[:160]
    return raw


def main(input_dir, work):
    os.umask(0o077)
    work.mkdir(mode=0o700)
    plan_path=input_dir/"private-plan.json"
    receipt_path=input_dir/"metadata-receipt.json"
    expected=json.loads(receipt_path.read_bytes())
    assert expected["selection_sha256"]==sha(plan_path.read_bytes()) and not expected["selected_body_contents_opened"]
    plan=json.loads(plan_path.read_bytes())
    ids=[]
    for block,rows in plan.items():
        assert len(rows)==12
        for r in rows:
            for version,payload in sorted(r["versions"].items()):
                name=payload["name"]
                assert VERSION.fullmatch(name) and name==f"BILLS-{block}hr{r['bill']}{version}.xml"
                ids.append(name[:-4])
    assert len(ids)==len(set(ids))==96
    jobs=[]
    for edition in ids:
        jobs.extend((
            (edition,"text",f"{ORIGIN}/content/pkg/{edition}/xml/{edition}.xml"),
            (edition,"mods",f"{ORIGIN}/metadata/pkg/{edition}/mods.xml"),
            (edition,"premis",f"{ORIGIN}/metadata/pkg/{edition}/premis.xml"),
        ))
    total=0
    receipts=[]
    with ThreadPoolExecutor(max_workers=3) as threads:
        def collect(item):
            try:
                return request(item[-1]),None
            except (OSError,ValueError,AssertionError) as err:
                return None,type(err).__name__
        def safe_records():
            for job,outcome in zip(jobs,threads.map(collect,jobs),strict=True):
                yield job,outcome
        for (edition,name,uri),(raw,error) in safe_records():
            if error:
                receipts.append({"edition":edition,"kind":name,"error":error})
                continue
            total+=len(raw)
            if total>MAX_TOTAL:
                raise ValueError("Exceeded registered total body cap before opening any source text")
            target=work/edition
            target.mkdir(exist_ok=True)
            (target/f"{name}.xml").write_bytes(raw)
            receipts.append({"edition":edition,"kind":name,"url":uri,"bytes":len(raw),"sha256":sha(raw)})
    (work/"private-receipt.json").write_text(json.dumps(receipts,sort_keys=True,indent=2)+"\n")
    print({"captured_bytes":total,"requested_files":len(jobs),
           "successful_files":sum("sha256" in r for r in receipts),
           "private_receipt_sha256":sha((work/"private-receipt.json").read_bytes())},flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    a=p.parse_args()
    main(a.index,a.work)
