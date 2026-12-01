"""Freeze a small GovInfo introduced/reported roster from official indexes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
HOST="www.govinfo.gov"
ORIGIN="https://"+HOST
CONGRESSES=(113,114,115,116)
SALT=b"kam-govinfo-two-version-2026-v1\0"
MAX_TOTAL=32*2**20
MAX_BODY=4*2**20
VERSION=re.compile(r"BILLS-(113|114|115|116)hr([1-9][0-9]*)(ih|rh)\.xml")
SIZE=re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(B|BYTES?|KB|MB|GB)",re.IGNORECASE)
SCALE={"B":1,"BYTE":1,"BYTES":1,"KB":1024,"MB":1024**2,"GB":1024**3}


def sha(data):
    return sha256(data).hexdigest()


def save(p,result):
    with p.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,sort_keys=True)
        stream.write("\n")


class ListBills(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.unrecognized_size_rows=0
    def handle_starttag(self,tag,attrs):
        if tag=="tr":
            fields=dict(attrs)
            name=fields.get("data-name","")
            m=VERSION.fullmatch(name)
            if m:
                size=SIZE.fullmatch(fields.get("data-size","").strip().replace(",",""))
                if size is None:
                    self.unrecognized_size_rows+=1
                    self.rows.append((name,m.group(1),m.group(2),m.group(3),None))
                    return
                n,unit=size.groups()
                amount=Decimal(n)*SCALE[unit.upper()]
                self.rows.append((name,m.group(1),m.group(2),m.group(3),int(amount)))


def get_directory(congress,session):
    source=f"{ORIGIN}/bulkdata/BILLS/{congress}/{session}/hr"
    req=Request(source,headers={"User-Agent":"KAM research reproducibility source audit"})
    with urlopen(req,timeout=25) as upstream:
        dest=urlparse(upstream.url)
        assert dest.scheme=="https" and dest.hostname==HOST and upstream.status==200
        body=upstream.read(MAX_BODY+1)
    assert len(body)<=MAX_BODY
    return congress,session,source,body


def freeze(root, sample):
    payload=None if sample is None else sample.read_bytes()
    jobs=[(c,s) for c in CONGRESSES for s in (1,2) if payload is None or (c,s)!=(116,1)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(lambda parts:get_directory(*parts),jobs))
    if payload is not None:
        results.append((116,1,f"{ORIGIN}/bulkdata/BILLS/116/1/hr",payload))
    assert len(results)==8 and sum(len(r[-1]) for r in results)<=MAX_TOTAL
    provenance=[]
    grouped={}
    for c,s,_,data in results:
        (root/f"directory-{c}-{s}.html").write_bytes(data)
    for c,s,link,data in sorted(results,key=lambda r:r[:2]):
        reader=ListBills()
        reader.feed(data.decode("utf-8"))
        assert len(reader.rows)>100
        provenance.append({"congress":c,"session":s,"source":link,"sha256":sha(data),
                           "bytes":len(data),"candidate_version_rows":len(reader.rows),
                           "unrecognized_size_rows":reader.unrecognized_size_rows})
        for name,cstr,bill,version,size in reader.rows:
            assert int(cstr)==c
            pair=grouped.setdefault((c,int(bill)),{})
            pair.setdefault(version,[]).append({"name":name,"session":s,"declared_size":size,
                                                  "url":link+"/"+name})
    selected={}
    counts={}
    for c in CONGRESSES:
        distinct=[(key,versions) for key,versions in grouped.items() if key[0]==c
                  and key!=(116,1010) and set(versions)=={"ih","rh"}
                  and all(len(v)==1 for v in versions.values())]
        eligible=[(key,versions) for key,versions in distinct
                  if all(v[0]["declared_size"] is not None and 20*1024 <= v[0]["declared_size"] <= 250*1024
                         for v in versions.values())]
        cursor=sorted(eligible,key=lambda x:sha(SALT+f"{c}hr{x[0][1]}".encode()))[:12]
        selected[str(c)]=[{"bill":str(key[1]),"versions":{v:content[0] for v,content in versions.items()}}
                          for key,versions in cursor]
        counts[str(c)]={"paired_introduced_and_reported":len(distinct),"size_qualified":len(eligible),
                        "selected":len(cursor)}
    save(root/"private-plan.json",selected)
    save(root/"metadata-receipt.json",{"selection_sha256":sha((root/"private-plan.json").read_bytes()),
                                        "protocol_sha256":sha((HERE/"PROTOCOL.md").read_bytes()),"directory_receipts":provenance,
                                        "selected_body_contents_opened":False,"counts":counts})
    print(counts,flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--illustration-listing",type=Path)
    a=p.parse_args()
    os.umask(0o077)
    a.work.mkdir(mode=0o700)
    freeze(a.work,a.illustration_listing)


if __name__=="__main__":
    main()
