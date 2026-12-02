"""Bounded E176 metadata-only publisher capacity with historical source exclusion."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent
PRIOR=Path("/private/tmp/kam-dec01/llama_adapter_gauge_e160")
CATALOGING=PRIOR/"source_catalog.py"


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return sha256(data).hexdigest()


def write(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,sort_keys=True)
        stream.write("\n")


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


class Transport:
    def __init__(self,cap):
        self.cap=cap
        self.used=0
        self.pins=[]

    def get(self,url,limit):
        remaining=min(self.cap-self.used,limit)
        require(remaining>0,"bounded metadata bytes exhausted")
        with urlopen(url,timeout=25) as response:
            require(response.status==200 and response.headers.get_content_type()=="application/json",
                    "expected public JSON metadata response")
            announced=response.headers.get("Content-Length")
            require(announced is None or int(announced)<remaining,"declared metadata exceeds byte cap")
            raw=response.read(remaining)
            require(0<len(raw)<remaining,"body reached hard metadata cap")
        self.used+=len(raw)
        self.pins.append((len(raw),digest(raw)))
        return json.loads(raw)


def prior_reserve():
    spec=importlib.util.spec_from_file_location("e160_source_catalog",CATALOGING)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    known,source_pins,counts=module.reserve(Path("/private/tmp"))
    manifest=PRIOR/"private-source-v1"/"cached-catalog.json"
    source=read(manifest)
    check=read(PRIOR/"held-repair-v2"/"source-catalog-counts.json")
    reserved_e160={Path(row["object_name"]).stem for pool in source["catalog"].values() for row in pool}
    require(source["prior_span_manifest_sha256"]==source_pins==check["prior_span_manifest_sha256"],
            "prior verified reservations changed")
    scope={"six_manifest_pins":source_pins,"prior_study_counts":counts,
           "identified_unique_prior_book_ids":len(known),"e160_candidate_superset_book_ids":len(reserved_e160),
           "e160_candidate_superset_sha256":digest(manifest.read_bytes())}
    return set(known)|reserved_e160,scope


def pg_meta(params,dest):
    met=Transport(params["metadata_total_bytes_hard_cap"])
    query={"prefix":"train/","maxResults":1000,"fields":"items(name,size,md5Hash,generation),nextPageToken"}
    base=params["catalog_url"]
    page_limit=params["catalog_pages_hard_cap"]
    items=[]
    visited=set()
    for _ in range(page_limit):
        update=met.get(base+"?"+urlencode(query),500000)
        require(isinstance(update.get("items"),list),"unexpected complete publisher index schema")
        items.extend(update["items"])
        tail=update.get("nextPageToken")
        if not tail:
            break
        require(tail not in visited,"publisher pagination loop")
        visited.add(tail)
        query["pageToken"]=tail
    else:
        raise ValueError("catalog exhausted cap before end of listing")
    require(all(re.fullmatch(r"train/[0-9]+\.txt",x["name"]) and x["generation"].isdigit()
                and x["size"].isdigit() and re.fullmatch(r"[a-zA-Z0-9+/]{22}==",x["md5Hash"])
                for x in items),"publisher IDs, generations or MD5 object schema not canonical")
    require(len({x["name"] for x in items})==len(items)==params["expected_catalog_count"],
            "PG-19 train publisher book inventory has changed")
    blocked,scope=prior_reserve()
    limits=(params["object_min_bytes"],params["object_max_bytes"])
    window=[i for i in items if limits[0]<=int(i["size"])<=limits[1]]
    remain=[i for i in window if Path(i["name"]).stem not in blocked]

    def key(row):
        return digest(f'{params["sampling_domain"]}\x1f{row["name"]}'.encode())

    remain.sort(key=key)
    pick={}
    at=0
    for role in ("fit","development","held"):
        rows=params["roles"][role]
        length=rows+params["reserved_candidates_per_role"]
        shared=remain[at:at+length]
        require(len(shared)==length,"not enough fresh book IDs")
        pick[role]={"primary":shared[:rows],"reserve":shared[rows:]}
        at+=length
    use=[row for group in pick.values() for vals in group.values() for row in vals]
    require(len({Path(row["name"]).stem for row in use})==len(use) and
            not any(Path(row["name"]).stem in blocked for row in use),"new cohort reused known publisher book ID")
    archive_raw=sum(int(row["size"]) for row in use)
    require(archive_raw<=params["native_payload_hard_cap_bytes"],"future body volume exceeds cap")
    fd=dest/"pg19-candidates-private.json"
    write(fd,pick)
    fd.chmod(0o600)
    return {"publisher_object_count":len(items),"metadata_pages":len(met.pins),"metadata_bytes":met.used,
            "catalog_page_pins":met.pins,"publisher_size_eligible":len(window),"size_eligible_after_prior_ID_exclusion":len(remain),
            "blocked_author_IDs_unique":len(blocked),"selected_prior_author_book_ID_overlaps":0,
            "role_counts":{r:{k:len(v) for k,v in x.items()} for r,x in pick.items()},
            "sum_payload_bytes_primary":sum(int(row["size"]) for group in pick.values() for row in group["primary"]),
            "sum_payload_bytes_including_all_reserves":archive_raw,"prior_reserves":scope,
            "private_immutable_candidate_roster_sha256":digest(fd.read_bytes())}


def old_meta(params):
    transport=Transport(700000)
    results={}
    for name in ("wiki","code"):
        panel=params[name]
        folder,file=panel["path"].rsplit("/",1)
        url="https://huggingface.co/api/datasets/"+panel["repo"]+"/tree/"+panel["revision"]+"/"+quote(folder)
        try:
            info=transport.get(url,350000)
        except HTTPError as exc:
            results[name]={"authenticated":False,"primary_url_http_status":exc.code,"tree_url":url}
            continue
        obj=[r for r in info if r["path"]==panel["path"]]
        require(len(obj)==1,"historical old-source parquet absent in pinned revision")
        row=obj[0]
        fields=row.get("lfs") or {}
        oid=fields.get("oid","").removeprefix("sha256:")
        size=row["size"]
        require(type(size) is int and 0<size<=panel["source_max_bytes"] and
                fields.get("size")==size and re.fullmatch("[a-f0-9]{64}",oid),"old-domain public pointer not exact")
        results[name]={"authenticated":True,"repo":panel["repo"],"revision":panel["revision"],"tree_url":url,
                       "payload_member":panel["path"],"payload_bytes":size,"payload_sha256":oid}
    if all(x["authenticated"] for x in results.values()):
        require(sum(x["payload_bytes"] for x in results.values())<=params["native_payload_hard_cap_bytes"],
                "old-source volumes exceed hard native cap")
    return {"members":results,"metadata_bytes":transport.used,"digest_pins":transport.pins}


def main(out):
    out.mkdir(mode=0o700)
    path=ROOT/"metadata-plan.json"
    cfg=read(path)
    pg=pg_meta(cfg["pg19"],out)
    old=old_meta(cfg["old"])
    report={"study":cfg["study"],"metadata_plan_sha256":digest(path.read_bytes()),
            "program_sha256":digest(Path(__file__).read_bytes()),"pg19":pg,"old":old,
            "native_book_or_parquet_bodies_downloaded_or_opened":False,
            "anchor_token_tapes_available_in_local_boundary":False,
            "raw_token_collision_and_old_document_capacity_still_required":True,
            "gpu_calls":0,"private_rows_exported":False}
    write(out/"metadata-receipt.json",report)
    print("E176 publisher metadata capacity and bounds checked without content or models.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
