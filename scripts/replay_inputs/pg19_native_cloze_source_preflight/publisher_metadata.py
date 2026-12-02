"""Fetch only pinned author Git metadata and GCS object metadata for an E205 census."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha1,sha256
from pathlib import Path
from urllib.error import HTTPError,URLError
from urllib.request import Request,HTTPRedirectHandler,build_opener
from urllib.parse import urlencode
import json
import re

COMMIT="b0e1f2925359688af19f8784c23c3deeda52d3ea"
API="https://api.github.com/repos/google-deepmind/pg19"
GOOGLE="https://storage.googleapis.com/storage/v1/b/deepmind-gutenberg/o"
AGENT="KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"
CAP=28_000_000

class Closed(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def require(ok,why):
    if not ok:
        raise ValueError(why)

class Capture:
    def __init__(self):
        self.client=build_opener(Closed())
        self.consumed=0
        self.ledger=[]
    def response(self,label,url,local_cap,json_content=True):
        with self.client.open(Request(url,headers={"User-Agent":AGENT,"Accept-Encoding":"identity"}),timeout=15) as r:
            require(r.status==200 and r.geturl()==url,"published-source-host-not-attested")
            limit=min(local_cap,CAP-self.consumed)
            length=r.headers.get("Content-Length")
            require(limit>0 and (length is None or int(length)<=limit),"publisher metadata byte cap")
            if json_content:
                require(r.headers.get_content_type()=="application/json","Wrong official metadata API type")
            raw=r.read(limit)
            require(bool(raw) and (len(raw)<limit or (length is not None and len(raw)==int(length))),"metadata byte cap reached")
        self.consumed+=len(raw)
        self.ledger.append({"source_class":label,"bytes":len(raw),"whole_response_sha256":sha256(raw).hexdigest()})
        return json.loads(raw) if json_content else raw

def save(p,raw):
    with p.open("xb") as f:
        f.write(raw)
    p.chmod(0o600)

def packed(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()

def main(out):
    import csv
    import io
    out.mkdir(mode=0o700)
    c=Capture()
    info={}
    failure=None
    try:
        git=c.response("pg19-exact-commit",API+f"/git/commits/{COMMIT}",20_000)
        require(git["sha"]==COMMIT,"publisher repo revision absent")
        tree=git["tree"]["sha"]
        namespace=c.response("pg19-exact-tree",API+f"/git/trees/{tree}",100_000)["tree"]
        row=next((x for x in namespace if x.get("path")=="metadata.csv" and x.get("type")=="blob"),None)
        require(row and 0<row["size"]<=4_000_000,"fixed publisher metadata.csv object missing or too large")
        url="https://raw.githubusercontent.com/google-deepmind/pg19/"+COMMIT+"/metadata.csv"
        raw=c.response("pg19-title-date-metadata-only",url,4_000_000,False)
        require(len(raw)==row["size"] and sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==row["sha"],
                "publisher Git blob identity or metadata bytes differ")
        save(out/"author-metadata-private.csv",raw)
        csvrows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
        info["author_bibliographic_file"]={"repo_commit":COMMIT,"git_tree_sha":tree,"git_blob_sha":row["sha"],
              "complete_metadata_csv_sha256":sha256(raw).hexdigest(),"row_count":len(csvrows),
              "field_count_histogram":dict(Counter(len(y) for y in csvrows))}
        for split,n,limit in (("train",28602,29),("validation",50,1),("test",100,1)):
            by_name={}
            cursor=None
            for phase in range(limit):
                query=dict(prefix=split+"/",maxResults="1000",
                           fields="items(name,size,md5Hash,generation),nextPageToken")
                if cursor:
                    query["pageToken"]=cursor
                data=c.response("pg19-publisher-list-"+split,GOOGLE+"?"+urlencode(query),500_000)
                for x in data["items"]:
                    require(set(x)=={"name","size","md5Hash","generation"} and x["name"] not in by_name and
                      re.fullmatch(split+r"/[0-9]+\.txt",x["name"]) and x["size"].isdigit() and
                      x["generation"].isdigit() and re.fullmatch(r"[a-zA-Z0-9+/]{22}==",x["md5Hash"]),
                      "publisher object identity, checksum or byte structure changed")
                    by_name[x["name"]]=x
                tail=data.get("nextPageToken")
                if not tail:
                    break
                require(tail!=cursor,"publisher metadata cursor repeated")
                cursor=tail
            require(not tail and len(by_name)==n,"official source object census incomplete")
            rows=sorted(by_name.values(),key=lambda x:x["name"])
            computed=packed(rows)
            save(out/f"author-{split}-objects-private.json",computed)
            info[split]={"objects":n,"metadata_sha256":sha256(computed).hexdigest(),
                 "size_band_150k_300k":sum(150000<=int(x["size"])<=300000 for x in rows)}
    except HTTPError as e:
        failure="official-metadata-http-"+str(e.code)
    except (URLError,TimeoutError) as e:
        failure="official-metadata-transport-"+type(getattr(e,"reason",e)).__name__
    except (ValueError,KeyError) as e:
        failure=str(e) if isinstance(e,ValueError) else "publisher-metadata-fields-missing"
    report={"protocol":"e205-pg19-author-metadata-only-v1","status":"complete" if failure is None else failure,
        "authority_observed_utc":datetime.now(timezone.utc).isoformat(),"publisher_receipts":info,
        "total_author_metadata_response_bytes":c.consumed,"page_response_commitments":c.ledger,
        "prior_model_scoring_or_asset_opened":False,"book_or_benchmark_archive_body_opened":False}
    save(out/"author-metadata-receipt.json",packed(report))
    print({k:v for k,v in report.items() if k in ("status","total_author_metadata_response_bytes","publisher_receipts")})

if __name__=="__main__":
    main(Path("author-metadata-v1"))
