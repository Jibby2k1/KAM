"""Tiny source-authority headers only. Never request a book or cloze archive body."""
from datetime import datetime,timezone
from hashlib import sha256
from urllib.error import HTTPError,URLError
from urllib.request import Request,build_opener,HTTPRedirectHandler
from pathlib import Path
import json

AGENT="KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"
URLS={
 "pg19-repository-head":("GET","https://api.github.com/repos/google-deepmind/pg19/git/ref/heads/master"),
 "booktest-author-shortlink":("HEAD","https://ibm.biz/booktest-v1"),
 "cbt-author-format-archive":("HEAD","https://parl.ai/downloads/cbt/cbt.tar.gz"),
 "gutenberg-official-catalog":("HEAD","https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv")
}
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None
client=build_opener(NoRedirect())
seen={}
for name,(method,url) in URLS.items():
    d={"method":method,"url":url}
    try:
        r=Request(url,method=method,headers={"User-Agent":AGENT,"Accept-Encoding":"identity"})
        with client.open(r,timeout=12) as answer:
            d.update(status=answer.status,content_type=answer.headers.get_content_type(),
                     announced_bytes=answer.headers.get("Content-Length"))
            if method=="GET":
                raw=answer.read(16_000)
                assert len(raw)<16_000 and answer.headers.get_content_type()=="application/json"
                response=json.loads(raw)
                d.update(git_commit_sha=response["object"]["sha"],response_sha256=sha256(raw).hexdigest(),
                         response_metadata_bytes=len(raw))
    except HTTPError as err:
        d.update(status=err.code,redirect_location=err.headers.get("Location"))
    except (URLError,TimeoutError) as err:
        d.update(reachable=False,failure_type=type(getattr(err,"reason",err)).__name__)
    seen[name]=d
with Path("endpoint-metadata.json").open("x") as f:
    json.dump({"study":"e205-documentary-transport-v1","observed_utc":datetime.now(timezone.utc).isoformat(),
               "authority_observations":seen,"archive_or_book_bodies_read":False},f,sort_keys=True,indent=2)
    f.write("\n")
print({n:(v.get("status"),v.get("announced_bytes")) for n,v in seen.items()})
