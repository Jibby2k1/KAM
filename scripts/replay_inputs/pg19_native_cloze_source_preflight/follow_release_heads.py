"""Capture only known author-destination headers, never follow to archive payloads."""
from pathlib import Path
import json
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler,build_opener,Request

class Close(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None
client=build_opener(Close())
stage={
 "IBM BookTest author folder":"https://ibm.box.com/v/booktest-v1",
 "FAIR ParlAI CBT release archive":"https://dl.fbaipublicfiles.com/parlai/cbt/cbt.tar.gz",
}
rows={}
for label,url in stage.items():
    r=Request(url,method="HEAD",headers={"User-Agent":"KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"})
    try:
        with client.open(r,timeout=12) as answer:
            rows[label]={"official_destination":url,"status":answer.status,
                "content_type":answer.headers.get_content_type(),"announced_bytes":answer.headers.get("Content-Length"),
                "archive_body_read":False}
    except HTTPError as error:
        rows[label]={"official_destination":url,"status":error.code,
                     "redirect_url":error.headers.get("Location"),"archive_body_read":False}
    except (URLError,TimeoutError) as error:
        rows[label]={"official_destination":url,"failure_type":type(getattr(error,"reason",error)).__name__,
                     "archive_body_read":False}
with Path("fixed-author-release-heads.json").open("x") as f:
    json.dump(rows,f,indent=2,sort_keys=True)
    f.write("\n")
print({k:(v.get("status"),v.get("announced_bytes")) for k,v in rows.items()})
