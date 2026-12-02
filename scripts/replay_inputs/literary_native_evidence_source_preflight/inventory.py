"""Bounded owner-authorized Git metadata transport. No story or annotation endpoint exists here."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha1, sha256
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, HTTPRedirectHandler, build_opener


SOURCES = {
    "litbank": ("dbamman/litbank", ("README.md",)),
    "pdnc": ("Priya22/project-dialogism-novel-corpus", ("ReadMe.md", "PDNC-Author-Index.csv", "PDNC-Novel-Index.csv")),
}
LIMIT = 250_000
AGENT = "KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"


def check(value, failure):
    if not value:
        raise ValueError(failure)


def hexsha(s, n=40):
    return type(s) is str and len(s) == n and set(s) <= set("0123456789abcdef")


def write(path, value):
    raw = (json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    with path.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class Capture:
    def __init__(self, used=0):
        self.used = used
        self.client = build_opener(NoRedirect())
        self.ledger = []

    def get(self,url,category,limit,expect_json):
        bound = min(limit,LIMIT-self.used)
        check(bound>0,"Publisher metadata limit consumed")
        req = Request(url,headers={"User-Agent":AGENT,"Accept-Encoding":"identity"})
        with self.client.open(req,timeout=20) as response:
            length = response.headers.get("Content-Length")
            check(response.status == 200 and response.geturl() == url and
                  (length is None or 0 < int(length) <= bound),"Response too large or source changed")
            if expect_json:
                check(response.headers.get_content_type()=="application/json","Expected official Git object JSON")
            raw = response.read(bound)
            check(0<len(raw) and (len(raw)<bound if length is None else len(raw)==int(length)),
                  "Incomplete or capped official metadata response")
        self.used += len(raw)
        self.ledger.append({"source_class":category,"bytes":len(raw),"sha256":sha256(raw).hexdigest()})
        return json.loads(raw) if expect_json else raw


def discover(out, protocol):
    c = Capture()
    result = {}
    for field,(repo,allow) in SOURCES.items():
        base = f"https://api.github.com/repos/{repo}/git"
        ref = c.get(base+"/ref/heads/master",field+"-ref",20_000,True)
        commit = ref["object"]["sha"]
        check(ref["ref"]=="refs/heads/master" and ref["object"]["type"]=="commit" and hexsha(commit),"Wrong branch ref")
        pin = c.get(base+"/commits/"+commit,field+"-commit",30_000,True)
        tree = pin["tree"]["sha"]
        check(pin["sha"]==commit and hexsha(tree),"Wrong publisher Git commit or root tree object")
        root = c.get(base+"/trees/"+tree,field+"-root-tree",60_000,True)
        check(root["sha"]==tree and root["truncated"] is False,"Wrong or incomplete publisher root tree")
        objects = {r["path"]:{"git_blob_sha1":r["sha"],"bytes":r["size"]}
                   for r in root["tree"] if r["path"] in allow and r["type"]=="blob"}
        check(set(objects)==set(allow) and all(hexsha(x["git_blob_sha1"]) and 0<x["bytes"]<=60_000
                  for x in objects.values()),"Missing or unbounded exact metadata blob")
        result[field]={"repository":repo,"commit_sha1":commit,"root_tree_sha1":tree,"allowlisted_blobs":objects}
    check(len(c.ledger)==6 and c.used+sum(x["bytes"] for r in result.values() for x in r["allowlisted_blobs"].values())<=LIMIT,
          "Total prospective metadata byte budget exceeded")
    rc = {"study":"e221-owner-metadata-pointers-v1","observed_utc":datetime.now(timezone.utc).isoformat(),
          "prospective_sha256":protocol,"projected_all_body_bytes_cap":LIMIT,"closed_before_bibliographic_blob_fetch":True,
          "live_metadata_bytes":c.used,"response_pins":c.ledger,"publishers":result}
    print(write(out,rc))


def capture(pointer,pin,to,protocol):
    raw=pointer.read_bytes()
    check(sha256(raw).hexdigest()==pin,"Pointer changed after root object freeze")
    meta=json.loads(raw)
    check(meta["closed_before_bibliographic_blob_fetch"] is True and meta["prospective_sha256"]==protocol,
          "No exact frozen discovery protocol")
    c=Capture(meta["live_metadata_bytes"])
    to.mkdir(mode=0o700)
    for field,(repo,allow) in SOURCES.items():
        owner=meta["publishers"][field]
        check(owner["repository"]==repo and hexsha(owner["commit_sha1"]) and
              set(owner["allowlisted_blobs"])==set(allow),"Wrong frozen metadata authorities")
        for path in allow:
            obj=owner["allowlisted_blobs"][path]
            url=f"https://raw.githubusercontent.com/{repo}/{owner['commit_sha1']}/{path}"
            raw=c.get(url,field+"-"+path,obj["bytes"]+1,False)
            check(len(raw)==obj["bytes"] and sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==obj["git_blob_sha1"],
                  "Publisher metadata does not match Git blob")
            path=to/(field+"-"+path)
            with path.open("xb") as f:
                f.write(raw)
            path.chmod(0o600)
    check(len(c.ledger)==4,"Wrong bibliographic object denominator")
    rc={"study":"e221-bibliographic-bodies-only-v1","observed_utc":datetime.now(timezone.utc).isoformat(),
        "pointer_sha256":pin,"prospective_sha256":protocol,"total_authority_bytes":c.used,
        "bibliographic_response_pins":c.ledger,"story_text_or_annotation_bodies_opened":False}
    print(write(to/"capture-receipt.json",rc))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="cmd",required=True)
    discover_p=cmd.add_parser("discover")
    discover_p.add_argument("output",type=Path)
    capture_p=cmd.add_parser("capture")
    capture_p.add_argument("pointer",type=Path)
    capture_p.add_argument("pointer_sha256")
    capture_p.add_argument("private",type=Path)
    args=p.parse_args()
    protocol=sha256(Path(__file__).with_name("PROSPECTIVE.md").read_bytes()).hexdigest()
    try:
        if args.cmd=="discover":
            discover(args.output,protocol)
        else:
            capture(args.pointer,args.pointer_sha256,args.private,protocol)
    except HTTPError as err:
        raise SystemExit(f"Publisher metadata HTTP {err.code}") from None
    except (URLError,TimeoutError) as err:
        raise SystemExit(f"Publisher metadata transport failed: {type(getattr(err,'reason',err)).__name__}") from None
