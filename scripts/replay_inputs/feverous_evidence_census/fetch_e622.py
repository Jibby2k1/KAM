"""Fetch one origin-pinned public validation object into local private storage."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import ssl
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import build_opener, HTTPSHandler, HTTPRedirectHandler, Request

from census_e622 import SOURCE_SIZE, SOURCE_ETAG, LAST_MODIFIED, SOURCE_URL, digest, need, stage, write


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("e622-exact-origin-no-redirect")


def fetch(a):
    stage(a.stage_sha256)
    target=a.output
    need(target.is_absolute() and target.parent.resolve(strict=True)==target.parent
         and not target.parent.stat().st_mode&0o077 and not target.exists(),"fresh-private-target")
    opener=build_opener(NoRedirect(),HTTPSHandler(context=ssl.create_default_context()))
    header={"Accept-Encoding":"identity","If-Match":SOURCE_ETAG}
    with opener.open(Request(SOURCE_URL,headers=header),timeout=35) as response:
        need(response.status==200 and response.geturl()==SOURCE_URL,"direct-original-file")
        expected={"ETag":SOURCE_ETAG,"Content-Length":str(SOURCE_SIZE),"Last-Modified":LAST_MODIFIED,
                  "Content-Type":"application/x-www-form-urlencoded; charset=utf-8"}
        need(all(response.headers.get_all(k)==[v] for k,v in expected.items()) and
             response.headers.get("Content-Encoding","identity")=="identity" and
             "Content-Range" not in response.headers,"pinned-origin-headers")
        raw=response.read(SOURCE_SIZE+1)
    need(len(raw)==SOURCE_SIZE,"exact-original-validation-length")
    receipt={"stage_sha256":a.stage_sha256,"source_url":SOURCE_URL,"role":"original-validation",
             "etag":SOURCE_ETAG,"last_modified":LAST_MODIFIED,"bytes":SOURCE_SIZE,"body_sha256":digest(raw)}
    stamp=(json.dumps(receipt,sort_keys=True,separators=(",",":"))+"\n").encode("utf-8")
    with TemporaryDirectory(prefix=".e622-validated-",dir=target.parent) as temp:
        folder=Path(temp)/"complete"
        folder.mkdir(mode=0o700)
        write(folder/"validation.private.jsonl",raw)
        write(folder/"transport.safe.json",stamp)
        need(not target.exists() and not target.is_symlink(),"fresh-private-final-target")
        os.rename(folder,target)
    return digest(stamp)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--stage-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    try:
        print(fetch(p.parse_args()))
    except (ValueError,OSError,URLError):
        raise SystemExit("e622-pinned-origin-capture-stop") from None


if __name__=="__main__":
    main()
