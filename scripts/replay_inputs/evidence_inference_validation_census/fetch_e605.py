"""Acquire only five immutable author-table objects into local owner custody."""
from argparse import ArgumentParser
import os
from pathlib import Path
import ssl
from urllib.request import build_opener, HTTPSHandler, HTTPRedirectHandler, Request
from urllib.error import URLError

from census_e605 import REVISION, git_oid, need, registered


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("e605-redirect-outside-source-contract")


def fetch(args):
    _, roster=registered(args.stage_sha256)
    output=args.output
    need(output.is_absolute() and output.parent.resolve(strict=True)==output.parent
         and not output.parent.stat().st_mode&0o077 and not output.exists(), "new-owner-only-intake-root")
    output.mkdir(mode=0o700)
    opener=build_opener(NoRedirect(),HTTPSHandler(context=ssl.create_default_context()))
    for name, spec in sorted(roster.items()):
        target=output/name
        target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        uri=f"https://raw.githubusercontent.com/jayded/evidence-inference/{REVISION}/{name}"
        with opener.open(Request(uri,headers={"Accept-Encoding":"identity"}),timeout=20) as response:
            size=spec["size"]
            length=response.headers.get("Content-Length")
            need(response.status==200 and response.url==uri and
                 (length is None or length==str(size)) and
                 response.headers.get("Content-Encoding","identity")=="identity", "exact-host-and-body-length")
            body=response.read(size+1)
        need(len(body)==size and git_oid(body)==spec["git_blob_sha1"],"pinned-publisher-body-object")
        flags=os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW
        with os.fdopen(os.open(target,flags,0o600),"wb") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
    print("Five source tables authenticated into owner-only storage.")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--stage-sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    try:
        fetch(cli.parse_args())
    except (ValueError,URLError,OSError,KeyError) as error:
        print(str(error) if str(error).startswith("e605-") else "e605-pinned-intake-stop")
        raise SystemExit(1) from None


if __name__=="__main__":
    main()
