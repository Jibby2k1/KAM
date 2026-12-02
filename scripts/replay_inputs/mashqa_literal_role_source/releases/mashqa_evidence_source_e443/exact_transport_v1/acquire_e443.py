"""One exact, bounded publisher-archive transport. No ZIP member decompression in this phase."""
from argparse import ArgumentParser
from hashlib import sha256
from http.client import HTTPSConnection
import json
from pathlib import Path
import os
import ssl
from time import monotonic
from urllib.parse import parse_qs, urljoin, urlsplit

ROOT=Path(__file__).resolve().parent
FILE_ID="1RY_gWB4gaUPkW3w9WhIZAwxg5dzNFliK"
PIN="66c5b829d961a697fad4e2a6ecbb413cf1e2640fbf8b0962ec3ae9f5a55dea72"
SIZE=28117118
INITIAL=f"https://drive.google.com/uc?export=download&id={FILE_ID}"
ALLOWED={"drive.google.com":{"/uc"},"drive.usercontent.google.com":{"/download"}}


class Stop(ValueError):
    pass


def need(ok,why):
    if not ok:
        raise Stop(why)


def json_raw(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def check_route(url):
    p=urlsplit(url)
    vals=parse_qs(p.query,keep_blank_values=True)
    need(p.scheme=="https" and p.hostname in ALLOWED and p.netloc==p.hostname
         and p.path in ALLOWED[p.hostname] and not p.fragment and vals.get("id")==[FILE_ID],"redirect_not_exact_public_file")
    need(not any(k.lower() in ("acknowledgeabuse","confirm","resourcekey","login","access_token") for k in vals),
         "additional_consent_or_authorization_route")
    return p


def raw_write(path,data):
    fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"wb") as f:
        f.write(data)


def acquire(out, transport=HTTPSConnection):
    now=monotonic()
    url=INITIAL
    wire={"study":"kam-e443-author-archive-transport-v1","file_sha256_expected":PIN,
          "file_bytes_expected":SIZE,"bytes_read":0,"attempts":[],"native_members_decoded":0,
          "total_timeout_s":45,"request_timeout_s":12,"retries":0,"redirect_limit":1}
    part=out/"archive.partial.private"
    try:
        for turn in range(2):
            p=check_route(url)
            c=transport(p.hostname,timeout=min(12,45-(monotonic()-now)),context=ssl.create_default_context())
            try:
                c.request("GET",p.path+"?"+p.query,headers={"User-Agent":"KAM evidence research (exact publisher archive audit)",
                                                            "Accept-Encoding":"identity","Connection":"close"})
                r=c.getresponse()
                kind=(r.getheader("Content-Type") or "").split(";",1)[0].lower().strip()
                length=r.getheader("Content-Length")
                wire["attempts"].append({"service":p.hostname,"status":r.status,"mime_type":kind,
                                         "reported_content_length":length if length is not None and length.isdigit() else None})
                if r.status in (301,302,303,307,308):
                    need(turn==0 and r.getheader("Location"),"ordinary_exact_download_redirect_limit")
                    url=urljoin(url,r.getheader("Location"))
                    check_route(url)
                    continue
                need(r.status==200,"ordinary_download_status_not_200")
                need(kind in ("application/zip","application/x-zip-compressed","application/octet-stream"),
                     "ordinary_public_response_not_archive_media")
                need((r.getheader("Content-Encoding") or "identity")=="identity","unexpected_encoded_representation")
                need(length is None or (length.isdigit() and int(length)==SIZE),"different_archive_size_header")
                h=sha256()
                fd=os.open(part,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
                head=b""
                with os.fdopen(fd,"wb") as f:
                    while True:
                        need(monotonic()-now<45,"total_elapsed_overrun")
                        b=r.read(min(65536,SIZE+1-wire["bytes_read"]))
                        if not b:
                            break
                        if not head:
                            head=b[:4]
                            need(head==b"PK\x03\x04","publisher_media_magic_not_zip")
                        wire["bytes_read"]+=len(b)
                        need(wire["bytes_read"]<=SIZE,"archive_overrun")
                        f.write(b)
                        h.update(b)
                need(wire["bytes_read"]==SIZE and h.hexdigest()==PIN,"exact_publisher_archive_bytes_changed")
                part.rename(out/"mashqa_data.owner-private.zip")
                wire.update(status="archive_authenticated",sha256=h.hexdigest())
                break
            finally:
                c.close()
        need(wire.get("status")=="archive_authenticated","no_admitted_archive")
    except Stop as e:
        wire.update(status="transport-stop",failure=str(e))
    except (OSError,TimeoutError) as e:
        wire.update(status="transport-stop",failure=type(e).__name__,errno=getattr(e,"errno",None))
    if part.exists():
        part.unlink()
    wire["elapsed_s"]=monotonic()-now
    return wire


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    need(sha256((ROOT/"TRANSPORT.md").read_bytes()).hexdigest()=="a094ad45417d58f0415f4a2511010933d1454af0d53109fdae6e95aff09df94c",
         "transport_plan_changed")
    meta=json.loads((ROOT/"descriptor.safe.json").read_bytes())
    need(meta["official_file_id"]==FILE_ID and meta["expected_archive_sha256"]==PIN
         and meta["expected_archive_bytes"]==SIZE and meta["mime_type"]=="application/zip","archived_primary_descriptor_changed")
    args.output.mkdir(mode=0o700)
    report=acquire(args.output)
    raw=json_raw(report)
    raw_write(args.output/"transport.safe.json",raw)
    print(raw.decode(),end="")


if __name__=="__main__":
    main()
