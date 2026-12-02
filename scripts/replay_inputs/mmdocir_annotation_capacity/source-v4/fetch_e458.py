"""Separately authorized one-object MMDocIR transfer; the generated tests use no network."""
from argparse import ArgumentParser
from contextlib import closing
import http.client
import os
from pathlib import Path
import signal
import ssl
from urllib.parse import urlsplit

import qualify_e458 as locked


def response_headers(status,pairs):
    # Retain only the fixed header envelope. Duplicate binding fields are preserved for refusal.
    selected=[f"HTTP/1.1 {status}"]
    selected.extend(f"{key.lower()}: {value}" for key,value in pairs if key.lower() in locked.BOUND_HEADERS)
    return ("\r\n".join(selected)+"\r\n\r\n").encode("ascii")


def take(connect,expected_bytes=locked.BODY_BYTES,etag=locked.GIT_BLOB):
    address=urlsplit(locked.URL)
    locked.need(address.scheme=="https" and address.hostname=="huggingface.co" and address.port is None
                and address.query==address.fragment=="","publisher-pinned-request-route")
    with closing(connect(address.hostname)) as conn:
        conn.request("GET",address.path,headers={"Accept-Encoding":"identity","Accept":"text/plain","Connection":"close"})
        response=conn.getresponse()
        headers=response_headers(response.status,response.getheaders())
        locked.header(headers,expected_bytes,etag)
        # Never consume more than the identity-framed fixed cap, plus one detection byte.
        body=response.read(expected_bytes+1)
        locked.need(len(body)==expected_bytes and locked.git_blob(body)==etag,"verified-single-object-length-and-git-blob")
    return headers,body


def write_private(path,value):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())


def expire(*_):
    raise locked.Stop("publisher-single-request-deadline")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--stage-sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        protocol=locked.stage(args.stage_sha256)
        out=args.output
        locked.need(out.is_absolute() and out.parent==out.parent.resolve() and not out.exists()
                    and not out.is_symlink(),"new-private-source-directory")
        previous=signal.signal(signal.SIGALRM,expire)
        signal.alarm(35)
        try:
            headers,raw=take(lambda host:http.client.HTTPSConnection(host,timeout=15,
                                                                    context=ssl.create_default_context()))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM,previous)
        out.mkdir(mode=0o700)
        write_private(out/"annotation.private.jsonl",raw)
        write_private(out/"transfer-headers.private.txt",headers)
        package={"study":locked.STUDY,"source_revision":locked.REVISION,"annotation_object":locked.ITEM,
                 "source_bytes":len(raw),"source_git_blob_sha1":locked.GIT_BLOB,"source_sha256":locked.digest(raw),
                 "stage_sha256":args.stage_sha256,"protocol_sha256":protocol,"payload_requests":1,
                 "redirects_followed":0,"carrier_opened":False,"safe_aggregate_only":True}
        print(locked.output(out/"transport.safe.json",package))
    except locked.Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError,ValueError,TypeError,http.client.HTTPException):
        raise SystemExit("publisher-single-annotation-request-or-custody-stop") from None


if __name__=="__main__":
    main()
