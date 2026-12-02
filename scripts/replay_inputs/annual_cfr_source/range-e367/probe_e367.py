"""A fixed one-range, headers-only diagnostic for E362's first URL."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import socket
import ssl


HOST="www.govinfo.gov"
TARGET="/bulkdata/CFR/2021/title-13/CFR-2021-title13-vol1.xml"
PARENT="2b20f9e84e24c1ef8830fb6cb5eb24e5c1378c07e5bcdc4e441bce692afe4155"
LATEST=b"Wed, 25 Jan 2023 01:31:14 GMT"
CAP=16*1024
REQUEST=(f"GET {TARGET} HTTP/1.1\r\nHost: {HOST}\r\nRange: bytes=0-0\r\n"
         "Accept: application/xml, text/xml\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n").encode()


def read_header(stream):
    raw=bytearray()
    while len(raw)<CAP:
        char=stream.read(1)
        if not char:
            break
        raw.extend(char)
        if raw.endswith(b"\r\n\r\n"):
            return bytes(raw),True
    return bytes(raw),False


def classify(raw,complete):
    if not complete:
        return None,None,"incomplete_header_or_cap"
    status,*lines=raw[:-4].split(b"\r\n")
    match=re.fullmatch(rb"HTTP/1\.[01] ([1-5][0-9]{2})(?: [\x20-\x7e]*)?",status)
    if not match:
        return None,None,"invalid_status_line"
    code=int(match[1])
    if code!=206:
        return code,None,"ignored_range" if code==200 else "unexpected_status"
    allow={b"content-encoding",b"content-range",b"content-type",b"content-length",
           b"last-modified",b"location",b"content-location",b"refresh",b"set-cookie",b"set-cookie2"}
    fields={}
    for line in lines:
        key,sep,value=line.partition(b":")
        key=key.lower()
        if not sep or not re.fullmatch(rb"[!#$%&'*+.^_`|~0-9a-z-]+",key):
            return code,None,"invalid_header"
        if key in allow:
            if key in fields:
                return code,None,"duplicate_relevant_header"
            fields[key]=value.strip()
    if set(fields)&{b"location",b"content-location",b"refresh",b"set-cookie",b"set-cookie2"}:
        return code,None,"alternate_location_or_cookie"
    media=fields.get(b"content-type",b"").split(b";",1)[0].strip().lower()
    if media not in (b"text/xml",b"application/xml") or fields.get(b"content-encoding",b"identity").lower()!=b"identity":
        return code,None,"encoding_or_media"
    selected=re.fullmatch(rb"bytes 0-0/([1-9][0-9]{0,7})",fields.get(b"content-range",b""))
    if not selected or not 1<=int(selected[1])<=8*1024*1024:
        return code,None,"content_range"
    if fields.get(b"content-length",b"1")!=b"1":
        return code,None,"content_length"
    if fields.get(b"last-modified",LATEST)!=LATEST:
        return code,None,"last_modified_changed"
    return code,int(selected[1]),None


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    data=args.prior.read_bytes()
    if sha256(data).hexdigest()!=PARENT or json.loads(data)["reason"]!="content-length":
        raise ValueError("parent_scope_changed")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    raw=b""
    try:
        with socket.create_connection((HOST,443),timeout=12) as link:
            with ssl.create_default_context().wrap_socket(link,server_hostname=HOST) as verified:
                verified.sendall(REQUEST)
                with verified.makefile("rb",buffering=0) as stream:
                    raw,complete=read_header(stream)
        code,length,reason=classify(raw,complete)
    except OSError:
        code,length,reason=None,None,"tls_or_transport_stop"
    with (args.output/"response.private.http").open("xb") as stream:
        stream.write(raw)
    safe={"study":"kam-e367-annual-cfr-range-metadata-v1","parent_metadata_sha256":PARENT,"http_status":code,
          "headers_read_bytes":len(raw),"representation_body_read_bytes":0,"registered_requests_attempted":1,
          "qualified_length_bytes":length,"reason":reason,"redirects_followed":0}
    with (args.output/"transport.safe.json").open("x") as stream:
        json.dump(safe,stream,sort_keys=True,separators=(",",":"))
        stream.write("\n")
    print(json.dumps(safe,sort_keys=True))


if __name__=="__main__":
    main()
