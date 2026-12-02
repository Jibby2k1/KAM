"""Finish the exact E362 framing by substituting E367's successful length probe."""
from argparse import ArgumentParser
from datetime import datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import socket
import ssl
import time
from urllib.parse import urlsplit

import capture_metadata_e362 as metadata


E362_SAFE="2b20f9e84e24c1ef8830fb6cb5eb24e5c1378c07e5bcdc4e441bce692afe4155"
E367_SAFE="c6a555b6d0bce0e23f561ca2f7667db7c9ec66ab1f1b81e2155c20b64e7dc11c"
FIRST_LISTING="c9e6e178c9117f12e2004e16ea45cd6fcbd694582e17180c4f25bef65b880e80"
FIRST_RANGE_LENGTH=5601899
FIRST_RANGE_HASH="43fe9f0f4b5b57633b8148cb5afb7a821da4e133b158d07d831f33029e82aa8b"


def read(path,pin,cap):
    with path.open("rb") as stream:
        raw=stream.read(cap+1)
    metadata.require(0<len(raw)<=cap and sha256(raw).hexdigest()==pin,"inherited_pin_changed")
    return raw


def range_size(wire,cap):
    line=wire.line(cap,"range_header_cap")
    metadata.require(metadata.STATUS.fullmatch(line) is not None,"range_status")
    code=int(metadata.STATUS.fullmatch(line)[1])
    metadata.require(code==206,"range_ignored" if code==200 else "range_status")
    select={"content-range","content-length","content-type","content-encoding","transfer-encoding",
            "last-modified","etag","set-cookie","set-cookie2","refresh","location","content-location"}
    fields={}
    while True:
        left=cap-len(wire.raw)
        metadata.require(left>0,"range_header_cap")
        line=wire.line(left,"range_header_cap")
        if line==b"\r\n":
            break
        key,sep,value=line[:-2].partition(b":")
        metadata.require(sep and metadata.HEADER_NAME.fullmatch(key) is not None and
                         not any(c < 32 and c != 9 or c == 127 for c in value),"invalid_range_field")
        k=key.decode("ascii").lower()
        if k in select:
            metadata.require(k not in fields,"duplicate_range_field")
            fields[k]=value.decode("iso-8859-1").strip()
    metadata.require(not (set(fields)&{"set-cookie","set-cookie2","refresh","location","content-location"}) and
                     fields.get("content-encoding","identity").lower()=="identity" and
                     fields.get("content-type","").split(";")[0].strip().lower() in {"application/xml","text/xml"},
                     "range_media_or_alternate_destination")
    metadata.require(fields.get("transfer-encoding") is None and fields.get("content-length","1")=="1",
                     "noncanonical_range_length")
    found=re.fullmatch(r"bytes 0-0/([1-9][0-9]{0,7})",fields.get("content-range",""))
    metadata.require(found is not None,"unexpected_content_range")
    if "last-modified" in fields:
        date=parsedate_to_datetime(fields["last-modified"])
        metadata.require(isinstance(date,datetime) and date.tzinfo is not None,"range_last_modified")
    return fields,int(found[1])


def fetch_range(url,allowed,caps,budget,raw):
    parsed=urlsplit(url)
    metadata.require(url in allowed and parsed.netloc==metadata.HOST and parsed.scheme=="https" and
                     not parsed.query and not parsed.fragment,"unexpected_range_outbound")
    request=(f"GET {parsed.path} HTTP/1.1\r\nHost: {metadata.HOST}\r\nConnection: close\r\n"
             "Range: bytes=0-0\r\nAccept: text/xml, application/xml\r\nAccept-Encoding: identity\r\n\r\n").encode()
    deadline=time.monotonic()+25
    def arm(s):
        duration=deadline-time.monotonic()
        metadata.require(duration>0,"range_timeout")
        s.settimeout(duration)
    try:
        with socket.create_connection((metadata.HOST,443),timeout=15) as base:
            arm(base)
            with ssl.create_default_context().wrap_socket(base,server_hostname=metadata.HOST) as tls:
                tls.sendall(request)
                with tls.makefile("rb",buffering=0) as stream:
                    return range_size(metadata.Wire(stream,budget,raw,lambda:arm(tls)),caps["response_headers"])
    except OSError:
        raise metadata.Stop("range_transport") from None


def accept(listing,headers,length,caps):
    metadata.require(0<length<=caps["xml_body_each"] and metadata.size_range(listing["publisher_listed_size"],length) and
                     listing["publisher_listed_exact_size_if_numeric"] in (None,length),"listing_range_size_mismatch")
    return {**listing,"length_bytes":length,"content_type":headers["content-type"],
            "last_modified":headers.get("last-modified"),"entity_tag":headers.get("etag")}


def run(args):
    frame=json.loads(read(args.frame,metadata.FRAME_SHA,2**20))
    past=json.loads(read(args.parent/"transport.safe.json",E362_SAFE,4096))
    first_safe=json.loads(read(args.first/"transport.safe.json",E367_SAFE,4096))
    metadata.require(past["reason"]=="content-length" and first_safe["qualified_length_bytes"]==FIRST_RANGE_LENGTH
                     and first_safe["representation_body_read_bytes"]==0,"original_transport_scope_changed")
    caps=frame["byte_caps"]
    rows=metadata.phase_rows(frame,"commissioning")
    metadata.require(len(rows)==4,"only_exact_commissioning_roster_allowed")
    old=read(args.parent/"00-listing.private.http",FIRST_LISTING,caps["listing_response_body"])
    raw=bytearray()
    wire=metadata.Wire(BytesIO(old),metadata.Budget(caps["metadata_total"]),raw,lambda:None)
    _,body,_=metadata.receive(wire,"GET",caps)
    listing=metadata.listing_identity(body,rows[0])
    first_raw=read(args.first/"response.private.http",FIRST_RANGE_HASH,caps["response_headers"])
    first_wire=metadata.Wire(BytesIO(first_raw),metadata.Budget(caps["metadata_total"]),bytearray(),lambda:None)
    hdr,length=range_size(first_wire,caps["response_headers"])
    metadata.require(length==FIRST_RANGE_LENGTH and first_wire.raw==first_raw,"first_range_replay_mismatch")
    receipts=[accept(listing,hdr,length,caps)]
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    budget=metadata.Budget(caps["metadata_total"],past["metadata_response_bytes"]+len(first_raw))
    attempted=0
    reason=None
    for idx,row in enumerate(rows[1:],1):
        for kind in ("listing","range"):
            raw=bytearray()
            attempted+=1
            try:
                if kind=="listing":
                    _,body,_=metadata.transport("GET",row["listing"]["url"],caps,budget,raw)
                    listing=metadata.listing_identity(body,row)
                else:
                    url=row["xml_metadata"]["url"]
                    hdr,length=fetch_range(url,{x["xml_metadata"]["url"] for x in rows[1:]},caps,budget,raw)
                    entry=accept(listing,hdr,length,caps)
                    metadata.require(sum(x["length_bytes"] for x in receipts)+length<=caps["xml_body_total"],
                                     "declared_commissioning_size_cap")
                    receipts.append(entry)
            except (metadata.Stop,ValueError) as failure:
                reason=str(failure) if type(failure) is metadata.Stop else "metadata_decode"
            metadata.atomic_write(args.output/f"{idx:02d}-{kind}.private.http",raw)
            metadata.save(args.output/f"{idx:02d}-{kind}.private.json",
                          {"captured_utc":metadata.now(),"response_sha256":sha256(raw).hexdigest(),
                           "phase":kind,"package_id":row["package_id"],"completed":reason is None})
            if reason is not None:
                break
        if reason is not None:
            break
    result={"study":"kam-e368-annual-cfr-commissioning-lengths-v1","commissioning_only":True,
            "status":"metadata-qualified" if len(receipts)==4 and reason is None else "metadata-stopped",
            "reason":reason,"volume_metadata":receipts,"volume_count":len(receipts),
            "declared_total_xml_bytes":sum(x["length_bytes"] for x in receipts),
            "new_requests_attempted":attempted,"earlier_metadata_replayed":True,"metadata_total_bytes":budget.used,
            "volume_application_bytes_opened":0,"replication_requested":False,"redirects_followed":0}
    metadata.save(args.output/"transport.safe.json",result)
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for arg in ("frame","parent","first","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(parser.parse_args())
