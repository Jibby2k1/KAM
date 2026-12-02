"""Capture precisely the four metadata-qualified publisher bodies for owner-local use."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPSConnection, HTTPException
import json
import os
from pathlib import Path
import ssl
from time import monotonic


HOST = "www.govinfo.gov"
METADATA = "3ce1fb61e7c5e6bd3c372904089f2070cb832a44d9a070f084153d31bb31db55"
ROSTER = [("2021","13",5601899),("2022","13",5541056),("2021","16",3990733),("2022","16",4152316)]
TOTAL = 19286004
OBJECT_CAP = 8*1024*1024
HEADER_CAP = 16*1024


class Stop(ValueError):
    pass


def need(condition, reason):
    if not condition:
        raise Stop(reason)


def validate_headers(status, pairs, expected, modified):
    need(status == 200, "unexpected_status_no_redirect_followed")
    headers = {}
    seen = {"content-type","content-encoding","content-length","transfer-encoding","last-modified","etag"}
    blocked = {"location","refresh","set-cookie","set-cookie2","content-range","content-location"}
    need(sum(len(k)+len(v)+4 for k,v in pairs) <= HEADER_CAP, "metadata_header_cap")
    for k,v in pairs:
        k=k.lower()
        need(k not in blocked, "redirect_state_or_range")
        if k in seen:
            need(k not in headers, "ambiguous_content_field")
            headers[k]=v.strip()
    media=headers.get("content-type","").split(";",1)[0].lower()
    need(media in {"application/xml","text/xml"} and headers.get("content-encoding","identity").lower()=="identity",
         "non_xml_or_encoded_representation")
    need(headers.get("last-modified") == modified, "publisher_version_metadata_changed")
    clen=headers.get("content-length")
    transfer=headers.get("transfer-encoding")
    need((transfer is None or transfer.lower()=="chunked") and
         (clen is None or (clen==str(expected) and transfer is None)), "ambiguous_or_mismatched_framing")
    return headers


def body_exact(response, expected, output, refresh):
    received=0
    state=sha256()
    while received<expected:
        refresh()
        data=response.read(min(32768,expected-received))
        need(data, "incomplete_body")
        received+=len(data)
        output.write(data)
        state.update(data)
    refresh()
    need(not response.read(1), "excess_body")
    output.flush()
    return received,state.hexdigest()


def acquire(root,record,edition,expected):
    path=f"/bulkdata/CFR/{edition[0]}/title-{edition[1]}/{record['edition_id']}.xml"
    # Each exact URL derives only from the constant roster and pinned metadata.
    conn=HTTPSConnection(HOST,timeout=18,context=ssl.create_default_context())
    deadline=monotonic()+90
    temp=root/(record["edition_id"]+".incomplete")
    created=False
    try:
        conn.request("GET",path,headers={"Accept":"application/xml,text/xml","Accept-Encoding":"identity",
                                         "User-Agent":"KAM-E369-source-research/1","Connection":"close"})
        active_socket=conn.sock
        reply=conn.getresponse()
        fields=validate_headers(reply.status,reply.getheaders(),expected,record["last_modified"])
        need(fields.get("etag")==record.get("entity_tag"),"publisher_entity_tag_changed")
        def refresh():
            remaining=deadline-monotonic()
            need(remaining>0,"body_budget_time")
            if active_socket is not None:
                active_socket.settimeout(min(18,remaining))
        with temp.open("xb") as out:
            created=True
            count,digest=body_exact(reply,expected,out,refresh)
            os.fsync(out.fileno())
        temp.rename(root/(record["edition_id"]+".private.xml"))
        return {"edition_id":record["edition_id"],"bytes":count,"sha256":digest,
                "modified_field":fields["last-modified"],"capture_utc":datetime.now(timezone.utc).isoformat()}
    finally:
        conn.close()
        if created and temp.exists():
            temp.unlink()


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--metadata",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    data=args.metadata.read_bytes()
    need(sha256(data).hexdigest()==METADATA,"exact_E368_metadata_changed")
    previous=json.loads(data)
    need(previous["status"]=="metadata-qualified" and previous["declared_total_xml_bytes"]==TOTAL
         and previous["volume_count"]==4 and previous["commissioning_only"] is True
         and previous["volume_application_bytes_opened"]==0 and previous["replication_requested"] is False,
         "inherited_scope_not_qualified")
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    checked=[]
    reason=None
    count=0
    for item,rec in zip(ROSTER,previous["volume_metadata"],strict=True):
        y,title,size=item
        need(rec["edition_id"]==f"CFR-{y}-title{title}-vol1" and rec["length_bytes"]==size and size<=OBJECT_CAP
             and sum(x["bytes"] for x in checked)+size<=TOTAL,"exact_object_roster_changed")
        count+=1
        try:
            checked.append(acquire(args.output,rec,item,size))
        except (HTTPException,OSError):
            reason="transport_or_framing_stopped"
        except Stop as fail:
            reason=str(fail)
        if reason is not None:
            break
    safe={"study":"kam-e369-annual-cfr-body-custody-v1","metadata_sha256":METADATA,
          "status":"all_four_body_commitments_verified" if len(checked)==4 else "incomplete_body_custody",
          "reason":reason,"requests_attempted":count,"verified_volumes":checked,"redirects_followed":0,
          "verified_total_xml_bytes":sum(x["bytes"] for x in checked),"official_replication_requested":False,
          "content_released_or_parsed":False}
    with (args.output/"transport.safe.json").open("x") as stream:
        json.dump(safe,stream,sort_keys=True,separators=(",",":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(safe,sort_keys=True))


if __name__=="__main__":
    main()
