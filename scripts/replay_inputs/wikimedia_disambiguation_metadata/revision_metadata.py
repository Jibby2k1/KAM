#!/usr/bin/env python3
"""Bounded, count-only exact-cutoff metadata feasibility."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


HERE = Path(__file__).resolve().parent
PLAN_SHA = "f23fbeb8372845b69beafebce39f47378d58f90cd6f5663ba6a9d072be1020e7"
KEYS = {"revid", "parentid", "size", "sha1", "timestamp"}
STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class Stop(Exception):
    """A bounded exit code with no response text, page or request URL."""


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def time_of(text):
    if not isinstance(text,str) or STAMP.fullmatch(text) is None:
        raise Stop("unexpected_timestamp_shape")
    try:
        return datetime.strptime(text,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise Stop("unparseable_timestamp") from exc


def read_bounded(fp, capacity, receipt, key, maximum):
    room = maximum-receipt[key]
    if room<=0:
        raise Stop("combined_body_cap")
    scope = min(capacity,room)
    data = fp.read(scope)
    receipt[key] += len(data)
    if len(data)==scope:
        raise Stop("response_body_cap")
    return data


def fetch(opener, pid, cutoff, plan, receipt):
    params = {**plan["fixed_params"],"pageids":str(pid),"rvstart":cutoff}
    req = Request(plan["api"]+"?"+urlencode(params),
                  headers={"User-Agent":plan["user_agent"],"Accept":"application/json","Accept-Encoding":"gzip"})
    cfg = plan["pacing"]
    body_limit = cfg["wire_and_decoded_response_caps_bytes"]
    try:
        with opener.open(req,timeout=cfg["timeout_seconds"]) as stream:
            if stream.status != 200 or stream.headers.get("Retry-After"):
                raise Stop("status_or_retry_instruction")
            if stream.headers.get("Content-Length") and stream.headers["Content-Length"].isdigit():
                if int(stream.headers["Content-Length"])>min(body_limit,cfg["combined_wire_cap_bytes"]-receipt["wire_body_bytes"]):
                    raise Stop("content_length_budget")
            wire = read_bounded(stream,body_limit,receipt,"wire_body_bytes",cfg["combined_wire_cap_bytes"])
            coding = stream.headers.get("Content-Encoding","").lower()
            if coding == "gzip":
                logical = gzip.GzipFile(fileobj=BytesIO(wire))
            elif coding in ("identity",""):
                logical = BytesIO(wire)
            else:
                raise Stop("unexpected_content_encoding")
            with logical as response:
                body = read_bounded(response,body_limit,receipt,"decoded_body_bytes",cfg["combined_decoded_cap_bytes"])
    except HTTPError as exc:
        code = exc.code
        exc.close()
        raise Stop(f"http_{code}") from None
    except URLError as exc:
        reason = exc.reason
        if isinstance(reason,PermissionError):
            raise Stop("local_permission_before_response") from None
        if type(reason).__name__ == "gaierror":
            raise Stop("dns_or_transport_unavailable") from None
        raise Stop("transport_unavailable") from None
    except (OSError,EOFError) as exc:
        raise Stop("transport_or_body_decode_failed") from None
    try:
        return json.loads(body)
    except (UnicodeError,ValueError) as exc:
        raise Stop("response_not_json") from None


def metadata(payload, pid, cutoff):
    if not isinstance(payload,dict):
        raise Stop("unexpected_json_shape")
    if "error" in payload or "errors" in payload or "warnings" in payload:
        item = payload.get("error")
        code = item.get("code") if isinstance(item,dict) else None
        raise Stop(code if code in {"maxlag","ratelimited","readonly"} else "unexpected_api_instruction")
    query = payload.get("query")
    rows = query.get("pages") if isinstance(query,dict) else None
    if not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0],dict):
        raise Stop("unexpected_page_count")
    single = rows[0]
    if any(key in single for key in ("missing","invalid")):
        if single.get("revisions"):
            raise Stop("missing_row_has_revisions")
        return "missing_page",None
    if single.get("pageid")!=pid or single.get("ns")!=0:
        raise Stop("unstable_page_or_namespace")
    if set(single)-{"title","pageid","ns","revisions"}:
        raise Stop("unexpected_page_fields")
    revs = single.get("revisions",[])
    if not isinstance(revs,list) or len(revs)>1:
        raise Stop("unexpected_revision_count")
    if not revs:
        return "no_revision_at_cutoff",None
    rev = revs[0]
    if not isinstance(rev,dict) or set(rev)-KEYS-{"sha1hidden","sizehidden","texthidden","suppressed"}:
        raise Stop("out_of_scope_revision_fields")
    moment = time_of(rev["timestamp"]) if "timestamp" in rev else None
    if moment is not None and moment>time_of(cutoff):
        raise Stop("revision_after_cutoff")
    if set(rev)!=KEYS:
        return "hidden_or_incomplete_fields",None
    if any(type(rev[k]) is not int for k in ("revid","parentid","size")) or rev["revid"]<=0 or min(rev["parentid"],rev["size"])<0:
        raise Stop("invalid_revision_identifiers_or_size")
    if not isinstance(rev["sha1"],str) or re.fullmatch(r"[0-9a-f]{40}",rev["sha1"]) is None:
        raise Stop("invalid_revision_hash_shape")
    return "complete_record",(moment,rev["revid"],rev["size"],rev["sha1"])


def add_pair(row,records):
    if any(r is None for r in records):
        row["incomplete_pairs"] += 1
        return
    a,b = records
    if a[0]>b[0]:
        raise Stop("cutoff_pair_timestamp_order")
    if a[1]==b[1] and a!=b:
        raise Stop("same_revision_inconsistent_metadata")
    if a[3]==b[3] and a[2]!=b[2]:
        raise Stop("identical_hash_inconsistent_size")
    row["complete_pairs"] += 1
    row["different_revision_id_pairs"] += a[1]!=b[1]
    row["different_visible_sha1_pairs"] += a[3]!=b[3]
    row["different_byte_size_pairs"] += a[2]!=b[2]
    row["same_revision_consistency_pairs"] += a[1]==b[1]


def pinned_plan():
    raw = (HERE/"revision-metadata-protocol.json").read_bytes()
    assert sha256(raw).hexdigest()==PLAN_SHA
    plan = json.loads(raw)
    raw_cat = (HERE/"category.json").read_bytes()
    assert sha256(raw_cat).hexdigest()==plan["input_sha256"]
    rows = json.loads(raw_cat)["query"]["categorymembers"]
    assert len(rows)==25 and all(r["ns"]==0 for r in rows)
    exact = [row["pageid"] for row in rows[:12]]
    assert len(set(exact))==12 and all(type(i) is int and i>0 for i in exact)
    assert len(plan["cohorts"])==2 and all(time_of(a)<time_of(b) for a,b in plan["cohorts"].values())
    return plan,exact


def self_check(plan):
    t0,t1 = plan["cohorts"]["early"]
    pid = 997
    def payload(date,idx,size,sha):
        return {"query":{"pages":[{"pageid":pid,"ns":0,"title":"synthetic", "revisions":[{
            "revid":idx,"parentid":max(0,idx-1),"sha1":sha,"size":size,"timestamp":date}]}]}}
    left = metadata(payload(t0,1,100,"0"*40),pid,t0)[1]
    right = metadata(payload(t1,2,103,"1"*40),pid,t1)[1]
    counts = Counter()
    add_pair(counts,(left,right))
    add_pair(counts,(left,left))
    add_pair(counts,(left,None))
    assert counts==Counter(complete_pairs=2,different_revision_id_pairs=1,different_visible_sha1_pairs=1,
                           different_byte_size_pairs=1,same_revision_consistency_pairs=1,incomplete_pairs=1)
    try:
        metadata(payload(t1,2,103,"1"*40),pid,t0)
    except Stop as exc:
        assert str(exc)=="revision_after_cutoff"
    else:
        raise AssertionError("fixture after cutoff must stop")


def audit(plan,pids):
    self_check(plan)
    opener = build_opener(RejectRedirect())
    stats = {tag:Counter(pages_planned=6,attempts=0,decoded_responses=0,complete_records=0,complete_pairs=0,
                         different_revision_id_pairs=0,different_visible_sha1_pairs=0,different_byte_size_pairs=0,
                         same_revision_consistency_pairs=0,incomplete_pairs=0) for tag in plan["cohorts"]}
    receipt = {"wire_body_bytes":0,"decoded_body_bytes":0}
    stopped = None
    finished=None
    try:
        for i,pid in enumerate(pids):
            group = "early" if i%2==0 else "late"
            row=stats[group]
            records=[]
            for cutoff in plan["cohorts"][group]:
                if finished is not None:
                    sleep(max(0., plan["pacing"]["min_seconds_from_previous_request_end"]-(monotonic()-finished)))
                if sum(c["attempts"] for c in stats.values())>=plan["pacing"]["maximum_attempts"]:
                    raise Stop("attempt_cap")
                row["attempts"]+=1
                data=fetch(opener,pid,cutoff,plan,receipt)
                row["decoded_responses"]+=1
                status,parsed=metadata(data,pid,cutoff)
                row["complete_records" if status=="complete_record" else status]+=1
                records.append(parsed)
                finished=monotonic()
            add_pair(row,records)
    except Stop as exc:
        stopped=str(exc)
    met = (stopped is None and sum(s["attempts"] for s in stats.values()) == 24 and
           all(s["complete_pairs"]>=5 and s["different_visible_sha1_pairs"]>=2 for s in stats.values()))
    return {"protocol":plan["protocol"],"protocol_sha256":PLAN_SHA,"input_sha256":plan["input_sha256"],
            "runner_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"fixture_gate_passed":True,
            "source_metadata_advance_gate":met,"stop_code":stopped,"stage":"revision metadata only",
            "attempts_total":sum(s["attempts"] for s in stats.values()),"responses_by_cohort":stats,
            "data_transfer":receipt,"content_requests":0,"raw_response_rows_written":0,
            "notes":"A hash difference is evidence of different source bytes, not a verified alias or direct-link change."}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","run"))
    parser.add_argument("--aggregate",type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("active assertions required")
    plan,pids=pinned_plan()
    if args.action=="check":
        self_check(plan)
        print("Verified the fixed sample and sterile metadata parser fixture independent of API responses.")
    else:
        if args.aggregate is None or args.aggregate.exists():
            parser.error("run requires a fresh aggregate destination")
        # Reserve the exact output before issuing any request so a given run cannot be silently overwritten.
        with args.aggregate.open("x") as out:
            out.write(json.dumps(audit(plan,pids),sort_keys=True,indent=2,allow_nan=False)+"\n")
