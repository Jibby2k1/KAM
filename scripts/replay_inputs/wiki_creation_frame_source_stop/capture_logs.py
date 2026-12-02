"""Read only fixed official English Wikipedia creation log prefixes."""
from argparse import ArgumentParser
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener


DAYS=("2026-02-12","2026-05-14","2026-08-13","2026-10-15")
BASE="https://en.wikipedia.org/w/api.php"
SALT="kam-e195-later-wikipedia-roster-v1"
AGENT="KAMSourceAuditBot/2.0 (https://github.com/Jibby2k1/KAM/issues)"
PREFIX=100
MAX_ATTEMPTS=260
MAX_BYTES=3_000_000
TOTAL_START=monotonic()
CLOCK=re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


class Stop(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None


def need(ok,message):
    if not ok:
        raise Stop(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(raw):
    return sha256(raw).hexdigest()


def serialize(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def exclusive(path,raw):
    with path.open("xb") as f:
        f.write(raw)
    path.chmod(0o600)


class Capture:
    def __init__(self,dest,prior_attempts=0,prior_bytes=0):
        self.dest=dest
        self.attempts=prior_attempts
        self.bytes=prior_bytes
        self.last=None
        self.records=[]
        self.client=build_opener(NoRedirect())

    def get(self,phase,params):
        req=dict(action="query",format="json",formatversion="2",maxlag="5",**params)
        url=BASE+"?"+urlencode(req)
        need(len(url)<=6000,"request-url-budget")
        sig=digest(url.encode())
        for retry in range(2):
            need(self.attempts<MAX_ATTEMPTS and self.bytes<MAX_BYTES,"metadata-envelope-budget-exhausted")
            if self.last is not None:
                sleep(max(0., 1-(monotonic()-self.last)))
            self.last=monotonic()
            self.attempts+=1
            started=utc()
            status=""
            try:
                request=Request(url,headers={"User-Agent":AGENT,"Accept":"application/json","Accept-Encoding":"identity"})
                with self.client.open(request,timeout=18) as answer:
                    status="http-"+str(answer.status)
                    need(answer.geturl()==url and answer.headers.get_content_type()=="application/json","unexpected-official-endpoint")
                    remaining=MAX_BYTES-self.bytes
                    length=answer.headers.get("Content-Length")
                    need(length is None or int(length)<=remaining,"response-content-length-budget")
                    raw=answer.read(remaining)
                    self.bytes+=len(raw)
                    need(bool(raw) and (len(raw)<remaining or (length is not None and len(raw)==int(length))),
                         "metadata-envelope-budget-exhausted")
                decoded=json.loads(raw)
                record={"phase":phase,"attempt":self.attempts,"request_sha256":sig,"response_sha256":digest(raw),
                        "received_bytes":len(raw),"http_status":status,"collected_utc":started}
                self.records.append(record)
                exclusive(self.dest/f"response-{self.attempts:03d}.json",raw)
                if "error" in decoded:
                    code=decoded["error"].get("code")
                    if code in {"maxlag","ratelimited","readonly"}:
                        raise Stop("publisher-backoff-"+code)
                    raise Stop("publisher-api-error")
                need("query" in decoded,"unexpected-publisher-api-envelope")
                return decoded
            except HTTPError as err:
                code=err.code
                self.records.append({"phase":phase,"attempt":self.attempts,"request_sha256":sig,
                                     "http_status":"http-"+str(code),"collected_utc":started})
                if code in (401,403,429) or err.headers.get("Retry-After"):
                    raise Stop("publisher-or-transport-stop-http-"+str(code)) from None
                if code not in (408,500,502,503,504) or retry:
                    raise Stop("official-http-error-"+str(code)) from None
            except (TimeoutError,URLError) as err:
                subtype=type(getattr(err,"reason",err)).__name__
                self.records.append({"phase":phase,"attempt":self.attempts,"request_sha256":sig,
                                     "error_type":subtype,"collected_utc":started})
                if subtype=="PermissionError" or retry:
                    raise Stop("official-transport-error-"+subtype) from None
            if not retry:
                sleep(2)
        raise Stop("official-transport-closed")


def typed_events(envelope,day):
    seq=envelope["query"].get("logevents")
    need(isinstance(seq,list),"missing-creation-log-array")
    exact=[]
    for item in seq:
        when=item.get("timestamp")
        key=item.get("logid")
        if not isinstance(when,str) or not CLOCK.fullmatch(when) or type(key) is not int or key<=0:
            raise Stop("malformed-order-fields-in-creation-log-prefix")
        if when[:10]!=day:
            continue
        need(item.get("ns")==0 and item.get("type")==item.get("action")=="create","wrong-official-creation-log-scope")
        need(not any(k in item for k in ("user","userid","comment","parsedcomment","text","content","params")),
             "unexpected-extra-log-data-fields")
        exact.append({k:item.get(k) for k in ("timestamp","logid","logpage","pageid","title")})
    return exact


def creation_day(capture,iso):
    next_day=(date.fromisoformat(iso)+timedelta(days=1)).isoformat()
    base=dict(list="logevents",leaction="create/create",lenamespace="0",ledir="newer",lelimit="101",
              lestart=iso+"T00:00:00Z",leend=next_day+"T00:00:00Z",leprop="ids|title|type|timestamp")
    more={}
    results={}
    for _ in range(4):
        obj=capture.get("creation-log-"+iso,{**base,**more})
        for row in typed_events(obj,iso):
            k=row["logid"]
            need(k not in results,"duplicate-literal-log-event")
            results[k]=row
        ordered=sorted(results.values(),key=lambda x:(x["timestamp"],x["logid"]))
        more=obj.get("continue",{})
        if not more or (len(ordered)>PREFIX and ordered[PREFIX-1]["timestamp"]<ordered[-1]["timestamp"]):
            fixed=ordered[:PREFIX]
            return {"events":fixed,"window_count_is_full_public_log":not more and len(ordered)<=PREFIX,
                    "at_least_more_events":len(ordered)>PREFIX or bool(more)}
    raise Stop("creation-prefix-or-boundary-tie-not-complete-within-4-envelopes")


def main(args):
    root=args.out
    root.mkdir(mode=0o700)
    private=root/"metadata-private"
    private.mkdir(mode=0o700)
    capture=Capture(private)
    observed={}
    stop=None
    try:
        for iso in DAYS:
            observed[iso]=creation_day(capture,iso)
    except Stop as err:
        stop=str(err)
    roster=private/"creation-log-prefixes.json"
    exclusive(roster,serialize(observed))
    report={"phase":"creation-log-prefix-audit","configured_utc_strata":DAYS,"official_endpoint":BASE,
            "metadata_only":True,"article_bodies_opened":0,"pg19_inputs_opened":0,"status":"complete" if stop is None else stop,
            "attempts":capture.attempts,"response_bytes_read":capture.bytes,
            "capture_attempt_commitments":capture.records,"prefix_commitment_sha256":digest(roster.read_bytes()),
            "completed_log_strata":len(observed),
            "stratum_counts":{day:{"events":len(record["events"]),
             "currently_named_original_positive_page_candidates_upper":sum(type(e["logpage"]) is int and e["logpage"]>0 and
                  isinstance(e["title"],str) and bool(e["title"]) for e in record["events"]),
             "complete_public_window_no_intentional_prefix_truncation":record["window_count_is_full_public_log"]}
                for day,record in observed.items()},
            "wall_seconds":round(monotonic()-TOTAL_START,3)}
    exclusive(root/"creation-counts.json",serialize(report))
    print(json.dumps({"status":report["status"],"attempts":capture.attempts,"bytes":capture.bytes,
                      "stratum_counts":report["stratum_counts"]},sort_keys=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    main(p.parse_args())
