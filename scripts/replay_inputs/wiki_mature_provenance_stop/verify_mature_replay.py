"""Replay the complete mature Wiki metadata decision offline from authorized envelopes."""
from argparse import ArgumentParser,Namespace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import mature_identity as core


E195_CAPTURE="ed1950c517f7f9753714dd66abda19592cb66ca3f2ff8bd4dfdc16de4d3697d9"
E195_QUALIFY="08be721750208f004b47ef827f7c3f63ed61109a862b742882d163c776182a0b"


def require(ok,error):
    if not ok:
        raise ValueError(error)


class Replay:
    def __init__(self,c,root,public):
        self.c=c
        self.pins=public["individual_request_receipts"]
        self.response_root=root/"metadata-private"
        self.attempts=0
        self.bytes=0
        self.records=[]

    def get(self,phase,params):
        url=self.c.BASE+"?"+urlencode(dict(action="query",format="json",formatversion="2",maxlag="5",**params))
        expected=sha256(url.encode()).hexdigest()
        while self.attempts<len(self.pins):
            r=self.pins[self.attempts]
            self.attempts+=1
            require(r["attempt"]==self.attempts and r["phase"]==phase and r["request_sha256"]==expected,
                    "Offline request sequence differs from committed official query")
            self.records.append(r)
            if r.get("http_status")=="http-200":
                raw=(self.response_root/f"response-{self.attempts:03d}.json").read_bytes()
                require(len(raw)==r["received_bytes"] and sha256(raw).hexdigest()==r["response_sha256"],
                        "Official response byte pin differs")
                self.bytes+=len(raw)
                data=json.loads(raw)
                if "error" in data:
                    code=data["error"].get("code","")
                    if code in {"maxlag","ratelimited","readonly"}:
                        raise self.c.Stop("publisher-backoff-"+code)
                    raise self.c.Stop("publisher-api-error")
                return data
            if self.attempts<len(self.pins) and self.pins[self.attempts]["request_sha256"]==expected:
                continue
            m=r.get("http_status","")
            if m in ("http-401","http-403","http-429"):
                raise self.c.Stop("publisher-or-transport-stop-"+m)
            if "error_type" in r:
                raise self.c.Stop("official-transport-error-"+r["error_type"])
            raise self.c.Stop("official-http-error-"+m.removeprefix("http-"))
        if self.attempts>=core.MAX_REQUESTS or self.bytes>=core.MAX_BYTES:
            raise self.c.Stop("metadata-envelope-budget-exhausted")
        raise ValueError("Original source receipts ended before the newly determined source decision")


def main(a):
    require(sha256((a.e195/"capture_logs.py").read_bytes()).hexdigest()==E195_CAPTURE and
            sha256((a.e195/"qualify_metadata.py").read_bytes()).hexdigest()==E195_QUALIFY,
            "Earlier exact helper code changed")
    q,c=core.locked_imports(a)
    original=q.read(a.original/"mature-metadata-identity.json",a.original_sha)
    simulator=Replay(c,a.original,original)
    prev=c.Capture
    try:
        c.Capture=lambda _dest:simulator
        with TemporaryDirectory() as s:
            out=Path(s)/"replay"
            args=Namespace(**{k:getattr(a,k) for k in ("frame","e195","prior_e158","e176","wikitext_index","old_test")},out=out)
            core.main(args)
            new=q.read(out/"mature-metadata-identity.json")
    finally:
        c.Capture=prev
    require(new==original and simulator.attempts==len(simulator.pins),"Complete mature-source receipt did not reproduce")
    evidence={"canonical_decision_byte_semantics_reproduced":True,"original_sha256":a.original_sha,
              "offline_envelope_count":simulator.attempts,"official_envelope_bytes_replayed":simulator.bytes,
              "live_network_requests":0,"read_no_new_article_prose":True,"article_ids_or_titles_exported":False}
    c.exclusive(a.output,c.serialize(evidence))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for field in ("frame","e195","prior-e158","e176","wikitext-index","old-test","original","output"):
        p.add_argument("--"+field,required=True,type=Path)
    p.add_argument("--original-sha",required=True)
    main(p.parse_args())
