"""Full source-phase and transport guard fixtures with no HTTP access."""
from collections import Counter
from contextlib import redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import capture_e250 as stage
from fixture_e250 import encode, generated, ndjson, error
from oracle_e250 import LOCK, identity_queue, owner_url
from replay_e250 import freeze_roster


class MemoryCapture:
    def __init__(self, directory, census, owners, histories):
        self.directory = directory
        self.wire = {url:census[label] for _,label,url in identity_queue()}
        self.wire.update({owner_url(n):v for n,v in owners.items()})
        self.wire.update(histories)
        self.attempts = []

    def fetch(self, phase, kind, url):
        stage.check_url(url,kind)
        self.attempts.append((phase,url))
        if phase.startswith(("history","owners-after")):
            assert (self.directory/"sealed-roster-private.json").is_file()
            assert (self.directory/"identity-safe.json").is_file()
        return url

    def read(self, item):
        return self.wire[item]


def model_source():
    census={}
    owners={}
    for j,(_,label,_) in enumerate(identity_queue()):
        names=[f"fixture-page-{j}-{i}" for i in range(LOCK["identity_page_size"])]
        census[label]=encode({"crates":[{"name":n,"repository":"https://github.com/"+n+"/project"} for n in names]})
        for n in names:
            owners[n]=encode({"users":[{"kind":"user","id":len(owners)+1,"login":n}]})
    return census,owners


def source_case(census, owners, role_pass):
    roster=freeze_roster(census,owners)
    assert roster["status"]=="sealed-identity-plan"
    history={}
    owner_index={n:i+1 for i,n in enumerate(owners)}
    days=("2026-05-01T00:00:00Z","2026-07-01T00:00:00Z","2026-10-01T00:00:00Z")
    for items in roster["panels"].values():
        for i,r in enumerate(items):
            n=r["representative"]
            events=[("1.0.0","2026-03-08T00:00:00Z","2026-03-08T00:00:00Z")]
            if role_pass and i<9:
                d=days[i%3]
                events.append(("1.1.0",d,d))
            api,index=generated(n,events)
            api["crate"]["repository"]="https://github.com/"+"/".join(r["expected_repository"])
            for row in api["versions"]:
                row["published_by"]={"id":owner_index[n],"login":n}
            history[r["api_url"]]=encode(api)
            history[r["index_url"]]=ndjson(index)
    return history


def phases():
    census, owners=model_source()
    history=source_case(census,owners,True)
    with TemporaryDirectory(prefix="e250-fixture-") as tmp, redirect_stdout(StringIO()):
        base=Path(tmp)
        dirs={tag:base/tag for tag in ("positive","temporal-stop","identity-stop","identity-only")}
        for d in dirs.values():
            d.mkdir()
        good=MemoryCapture(dirs["positive"],census,owners,history)
        result=stage.run(good)
        phases=Counter(p for p,_ in good.attempts)
        assert phases=={"census":16,"owners-before":128,"history-1":72,"history-2":72,"owners-after":36}
        assert len(good.attempts)==324 and result["status"]=="qualified"
        assert all(p["classes"]["changed"]["components"]==9 and
                   p["classes"]["stable"]["components"]==18 for p in result["panels"].values())
        bad=MemoryCapture(dirs["temporal-stop"],census,owners,source_case(census,owners,False))
        assert stage.run(bad)["status"]=="source-floor-stop" and len(bad.attempts)==324
        merge=encode({"users":[{"kind":"user","id":7,"login":"shared-synthetic-owner"}]})
        stopped=MemoryCapture(dirs["identity-stop"],census,dict.fromkeys(owners,merge),{})
        out=stage.run(stopped)
        assert out["status"]=="identity-floor-stop" and out["identity_components"]==1 and len(stopped.attempts)==144
        just=MemoryCapture(dirs["identity-only"],census,owners,{})
        assert stage.run(just,identity_only=True)["history_requests"]==0 and len(just.attempts)==144
    return stages_counter(phases)


def stages_counter(phases):
    assert LOCK["max_http_attempts"]==sum(phases.values())+LOCK["max_transient_retries_total"]==340
    assert LOCK["max_history_requests"]==phases["history-1"]+phases["history-2"]==144
    assert LOCK["max_all_body_bytes"]==96*2**20 and LOCK["max_seconds"]==1500
    return dict(phases)


class Response(BytesIO):
    def __init__(self,url,payload,reported=None):
        super().__init__(payload)
        self.url=url
        self.status=200
        self.headers=Message()
        self.headers["Content-Type"]="application/json"
        self.headers["Content-Length"]=str(len(payload) if reported is None else reported)

    def geturl(self):
        return self.url


class Opener:
    def __init__(self,responses):
        self.responses=iter(responses)
        self.opened=0

    def open(self,request,timeout):
        assert request.get_method()=="GET" and request.get_header("User-agent")==stage.UA
        assert request.get_header("Accept-encoding")=="identity" and 0<timeout<=LOCK["request_socket_timeout_seconds"]
        self.opened+=1
        x=next(self.responses)
        if isinstance(x,Exception):
            raise x
        return x


def transport_caps():
    now=[700.]
    pause=[]
    def sleep(seconds):
        assert seconds>=0
        pause.append(seconds)
        now[0]+=seconds
    url=identity_queue()[0][2]
    headers=Message()
    headers["Retry-After"]="2"
    fail=lambda code:HTTPError(url,code,"fixture",headers,BytesIO())
    error(lambda:stage.check_url(url.replace("page=2","page=1"),"census"),"transport-unregistered-request")
    error(lambda:stage.check_url("https://static.crates.io/crate-body","index"),"transport-official-host-policy")
    error(lambda:stage.retry_seconds("NaN"),"invalid-retry-after")
    with TemporaryDirectory(prefix="e250-fake-transport-") as tmp, patch.object(stage,"monotonic",lambda:now[0]), \
         patch.object(stage,"sleep",sleep), patch.object(stage,"build_opener",return_value=None):
        def client(name,*responses):
            d=Path(tmp)/name
            d.mkdir()
            c=stage.Capture(d)
            c.opener=Opener(responses)
            return c
        exact=client("exact",Response(url,b"abc"),Response(url,b"abc"))
        x=exact.fetch("census","census",url)
        assert exact.read(x)==b"abc"
        exact.fetch("census","census",url)
        assert exact.total==6 and pause[-1]==1.25
        retry=client("retry",fail(503),Response(url,b"abc"))
        retry.fetch("census","census",url)
        assert retry.retries==1 and pause[-1]==2. and retry.attempts==2
        limited=client("limited",fail(429))
        error(lambda:limited.fetch("census","census",url),"http-429")
        assert limited.retries==0 and limited.attempts==1
        partial=client("partial",Response(url,b"a",reported=3),Response(url,b"abc"))
        partial.fetch("census","census",url)
        assert partial.total==4 and partial.retries==1 and partial.attempts==2
        pre=client("length",Response(url,b"x",reported=LOCK["max_identity_census_bytes"]+1))
        error(lambda:pre.fetch("census","census",url),"per-response-byte-cap")
        assert pre.total==0
        global_bytes=client("bytes")
        global_bytes.total=LOCK["max_all_body_bytes"]
        error(lambda:global_bytes.fetch("census","census",url),"transport-global-byte-budget")
        assert global_bytes.attempts==0
        budget=client("budget")
        budget.attempts=LOCK["max_http_attempts"]
        error(lambda:budget.fetch("census","census",url),"transport-attempt-or-time-budget")
        wall=client("wall")
        now[0]+=LOCK["max_seconds"]
        error(lambda:wall.fetch("census","census",url),"transport-attempt-or-time-budget")
        exhausted=client("retries",fail(503))
        exhausted.retries=LOCK["max_transient_retries_total"]
        error(lambda:exhausted.fetch("census","census",url),"transport-retry-budget")
    return {"registered_only_request_authority":True,"fixed_spacing":True,"http_429_stops":True,
            "partial_body_counts_within_budget":True,"local_bytes_and_attempt_caps":True,
            "wall_and_retry_caps":True}


if __name__=="__main__":
    print(encode({"complete_maximum_phase_fixture":phases(),"native_network_calls":0,
                  "source_and_identity_floor_stops":True,**transport_caps()}).decode())
