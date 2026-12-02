"""Full E253 source replay and transport budgets on generated response data."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import capture_e253 as stage
from fixture_e250 import encode, error, generated, ndjson
from fixture_transport_e250 import Opener, Response, model_source, source_case
from oracle_e250 import owner_url, parse_api, parse_index
from replay_e250 import commit, freeze_roster
import transport_e253 as transport


class Memory:
    def __init__(self, root, owners, histories, early=None, late=None):
        self.directory=root
        self.attempts=[]
        self.owners={owner_url(n):body for n,body in owners.items()}
        self.histories=histories
        self.override={**({"owners-refresh":early} if early else {}),
                       **({"owners-recheck":late} if late else {})}

    def fetch(self, phase, kind, url):
        transport.check_url(url,kind)
        self.attempts.append((phase,kind,url))
        if phase.startswith("history"):
            assert (self.directory/"current-owners-safe.json").exists()
        return phase,kind,url

    def read(self, key):
        phase,kind,url=key
        if kind=="owner":
            return self.override.get(phase,{}).get(url,self.owners[url])
        return self.histories[url]


def fake_identity(stock,owners,census,path):
    fresh=deepcopy(stock)
    roster=freeze_roster(census,owners)
    payload=encode(roster)+b"\n"
    path.write_bytes(payload)
    ref=fresh["frozen"]
    ref.update(e250_roster_file_bytes=len(payload),e250_roster_file_sha256=stage.pin(payload),
               e250_canonical_roster_sha256=commit(roster),identity_components=roster["identity_components"],
               canonical_names=len(owners))
    identity={"identity_components":roster["identity_components"],"roster_sha256":commit(roster),
              "census_counts":roster["tally"],"panel_counts":ref["panel_counts"],"status":"sealed-identity-plan",
              "owner_exclusions":{},"reservation_components":0}
    return fresh,identity


def complete():
    fixed,_=stage.config()
    census,owners=model_source()
    histories=source_case(census,owners,True)
    with TemporaryDirectory(prefix="e253-generated-") as temp:
        root=Path(temp)
        path=root/"private-roster.json"
        lock,identity=fake_identity(fixed,owners,census,path)
        roster,requests=stage.authenticate_roster(path,lock,identity)
        original=path.read_bytes()
        path.write_bytes(original[:-1]+b" ")
        error(lambda:stage.authenticate_roster(path,lock,identity),"registered-file-pin-mismatch")
        alt=deepcopy(lock)
        alt["frozen"]["e250_roster_file_sha256"]=stage.pin(path.read_bytes())
        reordered=deepcopy(roster)
        reordered["panels"]["calibration"].reverse()
        raw=encode(reordered)+b"\n"
        path.write_bytes(raw)
        alt["frozen"]["e250_roster_file_sha256"]=stage.pin(raw)
        error(lambda:stage.authenticate_roster(path,alt,identity),"exact-e250-roster-or-identity-summary-mismatch")
        path.write_bytes(original)
        first=sorted(requests)[0]
        altered={requests[first][2]:encode({"users":[{"kind":"user","id":99999,"login":"drift-fixture"}]})}
        for name in ("pass","early-stop","late-exclusion","typed-source-stop"):
            (root/name).mkdir()
        normal=Memory(root/"pass",owners,histories)
        x=stage.run(normal,roster,requests,lock)
        expected={"owners-refresh":36,"history-1":72,"history-2":72,"owners-recheck":36}
        assert Counter(p for p,_,_ in normal.attempts)==expected and x["status"]=="qualified"
        assert x["prior_response_bytes_reused"]==0 and sum(len(p) for p in roster["panels"].values())==36
        changed_early=Memory(root/"early-stop",owners,{},early=altered)
        x=stage.run(changed_early,roster,requests,lock)
        assert x["status"]=="owner-refresh-stop" and x["owners_exact"]==35
        assert Counter(p for p,_,_ in changed_early.attempts)=={"owners-refresh":36}
        changed_late=Memory(root/"late-exclusion",owners,histories,late=altered)
        x=stage.run(changed_late,roster,requests,lock)
        assert x["history_typed_rejections"]=={"ownership-changed":1}
        assert Counter(p for p,_,_ in changed_late.attempts)==expected
        neutral=Memory(root/"typed-source-stop",owners,source_case(census,owners,False))
        assert stage.run(neutral,roster,requests,lock)["status"]=="source-floor-stop"
        assert len(neutral.attempts)==216
    return {"full_phase_census":expected,"file_and_canonical_roster_tamper_rejected":True,
            "prehistory_owner_change_stops_before_history":True,"final_owner_change_excludes_unchanged_roster":True,
            "typed_capacity_stop_preserved":True}


def caps():
    lock,_=stage.config()
    lim=lock["transport"]
    request="https://index.crates.io/fi/xt/fixture-only"
    api="https://crates.io/api/v1/crates/fixture-only?include=versions"
    owner="https://crates.io/api/v1/crates/fixture-only/owners"
    clock=[700.]
    def fake_sleep(seconds):
        clock[0]+=seconds
    error(lambda:transport.check_url("https://crates.io/api/v1/crates?page=2","census"),
          "transport-unregistered-request-kind")
    with TemporaryDirectory(prefix="e253-transport-fake-") as t, patch.object(transport,"monotonic",lambda:clock[0]), \
         patch.object(transport,"sleep",fake_sleep), patch.object(transport,"build_opener",return_value=None):
        def client(name,*responses):
            p=Path(t)/name
            p.mkdir()
            c=transport.Capture(p,lim)
            c.opener=Opener(responses)
            return c
        def sparse_response(raw,reported=None):
            a=Response(request,raw,reported)
            a.headers.replace_header("Content-Type","text/plain")
            return a
        body=b"x"*671162+b"\n"
        c=client("old-stop-now-fits",sparse_response(body))
        i=c.fetch("history-1","index",request)
        assert c.read(i)==body and c.total==671163
        a=client("oversize-sparse",sparse_response(b"\n",lim["max_sparse_history_bytes"]+1))
        error(lambda:a.fetch("history-1","index",request),"per-response-byte-cap")
        assert a.total==0
        a=client("oversize-api",Response(api,b"{}",lim["max_api_history_bytes"]+1))
        error(lambda:a.fetch("history-1","api",api),"per-response-byte-cap")
        assert a.total==0
        a=client("global-budget")
        a.total=lim["max_all_body_bytes"]
        error(lambda:a.fetch("owners-refresh","owner",owner),"transport-global-byte-budget")
        assert a.attempts==0
        a=client("attempt-budget")
        a.attempts=232
        error(lambda:a.fetch("owners-refresh","owner",owner),"transport-attempt-or-time-budget")
        a=client("wall-budget")
        clock[0]+=1500
        error(lambda:a.fetch("owners-refresh","owner",owner),"transport-attempt-or-time-budget")
    rows=[(f"1.0.{i}","2026-03-12T00:00:00Z","2026-03-12T00:00:00Z") for i in range(513)]
    a,b=generated("fixture-only",rows)
    error(lambda:parse_api(encode(a),"fixture-only"),"api-incomplete-version-enumeration")
    error(lambda:parse_index(ndjson(b),"fixture-only"),"sparse-version-count-out-of-scope")
    return {"registered_671163_byte_sparse_witness_fits_new_transport":True,
            "both_per_response_byte_caps_enforced":True,"aggregate_byte_attempt_wall_caps_enforced":True,
            "both_512_row_typed_caps_unchanged":True}


if __name__=="__main__":
    print(encode({**complete(),**caps(),"generated_only":True,"fresh_network_requests":0}).decode())
