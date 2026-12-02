"""Exact count-only E250 source/transport readback with optional private ledger."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json


ROOT=Path(__file__).resolve().parent
FAIL={"ordinal":155,"phase":"history-1","kind":"index","status":200,"content-type":"text/plain",
      "content-length":"671163","bytes":0,"state":"per-response-byte-cap"}
COUNTS={"census":16,"owners-before":103,"history-1":35}
LEDGER="1d626e42ac6fd461b2e976f9d0814f5868441b3165ac80217a64d7294390ab41"
PINNED={"identity-safe.json":"5fe089be3ecbb2d8743fddba345a6bd5acc5b3d82783c9e1be1e21148972ed5e",
        "aggregate-safe.json":"7f009840f34b1bddb9a92f19b3f161b91136efd03db62aa95da40a9356d7fa98",
        "source/E250_STAGE.sha256":"7123dc3bee86576d27f43a885a76c7d1637e5129f7ae144cd14caa38e7676b10"}


def need(test, tag):
    if not test:
        raise ValueError(tag)


def verify(ledger):
    for name,expected in PINNED.items():
        need(sha256((ROOT/name).read_bytes()).hexdigest()==expected,"registered E250 provenance differs")
    identity=json.loads((ROOT/"identity-safe.json").read_bytes())
    a=json.loads((ROOT/"aggregate-safe.json").read_bytes())
    witness=json.loads((ROOT/"transport-stop-safe.json").read_bytes())
    need(identity["status"]=="sealed-identity-plan" and identity["census_counts"]["candidate_names"]==103
         and identity["identity_components"]==52 and identity["panel_counts"]=={"calibration":18,"held":18}
         and identity["roster_sha256"]=="2c2383f88b22dc53ee86e47822f67fe2b01a759a65547d0f59ce3b3718616172",
         "E250 identity pass changed")
    need(witness=={"private_ledger_sha256":LEDGER,"failed_attempt":FAIL,"successful_response_counts_by_phase":COUNTS,
                   "destination_history_typed_oracle_reached":False,"old_sparse_body_cap_bytes":524288}
         and int(FAIL["content-length"])>witness["old_sparse_body_cap_bytes"],
         "wrong transport boundary witness")
    t=a["transport"]
    need(t["attempts"]==155 and t["complete_responses"]==sum(COUNTS.values())==154
         and t["response_body_bytes"]==2927668 and t["retry_attempts"]==0
         and t["phase_attempts"]=={**COUNTS,"history-1":36}
         and a["status"]=="transport-or-schema-stop" and a["reason"]=="per-response-byte-cap",
         "transport-stop receipt differs")
    if ledger is not None:
        payload=ledger.read_bytes()
        need(sha256(payload).hexdigest()==LEDGER,"private ledger SHA changed")
        records=[json.loads(line) for line in payload.splitlines()]
        complete=[r for r in records if r["state"]=="complete"]
        need([r["ordinal"] for r in records]==list(range(1,156))
             and Counter(r["phase"] for r in complete)==Counter(COUNTS)
             and all(r["status"]==200 for r in complete)
             and sum(r["bytes"] for r in records)==t["response_body_bytes"]
             and {k:records[-1][k] for k in FAIL}==FAIL,"private ledger does not reproduce count witness")
    print("E250 verified 52 components, 18/18 assigned, and an unread oversized history body at attempt 155")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--private-ledger",type=Path)
    verify(p.parse_args().private_ledger)
