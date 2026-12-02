"""Count-only E247 summary verification with optional private identity replay."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys


ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source"))
from oracle_e247 import identity_queue, owner_url
from replay_e247 import freeze_roster, nominated_census


AGGREGATE="cbd7ee7ff7ae7d4f8c3cb1ded1bd7601c3724521a16334836a48b79f015673c6"
SOURCE="963996e44736dbe0ef8d541318f05de99f71e50e7f889473a056649583b8d35c"
TRANSPORT="5a733c89d0079c40b6d478d252ab60557cfbec6dbc98411ab1638efec93411ce"


def pin(payload):
    return sha256(payload).hexdigest()


def require(test, label):
    if not test:
        raise ValueError(label)


def safe():
    payload=(ROOT/"aggregate-safe.json").read_bytes()
    require(pin(payload)==AGGREGATE and pin((ROOT/"source/E247_STAGE.sha256").read_bytes())==SOURCE and
            pin((ROOT/"transport/capture_e247.py").read_bytes())==TRANSPORT,
            "exact E247 artifact pins changed")
    data=json.loads(payload)
    require(data["status"]=="identity-floor-stop" and data["reason"]=="insufficient-identity-components"
            and data["study"]=="kam-e247-crates-retained-publication-v1"
            and data["identity_components"]==22<2*12 and data["reservation_components"]==0
            and data["owner_exclusions"]=={} and data["tally"]=={
                "ambiguous_aliases":0,"candidate_names":57,"census_exclusions":{"noncanonical-repository-root":1}},
            "original source floor or identity counts changed")
    transport=data["transport"]
    require(transport["phase_attempts"]=={"census":8,"owners-before":57} and
            transport["attempts"]==transport["complete_responses"]==sum(transport["phase_attempts"].values())==65
            and transport["retry_attempts"]==0 and transport["response_body_bytes"]==82086
            and 80.52 < transport["elapsed_seconds"] < 80.53,"count-only transport envelope changed")
    return data


def rebuild(private, target):
    with (private/"transport-private.jsonl").open() as f:
        records=[json.loads(line) for line in f]
    expected=target["transport"]
    require(len(records)==65 and [r["ordinal"] for r in records]==list(range(1,66))
            and all(r["state"]=="complete" and r["status"]==200 for r in records)
            and Counter(r["phase"] for r in records)==Counter(expected["phase_attempts"])
            and sum(r["bytes"] for r in records)==expected["response_body_bytes"],
            "private identity ledger count changed")
    bodies={}
    for r in records:
        bodypath=private/f"payload-{r['ordinal']:03}.private"
        require(bodypath.is_file() and not bodypath.is_symlink(),"unexpected identity body path")
        body=bodypath.read_bytes()
        key=(r["phase"],r["url"])
        require(key not in bodies and len(body)==r["bytes"] and pin(body)==r["body_sha256"],
                "identity body or exact URL repeat changed")
        bodies[key]=body
    queue=identity_queue()
    census={label:bodies.pop((phase,url)) for phase,label,url in queue}
    nominations,_=nominated_census(census)
    owners={name:bodies.pop(("owners-before",owner_url(name))) for name,_ in nominations.values()}
    require(not bodies,"unexpected additional private cells")
    replay=freeze_roster(census,owners)
    reported={k:v for k,v in target.items() if k not in ("study","transport")}
    require(replay==reported,"owner graph replay does not recover the sealed state")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--private-capture",type=Path)
    a=p.parse_args()
    data=safe()
    if a.private_capture is not None:
        rebuild(a.private_capture,data)
    print("E247 identity floor verified, 22 components for 24 required, zero history requests")
