"""Freeze the three early sites from the E701 engineering-side geometry only."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

PIN = "9373710a7800034668816e7e6aad3e9715944d87554c4808b12d6489a366cf39"
SEEDS = (791513,791543,791553)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("summary",type=Path)
    args=p.parse_args()
    raw=args.summary.read_bytes()
    assert 0<len(raw)<(1<<20) and sha256(raw).hexdigest()==PIN
    ancestor=json.loads(raw)
    assert ancestor["study"]=="kam-e701-radial-head-geometry-v1" and ancestor["task_labels_opened"] is False
    sites=[]
    for seed in SEEDS:
        candidates=[s for s in ancestor["slots"] if s["seed"]==seed and s["block"]==0]
        assert sorted(s["head"] for s in candidates)==[0,1,2,3]
        counts={}
        for s in candidates:
            commission=s["commissioning"]
            assert commission["views"]==commission["complete_views"]==64 and not commission["unresolved"]
            count=commission["both_worlds_numeric_floors_families"]
            assert type(count) is int and 0<=count<=32
            counts[s["head"]]=count
        chosen=min(counts,key=lambda head:(-counts[head],head))
        sites.append({"seed":seed,"block":0,"head":chosen,"eligible_commissioning_families":counts[chosen]})
    assert [(s["head"],s["eligible_commissioning_families"]) for s in sites]==[(0,27),(1,21),(2,16)]
    print(json.dumps({"study":"kam-e703-early-trained-radial-write-v1","parent_pooled_sha256":PIN,
                      "selection_uses_commissioning_only":True,"sites":sites},
                     sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
