"""Retain the original group gates and recheck the two incomplete recorded-history groups."""
from hashlib import sha256
import json
from pathlib import Path

from bodies import ownership,raw,save,tally
from project import check_projection


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    root=Path("audited-v1")
    spec=raw(Path("metadata-protocol.json"))
    before=raw(root/"projection-aggregate.json")
    receipt=raw(root/"creation-receipt.json")
    assert receipt["selection_sha256"]==digest(root/"history-receipt.json")
    timeline=raw(root/"history-receipt.json")
    released={}
    for name in ("meta","x"):
        rows=[r for r in timeline if r["group"]==name]
        cuts=sorted({r["cutoff"] for r in rows})
        states={d:{} for d in cuts}
        marks={}
        snapshots=[]
        unresolved=0
        for row in rows:
            qid,date=row["qid"],row["cutoff"]
            if row.get("eligible_body"):
                state,pin=check_projection(row,spec,root)
                states[date][qid]=state
                snapshots.append(pin)
                mark="recorded data"
            elif qid in receipt["lineage"] and any(
                status["cutoff"]==date and status["eligible_prior_recorded_absence"]
                for status in receipt["lineage"][qid]["checked_cutoffs"]):
                mark="earlier than first recorded revision"
            else:
                unresolved+=1
                mark="unresolved"
            marks.setdefault(date,{}).update({qid:mark})
        observed={}
        if not unresolved:
            for kind,inclusive in (("labels_and_aliases",True),("label_only",False)):
                observed[kind]=tally(*(ownership(states[d],inclusive) for d in cuts))
        released[name]={"unresolved":unresolved,"state_receipts":marks,"verified_snapshots":snapshots,
                        "recorded_history_only":True,"outcomes":observed,
                        "previous_incomplete_group_outcome":before["groups"][name]["labels_and_aliases"]}
    save(root/"recorded-absence-sensitivity.json",
         {"original_projection_aggregate_sha256":digest(root/"projection-aggregate.json"),
          "recorded_creation_sha256":digest(root/"creation-receipt.json"),
          "kept_original_progress_gate":before["body_advance"],"groups":released})
    print({name:(cell["unresolved"],cell["outcomes"].get("labels_and_aliases",{}).get("strict_1_to_2"))
           for name,cell in released.items()})


if __name__=="__main__":
    main()
