"""Audit dynamic owner-count shapes in the recorded-history sensitivity."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from bodies import ownership,raw,save
from project import check_projection


def main():
    work=Path("audited-v1")
    spec=raw(Path("metadata-protocol.json"))
    local=raw(work/"recorded-absence-sensitivity.json")
    monotone_counts={}
    for label, entry in local["groups"].items():
        assert not entry["unresolved"]
        date_sets={}
        for r in entry["verified_snapshots"]:
            check,origin=check_projection(r,spec,work)
            assert origin==r
            date_sets.setdefault(r["cutoff"],{})[r["qid"]]=check
        for date,states in date_sets.items():
            assert set(states)=={key for key,status in entry["state_receipts"][date].items() if status=="recorded data"}
        dates=sorted(date_sets)
        early,late=(ownership(date_sets[stamp],True) for stamp in dates)
        stable={next(iter(owners)) for key,owners in early.items() if late.get(key)==owners and len(owners)==1}
        exact,matched=Counter(),Counter()
        for k in late:
            old,current=early.get(k,set()),late[k]
            if old<current:
                symbol=f"{len(old)}->{len(current)}"
                exact[symbol]+=1
                if stable-current:
                    matched[symbol]+=1
        monotone_counts[label]={"retained_old_owner_additions":dict(exact),
                                "additions_with_disjoint_stable_control":dict(matched),
                                "distinct_resolved_qids_each_cutoff":[len(date_sets[d]) for d in dates]}
    payload={"recorded_sensitivity_sha256":sha256((work/"recorded-absence-sensitivity.json").read_bytes()).hexdigest(),
             "monotone_owner_cardinality":monotone_counts,
             "count_only":True}
    save(work/"owner-growth-counts.json",payload)
    print(monotone_counts)


if __name__=="__main__":
    main()
