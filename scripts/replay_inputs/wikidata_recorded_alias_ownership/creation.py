"""Check the recorded lineage of missing fixed Wikidata snapshots without using raw text."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from resolve import call


def evaluate(spec,work,protocol):
    text=(work/"history-receipt.json").read_bytes()
    rows=json.loads(text)
    missing=sorted({r["qid"] for r in rows if "rev" not in r and r["qid"]})
    assert 0<len(missing)<=2
    answer={}
    for qid in missing:
        lines=[r for r in rows if r["qid"]==qid and "rev" not in r]
        earliest,payload=call(spec,{"action":"query","prop":"revisions","titles":qid,
                                  "rvdir":"newer","rvlimit":1,"rvprop":"ids|timestamp|size|sha1"},
                              work/f"earliest-{qid}.json")
        if payload is None:
            raise ValueError(f"Stopped the lineage check: {earliest}")
        page,=payload["query"]["pages"]
        assert page["title"]==qid
        rev,=page["revisions"]
        history,log=call(spec,{"action":"query","list":"logevents","letitle":qid,
                               "lelimit":50,"ledir":"newer","leprop":"ids|type|timestamp"},
                         work/f"public-events-{qid}.json")
        if log is None:
            raise ValueError(f"Stopped the lineage check: {history}")
        signals=sorted({entry["type"] for entry in log["query"]["logevents"]})
        blockflag=bool(set(signals)&{"delete","move","import","merge","suppress"})
        complete="continue" not in log
        answer[qid]={"earliest":{"rev":rev["revid"],"parent":rev["parentid"],"timestamp":rev["timestamp"]},
                     "log_types":signals,"log_entries":len(log["query"]["logevents"]),
                     "fully_paged":complete,"condition_counts":{"events_contiguous":complete and not blockflag},
                     "metadata":[earliest,history],
                     "checked_cutoffs":[{"cutoff":r["cutoff"],"eligible_prior_recorded_absence":
                                   rev["parentid"]==0 and rev["timestamp"]>r["cutoff"] and complete and not blockflag}
                                        for r in lines]}
    artifact={"selection_sha256":sha256(text).hexdigest(),
              "source_scope_sha256":sha256(protocol.read_bytes()).hexdigest(),"lineage":answer}
    (work/"creation-receipt.json").write_text(json.dumps(artifact,indent=2,sort_keys=True)+"\n")
    print({qid:(data["earliest"]["timestamp"],data["log_types"],data["checked_cutoffs"]) for qid,data in answer.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("metadata","protocol","work"):
        p.add_argument(f"--{name}",type=Path,required=True)
    a=p.parse_args()
    evaluate(json.loads(a.metadata.read_bytes()),a.work,a.protocol)
