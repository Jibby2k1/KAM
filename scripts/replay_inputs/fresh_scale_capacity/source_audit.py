"""Describe book and transcript contributions without changing registered decisions."""
import argparse
import json
from pathlib import Path


from probe import sha
from score_capacity import capacity_bounds
from train_regimes import effect


def audit(path):
    d=json.loads(path.read_text())
    fits={int(s):x for s,x in d["scores"]["neo"]["12_12"].items()}
    out={}
    for panel in ("rba","adams","twain","jacobs"):
        val=d["fixed_groups"]["distil"][panel]
        learner={key:effect(fits,(panel,),("scaled",),(key,)) for key in ("lexical","raw","scaled_sham")}
        native=effect(fits,(panel,),("native",),("native_lexical",))
        capacities={k:capacity_bounds([val],k) for k in ("24_12","12_24","24_24","interaction")}
        pos=sum(a[1]>0 for a in val["24_12"].values())
        out[panel]=dict(scale=learner,native=native,capacity=capacities,groups=len(val["24_12"]),
                        groups_with_positive_fresh_capacity_gain=int(pos))
    return {"results_sha256":sha(path),"by_source":out}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
