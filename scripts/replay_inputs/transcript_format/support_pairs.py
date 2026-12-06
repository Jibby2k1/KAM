"""Compare label availability and fixed lexical mass across aligned renderings."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import numpy_data,sha
from score_pairs import FORMATS


def coverage(bank,label,width):
    rows=bank[:,1,:width]
    valid=rows[...,3]>0
    weights=np.exp(.75*rows[...,3]-.40*np.log1p(rows[...,2]/8.))*valid
    mass=(weights*(rows[...,0]==label[:,None])).sum(-1)
    normal=weights.sum(-1)
    return np.divide(mass,normal,out=np.zeros_like(mass),where=normal>0)


def run(work):
    source=work/"source-receipt.json"
    by_date={}
    by_year={}
    for date,r in json.loads(source.read_text())["domains"].items():
        a=numpy_data(work/f"pairs-{date}.npz",r["sha256"])
        history={}
        for f in FORMATS:
            small,wide=(coverage(a[f"{f}_bank"],a["target"],n) for n in (12,24))
            assert not ((small>0)&(wide==0)).any()
            new=(small==0)&(wide>0)
            win=(small>0)&(wide>small+1e-14)
            loss=(small>0)&(wide<small-1e-14)
            history[f]=dict(base_hits=int((small>0).sum()),wide_hits=int((wide>0).sum()),
                            new_hits=int(new.sum()),enriched_existing=int(win.sum()),
                            diluted_existing=int(loss.sum()),targets=len(small))
        raw,flat=(coverage(a[f"{f}_bank"],a["target"],24)>0 for f in ("raw","flat"))
        by_date[date]={"formats":history,"widened_raw_and_flat":int((raw&flat).sum()),
                       "widened_raw_only":int((raw&~flat).sum()),"widened_flat_only":int((~raw&flat).sum())}
    for year in ("2025","2026"):
        dates=[d for k,d in by_date.items() if k.startswith(year)]
        by_year[year]=dict(formats={f:{k:sum(z["formats"][f][k] for z in dates)
                                      for k in dates[0]["formats"][f]} for f in FORMATS})
        by_year[year].update({k:sum(z[k] for z in dates) for k in
                             ("widened_raw_and_flat","widened_raw_only","widened_flat_only")})
    return dict(source=sha(source),years=by_year,dates=by_date)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.work),sort_keys=True,indent=2)+"\n")
