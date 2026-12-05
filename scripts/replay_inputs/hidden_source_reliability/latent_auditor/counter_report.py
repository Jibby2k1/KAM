"""Summarize the frozen counter swap and the counter-trained evaluation."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import gzip
import json
import numpy as np
from report import AGES, ARMS, PANELS, SEEDS, pair


def frozen(path):
    rows = json.loads(path.read_bytes())
    assert list(map(int,rows)) == list(SEEDS)
    out = {}
    for k in PANELS:
        record = [r["roles"][k] for r in rows.values()]
        out[k] = {
            a:{m:pair(r[a][m] for r in record) for m in ("audit_brier","audit_accuracy","fact_regret")}
            for a in ("native","counter_inserted")}
        out[k]["native_minus_patch"] = pair(r["native"]["fact_regret"]-r["counter_inserted"]["fact_regret"] for r in record)
        out[k]["estimated_auditor_error_brier"]=pair(r["counter_inserted"]["counter_brier_fitted_posterior"] for r in record)
    out["fitted_rates"] = [v["agreement_rates"] for v in rows.values()]
    return out


def read(location, parent, seed):
    f=location/str(seed)/"fit.safe.json"
    f2=parent/str(seed)/"fit.safe.json"
    return {"fit":json.loads(f.read_bytes()),
            "held":json.loads((location/str(seed)/"held.safe.json").read_bytes()),
            "parent":json.loads(f2.read_bytes()),"hashes":[sha256(f.read_bytes()).hexdigest(),sha256(f2.read_bytes()).hexdigest()]}


def conditioned(rows):
    arms = (*ARMS,"counter")
    for v,s in zip(rows,SEEDS,strict=True):
        assert v["fit"]["seed"]==v["held"]["seed"]==v["parent"]["seed"]==s
        assert v["fit"]["tape_sha256"]==v["parent"]["fit_sha256"]
        assert [v["held"]["new_lock"],v["held"]["parent_lock"]]==v["hashes"]
        assert set(v["held"]["results"])==set(arms)
        assert v["held"]["source_hashes"]==rows[0]["held"]["source_hashes"]
        for arm,r in v["held"]["results"].items():
            assert set(r)==set(AGES)
            for z,h in r.items():
                assert set(h)==set(PANELS)
                for k,metrics in h.items():
                    assert len(metrics["per_history_regret"])==3072
                    if z=="0":
                        assert metrics["fact_regret"]==r["0"][k]["fact_regret"]==v["held"]["results"]["signed"]["0"][k]["fact_regret"]
    out={}
    rng=np.random.default_rng(7123)
    for p in PANELS:
        result={}
        for z in AGES:
            q=[v["held"]["results"] for v in rows]
            r={a:pair(s[a][z][p]["fact_regret"] for s in q) for a in arms}
            A=np.asarray([s["counter"][z][p]["per_history_regret"] for s in q])
            d={}
            for other in ARMS:
                B=np.asarray([s[other][z][p]["per_history_regret"] for s in q])
                w=B-A
                card=pair(w.mean(1))
                if z=="640":
                    x=w.mean(0)
                    draw=rng.integers(len(x),size=(10000,len(x)))
                    card["history_95_interval"]=np.quantile(x[draw].mean(1),[.025,.975]).tolist()
                d[other]=card
            result[z]={"regret":r,"vs_counter":d,
                       "erase_cost":pair(s["counter"][z][p]["erase_regret"]-s["counter"][z][p]["fact_regret"] for s in q)}
        out[p]=result
    g=out["paired"]["640"]["vs_counter"]["signed"]
    return {"passed":g["mean"]>=.001 and min(g["by_seed"])>0 and g["seed_95_interval"][0]>0,
            "trajectory":out,"panel_hashes":rows[0]["held"]["source_hashes"]}


if __name__=="__main__":
    c=ArgumentParser(description=__doc__)
    c.add_argument("kind",choices=("frozen","conditioned"))
    c.add_argument("source",type=Path)
    c.add_argument("output",type=Path)
    c.add_argument("--parent",type=Path)
    c.add_argument("--archive",type=Path)
    a=c.parse_args()
    if a.kind=="frozen":
        d=frozen(a.source)
    else:
        rows=json.loads(gzip.decompress(a.source.read_bytes())) if a.source.is_file() else [
            read(a.source,a.parent,s) for s in SEEDS]
        d=conditioned(rows)
        if a.archive:
            a.archive.write_bytes(gzip.compress((json.dumps(rows,sort_keys=True,allow_nan=False)+"\n").encode(),mtime=0))
    a.output.write_text(json.dumps(d,sort_keys=True,allow_nan=False)+"\n")
