#!/usr/bin/env python3
"""Replay score-cutoff diagnostics for the matched question-only route fit."""
import argparse
from pathlib import Path

import numpy as np

from audit_kam_natural_data import stable
from kam_adapter_preservation import SEEDS,digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from kam_route_supervision_protocol import LAYERS,OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_query_routing_fit import CUES,PROTOCOL as PARENT
from kam_route_supervision_protocol import FRONTIER_METRICS as METRICS
from kam_route_supervision_protocol import FRONTIER_PANELS as PANELS
from kam_route_supervision_protocol import FRONTIER_PROTOCOL as PROTOCOL
from summarize_kam_route_query_specificity import family_components


def aggregate(data,label,membership):
    pairs = data[SEEDS[0],OBJECTIVES[0]][label]["cases"]
    family=np.asarray(family_components(pairs))
    lex=[pair["lexical"] for pair in data[SEEDS[0],OBJECTIVES[0]][label]["rows"]]
    lexical = np.asarray([np.mean([(x>0)+.5*(x==0) for x in r.values()]) for r in lex])
    effects={}
    for label_subset,mask in membership.items():
        result={}
        for enc in ("all","fit_exposed","fit_swapped") if label=="fit-4k" else ("all",):
            arm={}
            for objective in OBJECTIVES:
                seed_layers=[]
                for seed in SEEDS:
                    table=data[seed,objective][label]
                    assert table["cases"]==pairs and [r["lexical"] for r in table["rows"]]==lex
                    case_rows=[]
                    for row in table["rows"]:
                        tags=[tag for tag,_,_ in CUES]
                        if enc.startswith("fit_"):
                            orientation=int(stable(f"{PARENT}:{seed}:{row['id']}")[:12],16)%2
                            select=orientation if enc=="fit_exposed" else 1-orientation
                            tags=[tag for tag in tags if int(tag[0])==select]
                        case_rows.append([[np.mean([row["variants"][c][str(l)][m] for c in tags])
                                           for m in METRICS] for l in LAYERS])
                    seed_layers.append(case_rows)
                arm[objective]=np.asarray(seed_layers)[:,mask]
            ctrl,fit=(arm[obj] for obj in OBJECTIVES)
            assert np.isfinite(ctrl).all() and np.isfinite(fit).all()
            result[enc] = {metric:{
                "means":{obj:float(arm[obj][...,i].mean()) for obj in OBJECTIVES},
                "delta":continuous_interval((fit[...,i]-ctrl[...,i]).mean(-1),family[mask]),
                "layer_delta":dict(zip(LAYERS,(fit[...,i]-ctrl[...,i]).mean(axis=(0,1)).tolist(),strict=True)),
            } for i,metric in enumerate(METRICS)}
        effects[label_subset]={"rows":int(mask.sum()),"clusters":len(set(family[mask])),
                               "lexical_preference":float(lexical[mask].mean()),"scores":result}
    return effects


def summarize(work):
    fit_folder=work/"question-route-fit"
    manifests=(fit_folder/"train-manifest.json",fit_folder/"native-manifest.json",work/"question-route-2wiki"/"manifest.json")
    hashes, data, fixed = {},{},{}
    for seed in SEEDS:
        for name in OBJECTIVES:
            key=f"{seed}-{name}"
            path=work/f"question-route-frontier-{key}.json"
            before=work/f"question-route-eval-{key}.json"
            raw=read(path)
            assert raw["original_route_sha256"]==digest(before) and raw["adapter_sha256"]==read(before)["checkpoint_sha256"]
            assert raw["protocol"]==PROTOCOL and raw["parent_shas"]==[digest(p) for p in manifests]
            assert set(raw["outcomes"])==set(PANELS)
            for label,cases in raw["outcomes"].items():
                assert [p["id"] for p in cases["cases"]] == [p["id"] for p in cases["rows"]]
                cache={k:cases[k] for k in ("cases","derived_frames_sha256")}
                assert fixed.setdefault(label,cache)==cache
            data[seed,name]=raw["outcomes"]
            hashes[path.stem]=digest(path)
    results={}
    for label,count in zip(PANELS,(64,32,32,32,20),strict=True):
        pairs=fixed[label]["cases"]
        assert len(pairs)==count
        link=np.asarray([p["linked"] for p in pairs])
        assert int(link.sum())==count//2
        results[label]=aggregate(data,label,{"all":np.ones(count,dtype=bool),"linked":link,"unlinked":~link})
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))
