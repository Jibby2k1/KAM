#!/usr/bin/env python3
"""Audit paired training receipts and summarize pooled-objective transfer."""

import argparse
import math
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from kam_pooled_evidence_objective import OBJECTIVES, PILOT_FIELDS, PROTOCOL, RUNS, SEEDS, name, pilot, read


def recall(rows):
    questions, families, margins, strict, hits = [], [], [], [], []
    for i in range(0,len(rows),2):
        a,b=rows[i:i+2]
        assert a["id"]==b["id"] and a["family"]==b["family"] and [a["expected"],b["expected"]]==[0,1]
        left,right=-a["margin"],b["margin"]
        assert [a["correct"],b["correct"]]==[left>0,right>0]
        questions.append(a["id"])
        families.append(a["family"])
        margins.append(((left+right)/2,abs(left-right)/2))
        strict.append(left>0 and right>0)
        hits.append(left+right>0)
    assert len(set(questions))==len(questions)
    return (questions,families),np.asarray(margins),np.asarray(strict),np.asarray(hits)


def paired(values,family,seed=732361):
    labels,clusters,counts=np.unique(family,return_inverse=True,return_counts=True)
    per_question=values.mean(axis=0)
    sums=np.bincount(clusters,weights=per_question,minlength=len(labels))
    draws=np.random.default_rng(seed).integers(0,len(labels),(10000,len(labels)))
    means=sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    return {"change":float(per_question.mean()),"ci95_family":np.quantile(means,(.025,.975)).tolist(),
            "by_seed":values.mean(axis=1).tolist(),"families":len(labels)}


def summarize(work,metadata):
    pilot(work)
    records={}
    hashes={p.stem:digest(p) for p in sorted(work.glob("train-*-pilot.json"))}
    first, geometry={},{}

    for seed,objective in RUNS:
        key=name(seed,objective)
        train=work/f"train-{key}.json"
        evaluate=work/f"eval-{key}.json"
        raw,score=read(train),read(evaluate)
        for p in (train,evaluate):
            hashes[p.stem]=digest(p)
        assert (score["protocol"],score["seed"],score["objective"],score["adapter_sha256"])==(
            PROTOCOL,seed,objective,raw["adapter_sha256"])
        keys={field:raw[field] for field in PILOT_FIELDS}
        assert first.setdefault(seed,keys)==keys
        for p,sha in zip(("transfer","hotpot","replication","twowiki"),score["eval_manifests"],strict=True):
            assert digest(metadata/f"{p}-manifest.json")==sha
        assert raw["history"][-1]["step"]==128 and raw["evidence_tokens"]==2*128*4096 and raw["lm_tokens"]==128*4096
        geometry[key]={"input_tokens_per_s":(raw["evidence_tokens"]+raw["lm_tokens"])/raw["history"][-1]["seconds"],
                       "peak_gib":raw["peak_bytes"]/1024**3,"last_training":raw["history"][-1],
                       "parameters_sha256":raw["parameter_sha256"]}
        records[seed,objective]=score["outcomes"]

    scores={}
    for width in ("4096","8192"):
        by_width={}
        for runtime in ("protected","flash"):
            baseline=records[SEEDS[0],OBJECTIVES[0]][width][runtime]
            details={}
            for panel,value in baseline.items():
                grid={mode:[records[seed,mode][width][runtime][panel] for seed in SEEDS] for mode in OBJECTIVES}
                if panel=="pg19":
                    names=[r["id"] for r in value]
                    assert all([r["id"] for r in rows]==names for mode in OBJECTIVES for rows in grid[mode])
                    nll={mode:np.asarray([[np.mean(r["nll"]) for r in rows] for rows in grid[mode]]) for mode in OBJECTIVES}
                    delta=paired(nll["pooled"]-nll["per-view"],names)
                    details[panel]={"perplexity":{mode:math.exp(m.mean()) for mode,m in nll.items()},
                                    "relative_change":math.expm1(delta["change"]),
                                    "relative_ci95":[math.expm1(x) for x in delta["ci95_family"]]}
                    continue
                decoded={mode:list(map(recall,grid[mode])) for mode in OBJECTIVES}
                ids,families=decoded["per-view"][0][0]
                assert all(row[0]==(ids,families) for mode in OBJECTIVES for row in decoded[mode])
                wins={mode:np.stack([line[3] for line in rows]) for mode,rows in decoded.items()}
                delta=wins["pooled"].astype(float)-wins["per-view"]
                comparisons={"all":paired(delta,families)}
                kind={"hotpot":"hotpot","fresh_hotpot":"replication","twowiki":"twowiki"}.get(panel)
                if kind is not None:
                    page=read(metadata/f"{kind}-manifest.json")
                    tagged=page["questions"] if kind=="replication" else page["fixture"][width]["questions"]
                    linked={row["id"]:row["anchored_foil"] for row in tagged}
                    assert set(ids)==linked.keys()
                    for key,state in (("linked",True),("unlinked",False)):
                        keep=np.array([linked[q]==state for q in ids])
                        comparisons[key]=paired(delta[:,keep],np.asarray(families)[keep])
                details[panel]={"paired":comparisons,"arms":{mode:{
                                    "mirrored":float(wins[mode].mean()),
                                    "strict":float(np.stack([r[2] for r in rows]).mean()),
                                    "mean_mirror_margin":float(np.stack([r[1][:,0] for r in rows]).mean()),
                                    "median_slot_preference":float(np.median(np.stack([r[1][:,1] for r in rows])))}
                          for mode,rows in decoded.items()},"questions":len(ids)}
            by_width[runtime]=details
        scores[width]=by_width
    target=scores["8192"]["protected"]
    main=target["fresh_hotpot"]["paired"]["all"]
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"training":geometry,"scores":scores,"decision":{
                "primary_pass":main["change"]>=.05 and main["ci95_family"][0]>0 and sum(m>0 for m in main["by_seed"])>=2,
                "perplexity_guard":target["pg19"]["relative_change"]<=.01,
                "twowiki_guard":target["twowiki"]["paired"]["all"]["change"]>=-.02}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("work","metadata","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work,a.metadata))
