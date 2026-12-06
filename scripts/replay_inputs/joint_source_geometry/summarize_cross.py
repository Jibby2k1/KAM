"""Pair the factorial decoder/head contrasts across held documents."""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize import COHORTS, SEEDS, group_mean, load, sha


def summarize(root):
    expected=sha(root/"QUALIFIED.json")
    runs=[load(root/f"cross-{s}.json") for s in SEEDS]
    assert all(x["seal"]==expected and x["seed"]==s for s,x in zip(SEEDS,runs,strict=True))
    report={}
    for name in COHORTS:
        images=[d["results"][name] for d in runs]
        labels=images[0]["labels"]
        ids=tuple(images[0]["groups"])
        assert all(x["labels"]==labels and tuple(x["groups"])==ids for x in images)
        a=np.array([[x["groups"][i] for i in ids] for x in images])
        c=a[:,:,labels.index("targets")]
        boot=np.random.default_rng(700433).integers(len(ids),size=(20000,len(ids)))
        report[name]={key:group_mean(a[:,:,j],c,boot) for j,key in enumerate(labels) if key!="targets"}
        for row in report[name].values():
            assert row["targets"] == int(c[0].sum())
        v=report[name]
        np.testing.assert_allclose(v["query:query"]["mean"]-v["source:source"]["mean"],
             v["decoder"]["mean"]+v["head"]["mean"],rtol=0,atol=1e-8)
    return dict(seal=expected,cohorts=report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.run),indent=2,sort_keys=True,allow_nan=False)+"\n")
