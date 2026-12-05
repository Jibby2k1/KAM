"""Paired seed summary of tape replay, fresh layouts and forced address controls."""
from argparse import ArgumentParser
import json
from pathlib import Path

from report import AGES,ARMS,SEEDS,paired


def summarize(root):
    sample={seed:json.loads((root/f"oracle-{seed}.safe.json").read_text()) for seed in SEEDS}
    assert len({s["subset_sha256"] for s in sample.values()})==3
    assert len({s["fresh_sha256"] for s in sample.values()})==1
    out={}
    for arm in ARMS:
        blocks={}
        cells=[sample[seed]["arms"][arm] for seed in SEEDS]
        trajectory={age:{panel: {metric:paired([r["trajectory"][age][panel][metric] for r in cells])
                                 for metric in ("nll","accuracy","both")}
                         for panel in ("tape","fresh")} for age in AGES}
        for block in ("1","2"):
            blocks[block]={}
            for m in ("0.25","1"):
                key=f"{block}_{m}"
                entries=[r["address"][key] for r in cells]
                blocks[block][m]={
                    "native_accuracy":paired([r["native"]["rx"] for r in entries]),
                    "target_accuracy":paired([r["target"]["rx"] for r in entries]),
                    "sham_accuracy":paired([r["sham"]["rx"] for r in entries]),
                    "target_minus_sham_accuracy":paired([r["target"]["rx"]-r["sham"]["rx"] for r in entries]),
                    "target_minus_sham_margin":paired([r["target"]["margin"]-r["sham"]["margin"] for r in entries]),
                    "target_minus_sham_both":paired([r["target"]["both"]-r["sham"]["both"] for r in entries]),
                }
        out[arm]={"trajectory":trajectory,"address":blocks}
    return {"seeds":SEEDS,"fresh_sha256":sample[SEEDS[0]]["fresh_sha256"],"arms":out}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("receipts",type=Path)
    a=p.parse_args()
    print(json.dumps(summarize(a.receipts),allow_nan=False,sort_keys=True))
