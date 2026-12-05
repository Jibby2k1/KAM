"""Post hoc certificate for the fitted recurrent map on the full feature cube."""
import argparse
import json
from pathlib import Path

from scipy.special import expit

from model import RHO_OFFSET,RHO_SPAN


def bounds(fit):
    intercept, *slopes=fit["fits"]["recurrent"]["parameters"][4:]
    origin=RHO_OFFSET+intercept
    low=origin+sum(min(0,w) for w in slopes)
    high=origin+sum(max(0,w) for w in slopes)
    return {"seed":fit["seed"],"slope_logit":[low,high],
            "slope":[float(RHO_SPAN*expit(low)),float(RHO_SPAN*expit(high))]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    rows=[bounds(json.loads(p.read_text())) for p in sorted(args.root.glob("fit-881*.json"))]
    if len(rows)!=3 or max(x["slope"][1] for x in rows)>=1:
        raise ValueError("a fitted recurrence lacks a full-feature-cube contraction certificate")
    data={"features":"maximum suffix length, candidate count, agreement in [0,1]^3",
          "rows":rows}
    (args.root/"geometry-audit.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
