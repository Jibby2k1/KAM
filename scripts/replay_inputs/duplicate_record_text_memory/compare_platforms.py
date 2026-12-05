"""Check the declared decision and data denominators on CPU and L4 results."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("cuda",type=Path)
parser.add_argument("cpu",type=Path)
parser.add_argument("output",type=Path)
a=parser.parse_args()
gpu=json.loads(a.cuda.read_text())
cpu=json.loads(a.cpu.read_text())
assert gpu["groups"]==cpu["groups"] and gpu["primary"]["passes"]==cpu["primary"]["passes"]
for age in gpu["held"]:
    for dataset in gpu["held"][age]:
        for dose in gpu["held"][age][dataset]:
            for group in gpu["held"][age][dataset][dose]:
                lhs = gpu["held"][age][dataset][dose][group]["grouped_gain_over_flat"]
                rhs = cpu["held"][age][dataset][dose][group]["grouped_gain_over_flat"]
                assert (lhs["groups"],lhs["bytes"])==(rhs["groups"],rhs["bytes"])
out={}
for name in ("robustness","clean"):
    x=gpu["primary"][name]
    y=cpu["primary"][name]
    out[name]={"gpu":x,"cpu":y,"cuda_minus_cpu":x["gain"]-y["gain"]}
with a.output.open("x") as f:
    json.dump(out,f,indent=2,sort_keys=True,allow_nan=False)
    f.write("\n")
