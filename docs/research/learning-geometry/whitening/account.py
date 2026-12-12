"""Exact held variation accounting on fully whitened mixed inputs, from public seed aggregates."""
import json
import numpy as np
from pathlib import Path


def audit(s):
    panel=s["geometries"]["mixed"]["cells"]["full"]
    ix=np.random.default_rng(s["rng"]).integers(16,size=(s["draws"],16))
    results={}
    def report(values):
        lo,hi=np.quantile(values[ix].mean(1),[.025,.975])
        return values.mean(),lo,hi
    for name in ("gradient","adam"):
        def delta(key):
            return np.subtract(panel["arms"][name][key]["seeds"],panel["arms"]["fisher"][key]["seeds"])
        linear=s["steps"]*delta("first")
        cost=s["steps"]*delta("held")
        gap=np.asarray(panel["gaps"][name]["final"]["seeds"])
        np.testing.assert_allclose(linear+cost,gap,atol=1e-8,rtol=0.)
        results[name]={k:report(v) for k,v in (("linear",linear),("movement",cost),("net",gap))}
    return results


if __name__=="__main__":
    s=json.loads(Path(__file__).with_name("WHITEN.json").read_bytes())
    for name,metrics in audit(s).items():
        for k,v in metrics.items():
            print(name,k,*(round(x,6) for x in v))
