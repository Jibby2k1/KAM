"""Check append weights and inactive-capacity parity without using model outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from probe import numpy_data
from score_pairs import FORMATS,read_row


def prepare(work):
    dates=json.loads((work/"source-receipt.json").read_text())["domains"]
    date=sorted(dates)[0]
    data=numpy_data(work/f"pairs-{date}.npz",dates[date]["sha256"])
    rng=np.random.default_rng(251991)
    d=rng.uniform(0.1,1.,2048)
    w=rng.uniform(0.1,4.,2048)
    p=rng.uniform(0.,1.,2048)
    q=rng.uniform(0.,1.,2048)
    expected=(w*p+d*q)/(w+d)-p
    np.testing.assert_allclose(expected,d/(w+d)*(q-p),atol=3e-16,rtol=0)

    lp=np.exp(rng.uniform(-6.,-2.,(len(data["target"]),2)))
    for f in FORMATS:
        key=f"{f}_bank"
        bank=data[key].copy()
        bank[:,:,12:]=0
        result=read_row({**data,key:bank},lp,f)
        assert max(abs(v) for v in result["gain"].values())<1e-14
    print("2,048 weighted append cases match the formula within 3e-16.")
    print(f"All four capacities agree within numerical precision with inactive added records, for {len(data['target'])} aligned targets in each format.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    prepare(a.work)
