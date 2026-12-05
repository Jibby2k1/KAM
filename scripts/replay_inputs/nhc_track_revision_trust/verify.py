"""Check forecast/label separation and the cutoff, then verify the frozen role splits."""
from argparse import ArgumentParser
from datetime import datetime
from itertools import combinations
import numpy as np
from pathlib import Path
from unittest.mock import patch

from pack import DAY, HALF_DAY, GROUPS, cases, history, km, local
from reference import load


def fixture():
    t = datetime(2024, 8, 8, 0)
    aids = {(t, "OFCL", 0): (100, -700),
            (t-HALF_DAY, "OFCL", 0): (100, -720),
            (t-DAY, "OFCL", 0): (100, -740)}
    for alias, point in (("CTCI", (110, -690)), ("AVNI", (130, -690))):
        aids[(t,alias,24)] = point
        aids[(t-HALF_DAY,alias,36)] = (point[0] + 5, point[1])
        aids[(t-DAY,alias,24)] = (900, 0)
    base = history(aids,t,"CTCI")
    assert not base.any()  # Forecast valid at the decision cycle is too recent.
    aids[(t-HALF_DAY-DAY,"OFCL",0)] = (100,-750)
    aids[(t-HALF_DAY-DAY,"CTCI",24)] = (105,-710)
    base = history(aids,t,"CTCI")
    assert np.count_nonzero(base[:,0]) == 1 and base[-1,0] == 1.
    np.testing.assert_allclose(local((100,-1798),(100,1798))[0],
                               local((100,-996),(100,-1000))[0])
    assert km((100, -1800),(100,1800)) < 1e-9

    def rows(location):
        with patch("pack.load",side_effect=[(aids,0),({(t+DAY,"BEST",0):location},0)]):
            return list(cases(Path("aal012024.dat.gz"),Path("bal012024.dat.gz")))
    first, second = rows((110,-690)), rows((130,-690))
    assert len(first) == len(second) == 1
    g,x = first[0]
    h,y = second[0]
    assert g == h == 0 and x["labels"] + y["labels"] == 1 and x["labels"] != y["labels"]
    for k in x.keys()-{"labels"}:
        np.testing.assert_array_equal(x[k],y[k])


def splits(root):
    role_storm = {}
    for mode in ("train","dev","test"):
        role_storm[mode] = set()
        for group in range(len(GROUPS)):
            data = load(root,mode,group)
            assert set(data["families"].ravel()) == set(GROUPS[group])
            assert np.all((data["history"][...,0]==0) | (data["history"][...,0]==1))
            assert np.isfinite(data["quotes"]).all()
            role_storm[mode].update(data["storm"])
    assert all(not a & b for a,b in combinations(role_storm.values(),2))
    assert not set(GROUPS[0]) & set(GROUPS[1])


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tapes",type=Path)
    a=p.parse_args()
    fixture()
    splits(a.tapes)
    print("Forecast cutoff, outcome isolation, geometry and disjoint roles passed.")
