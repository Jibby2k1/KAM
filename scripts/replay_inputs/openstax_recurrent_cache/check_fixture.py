"""Check that within-window feedback is causal and far shams preserve marginals."""
import argparse
from pathlib import Path

import numpy as np

from fit import cache_view, get, trace, train_rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    a=p.parse_args()
    base=np.full(256,.08)
    cache=np.full(256,.3)
    available=np.ones(256,bool)
    native=trace(base,cache,available)
    cache[30:128]=.8
    edited=trace(base,cache,available)
    np.testing.assert_array_equal(native[:31],edited[:31])
    assert native[31]!=edited[31] and native[128]==edited[128]==0
    training=get(a.input,"train")
    assert len(train_rows(training["windows"],881431))==12288
    dev=get(a.input,"dev")
    original=cache_view(dev,4096)
    sham=cache_view(dev,4096,True)
    np.testing.assert_array_equal(np.sort(original["values"],axis=1),np.sort(sham["values"],axis=1))
    np.testing.assert_array_equal(original["lag"],sham["lag"])
    nearby=original["lag"]<=128
    np.testing.assert_array_equal(original["values"][nearby],sham["values"][nearby])
    print("Causal state delay, window reset, matched exposure, and far-sham marginals verified.")
