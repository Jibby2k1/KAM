"""Check the generated digit-order geometry without a model forward."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def classify(code, known, plan):
    high, low = divmod(code - 4, 8)
    same_high = [d for d in known if (d - 4) // 8 == high]
    same_low = [d for d in known if (d - 4) % 8 == low]
    assert len(same_high) == 6 and len(same_low) == 3
    salt = plan["rivals"]["same_high_subset_salt"]
    def priority(d):
        return sha256(f"{salt}:{code}:{d}".encode("ascii")).digest(), d
    high_pool = sorted(sorted(same_high, key=priority)[:plan["rivals"]["class_size"]])
    assert len(high_pool) == len(same_low) == 3 and not set(high_pool) & set(same_low)
    return high_pool, same_low


def encode(body, delays, layout, token):
    h, l = divmod(delays - token["minimum_lag"], 8)
    fields = {"H": token["high_base"] + h, "L": token["low_base"] + l,
              "N": np.full(len(delays), token["neutral"], dtype=np.uint8)}
    return np.column_stack((body, *(fields[f] for f in layout))).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("design.json")
    plan = json.loads(path.read_bytes())
    token = plan["tokens"]
    delays = np.arange(token["minimum_lag"], token["maximum_lag"] + 1)
    known = sorted(set(delays) - set(token["withheld"]))
    assert len(known) == 24
    assert {(d - 4)//8 for d in known} == set(range(4))
    assert {(d - 4)%8 for d in known} == set(range(8))
    bins = {arm: set() for arm in plan["arms"]}
    events = token["read_position"] - delays
    assert np.min(events) == 12 and np.max(events) == 43
    rng = np.random.default_rng(np.random.SeedSequence([8731601,216497,1861093]))
    bodies = rng.integers(0, 8, size=(16, token["body_width"]), dtype=np.uint8)
    bodies[:,0] = token["marker"]
    body = np.repeat(bodies, repeats=len(delays), axis=0)
    d = np.tile(delays,len(bodies))
    answer = body[np.arange(len(body)),token["read_position"]-d]
    reference = None
    for arm,layout in plan["arms"].items():
        x = encode(body,d,layout,token)
        if reference is None:
            reference = np.sort(x,axis=1)
        assert x.shape == (512,48)
        assert np.array_equal(x[:,:45],body) and np.array_equal(np.sort(x,axis=1),reference)
        assert np.all((x==token["marker"]).sum(axis=1)==1)
        assert np.all((x==token["neutral"]).sum(axis=1)==1)
        assert np.array_equal(x[np.arange(len(body)),47-d],answer)
        digits = (x[:,45+layout.index("H")].astype(np.int64)-40)*8 + x[:,45+layout.index("L")].astype(np.int64) - 48
        assert np.array_equal(digits + 4,d)
        bins[arm].update(map(int,np.unique(x[:,-1])))
        assert len(np.unique(x[-32:,-3:],axis=0))==32
    comparisons = {}
    for d in token["withheld"]:
        high,low = classify(d,known,plan)
        comparisons[str(d)]={"same_high":list(map(int,high)),"same_low":list(map(int,low))}
    receipt = {
        "design_sha256":sha256(path.read_bytes()).hexdigest(),
        "armed_fixture_shapes":[4,16,32,48],
        "one_marker_and_neutral_per_view":True,
        "identical_body_multiset_target_and_final_position":True,
        "target_event_range":[12,43],
        "unique_typed_query_encodings_per_arm":32,
        "final_token_ids":{arm:sorted(values) for arm,values in bins.items()},
        "matched_familiar_rival_classes":comparisons,
        "new_fits":0,"model_forwards":0,
    }
    with args.output.open("x") as out:
        json.dump(receipt,out,indent=2,sort_keys=True)
        out.write("\n")
    print("Verified four paired layouts over all codes, equal answer and matched familiar rival pools.")


if __name__ == "__main__":
    main()
