"""A blinded nonadjacent synthetic ranking and tamper round-trip."""

from copy import deepcopy
import json
import numpy as np
from metrics_e471 import FITTED, FIXED, SEEDS, full_report, paired_scope, stable_full_order


def refuse(thunk):
    try:
        thunk()
    except ValueError:
        return
    raise AssertionError("tampered generated role passed")


def verify():
    # Pair A is stored at blind rows 2 and 0. Pair B is stored at rows 1 and 3.
    pairs = [(2, 0), (1, 3)]
    refs = np.array([11,12,13,14,15,16, 21,22,23,24,25,26,
                     11,12,13,14,15,16, 21,22,23,24,25,26], dtype=np.int32)
    offsets = np.arange(0, 25, 6, dtype=np.int64)
    supports = [[0,3], [4,5], [0,2], [1,5]]
    labels = [{"ordinal": i, "component": "a" if i in (0,2) else "b", "support_ordinals": s}
              for i,s in enumerate(supports)]
    twins = [{"component": name, "inventory": name+"i", "twin": name+"t",
              "question_ordinals": list(pair), "candidate_width": 6} for name,pair in zip(("a","b"), pairs, strict=True)]
    strata = [{"component": t["component"], "question_ordinals": t["question_ordinals"],
               "union_cardinality": 3, "individual_support_cardinalities": [2,2],
               "any_strict_pair_position_match": False, "canonical_position_match": False} for t in twins]
    paired = paired_scope(twins, strata, labels, refs, offsets)
    assert paired.pairs == tuple(pairs)
    wrong = deepcopy(twins)
    wrong[0]["question_ordinals"] = [2, 1]
    refuse(lambda: paired_scope(wrong, strata, labels, refs, offsets))
    wrong_refs = refs.copy()
    wrong_refs[15] += 1
    refuse(lambda: paired_scope(twins, strata, labels, wrong_refs, offsets))
    wrong = deepcopy(strata)
    wrong[0]["union_cardinality"] = 2
    refuse(lambda: paired_scope(twins, wrong, labels, refs, offsets))

    a = [{"arm": m, "seed": 0} for m in FIXED]
    a.extend({"arm": m, "seed": s} for m in FITTED for s in SEEDS)
    stock = np.array([3.,1.,4.,2.,6.,5., 0.,5.,1.,2.,4.,3., 3.,1.,8.,2.,6.,5., 0.,7.,1.,2.,4.,3.])
    corrected = stock - np.array([0.,0.,5.,1.,0.,0., 0.,3.,0.,0.,0.,0.,
                                 0.,0.,5.,1.,0.,0., 0.,3.,0.,0.,0.,0.])
    scores = np.stack([corrected if item["arm"] == "conditional" else stock for item in a])
    ranks = np.concatenate([np.argsort(-scores[:,lo:hi],axis=1,kind="stable") for lo,hi in zip(offsets[:-1],offsets[1:],strict=True)],axis=1).astype(np.int32)
    stable_full_order(scores, ranks, offsets)
    bad = ranks.copy()
    bad[0,:2] = bad[0,1::-1]
    refuse(lambda: stable_full_order(scores,bad,offsets))
    out = full_report(scores, ranks, a, paired, draws=128)
    assert len(out["strata"]) == 3
    assert out["strata"]["all_components"]["means"]["true"]["strict_exclusive"] == 0
    assert out["strata"]["all_components"]["means"]["conditional"]["strict_exclusive"] == .5
    assert all(x["exact_difference_vector_changes"] == x["any_direction_sign_changes"] == 0
               for x in out["exact_direction_audit"].values())
    return {"generated_only": True, "nonadjacent_decreasing_pair_correct": True,
            "independent_ranks_and_exact_difference_replay": True, "tampered_joins_and_rank_rejected": 4,
            "bootstrapped_methods": len(a)}


if __name__ == "__main__":
    print(json.dumps(verify(), separators=(",", ":"), sort_keys=True))
