"""Exact, invented checks for the two admissible permutations and the edit."""
import torch

from fixture import make_family
from run_flexible import FIELDS, measure, options, panel, passage, weights_mask


def main():
    torch.set_num_threads(1)
    names=["Ada Vale","Lea Moss"]
    target=("red","blue")
    note=passage("held_ordinal",names,target,(1,0))
    candidates=options(note,"Find the red file",names)
    reversed_names=options(note,"Find the red file",names[::-1])
    assert len(candidates)>0
    assert all((word,1-s,reversal,feature)==opposite for
               (word,s,reversal,feature),opposite in zip(candidates,reversed_names,strict=True))
    weights=torch.zeros(len(FIELDS),dtype=torch.float64)
    weights[FIELDS.index("ordinal_match")]=5.
    weights[FIELDS.index("ordinal_conflict")]=-5.
    weights[FIELDS.index("repeat_right")]=2.
    family=make_family()
    rosters={edit:panel([family],("held_ordinal",),edit) for edit in ("none","sham","exchange")}
    raw={}
    for edit,data in rosters.items():
        measured,raw[edit]=measure(data,weights,"flexible",weights_mask())
        assert measured["both_orders"] == [1.]
        assert measured["exact_hypothesis"] == [1.]
        assert measured["missing_typed"] == [0]
    assert (raw["none"]*raw["exchange"]<0).all()
    assert (raw["none"]*raw["sham"]>0).all()
    result,_=measure(rosters["none"],weights,"monotone",weights_mask())
    assert result["exact_hypothesis"] == [0.]
    print("Generated title reindexing, two hypotheses, correct edits and the monotone support bound passed.")


if __name__=="__main__":
    main()
