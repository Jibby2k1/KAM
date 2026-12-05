"""Generated checks for evidence anchors, role maps and the signed decision gate."""

import numpy as np
import torch

from features import hypotheses, rule_sign, rules
from prepare import CHOICE
from run import genotype, measure


def make_family():
    names=["Ada Vale","Lea Moss"]
    views=[]
    for role,label in enumerate(("red","blue")):
        for swap in (0,1):
            a,b=("red","blue")[::1-2*swap]
            views.append({"role":role,"assignment":swap,"request":f"Find the evidence for the {label} file.",
                          "note":f"Ada Vale handles the {a} file. Lea Moss handles the {b} file.",
                          "gold":role^swap})
    return {"keys":[{"name":n,"passage":n+". Source prose."} for n in names],"family":"train-1-1","views":views}


def main():
    torch.set_num_threads(1)
    case=make_family()
    data,audit=genotype([case],"generated")
    assert audit["covers_word_pair_views"]==4
    assert all(hypotheses(row["note"],row["request"],["Ada Vale","Lea Moss"]) for row in case["views"])
    assert hypotheses("Ada Vale is red. Ada Vale is blue.", "Find red",["Ada Vale","Lea Moss"])==[]
    term, weight=rules()
    score=[rule_sign(term,weight,text) for text in CHOICE]
    assert np.isclose(score[0],-score[1]) and score[0]>0
    contribution=torch.zeros(data[0].shape[-1],dtype=torch.float64)
    contribution[7]=2.
    result=measure(data,contribution,score)
    assert result["remove_assignment"]["strict"]==0
    assert result["constant_rule"]["strict"]==0
    assert result["oracle_assignment"]["strict"]==1
    assert result["full"]["point"]+result["exchange_rule"]["point"]<=1.
    print("Generated span, title and rule controls passed")


if __name__=="__main__":
    main()
