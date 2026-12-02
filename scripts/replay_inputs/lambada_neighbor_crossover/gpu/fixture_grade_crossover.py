"""Independent synthetic role and seed/source-draw arithmetic for E190."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from common import write
from crossover import DIAGONAL, MODES
from grade_crossover import ABS, diagonal_audit, effects, loss_arms, orient, statistics


def run():
    n=5
    truth={str(i):{"target_center":"ab"[i%2],"target_neighbors":"ba"[(i//2)%2]} for i in range(n)}
    rows={m:[] for m in MODES}
    for i in range(n):
        for j,m in enumerate(MODES):
            rows[m].append({"id":i,"greedy_word":int(j%3==0),"greedy_tokens":int(j%3==0),
                            "word_nll":100*i+j,"target_tokens":1,"context_tokens":40})
    oriented=orient(rows,truth)
    for i,x in enumerate(oriented):
        c=truth[str(i)]["target_center"]
        true=truth[str(i)]["target_neighbors"]
        other="b" if true=="a" else "a"
        assert x[ABS.index("TRS"),1]==rows[f"center_{c}_slot_{other}_content_{true}"][i]["word_nll"]
        assert x[ABS.index("TSR"),1]==rows[f"center_{c}_slot_{true}_content_{other}"][i]["word_nll"]
    legacy={"base":{"by_mode":{e:[dict(x) for x in rows[m]] for m,e in DIAGONAL.items()}}}
    assert diagonal_audit({"base":rows},legacy)["exact"]
    legacy["base"]["by_mode"]["full"][1]["word_nll"]+=.25
    mismatch=diagonal_audit({"base":rows},legacy)
    assert not mismatch["exact"] and mismatch["by_checkpoint_and_original_mode"]["base"]["full"]["max_abs_word_nll_delta"]==.25

    loss=np.array([1.6,6.0,2.,3.,6.,5.,2.,3.,6.,5.],dtype=float)
    ref=np.array([np.column_stack((np.array([1,0,1,0,0,0,1,0,0,0]),loss+k*.2)) for k in range(n)])
    amount=np.array([1,2,1,3,2])
    pair=np.asarray([[ref+np.array([0.,.1*s+(.2 if arm else 0)]) for arm in range(2)] for s in range(3)])
    pair[:,0,:,ABS.index("TSR"),1]+=1+np.arange(n)[None,:]*.1
    draws=127
    seed=23
    result=statistics(ref,pair,amount,draws=draws,seed=seed)
    effects_ref=effects(loss_arms(ref.sum(0),n,amount.sum()))
    indices=list(range(n))
    seeds=[0,1,2]

    def delta(book_rows, seed_rows):
        j=ABS.index("TSR")
        k=ABS.index("TRR")
        raw=[sum(pair[s,a,b,j,1]-pair[s,a,b,k,1] for s in seed_rows for b in book_rows) for a in (0,1)]
        return (raw[0]-raw[1])/(len(seed_rows)*sum(amount[b] for b in book_rows))

    rng=np.random.default_rng(seed)
    replay=[]
    for b in (64,63):
        for_books=rng.integers(0,n,size=(b,n))
        for_seeds=rng.integers(0,3,size=(b,3))
        replay.extend(delta(i,s) for i,s in zip(for_books,for_seeds,strict=True))
    raw=result["contrasts"]["true_center_content_at_real_location"]["kam_minus_dot"]["token_nll"]
    assert abs(raw["point"]-delta(indices,seeds))<1e-12
    assert np.allclose(raw["conditional_95"],np.quantile(replay,[.025,.975]),rtol=0,atol=1e-12)
    assert abs(effects_ref["true_center_content_at_real_location"][1]-4)<1e-12
    assert abs(effects_ref["true_center_content_at_sham_location"][1]-2)<1e-12
    assert abs(effects_ref["true_center_location_at_real_content"][1]-1)<1e-12
    assert abs(effects_ref["true_center_location_at_sham_content"][1]+1)<1e-12
    assert abs(effects_ref["true_center_content_location_interaction"][1]-2)<1e-12
    return {"passed":True,"generated_only":True,"checked_role_orders_and_exact_diagonals":True,
            "known_word_NLL_contrasts":[4,2,1,-1,2],"independent_crossed_draws":draws,
            "independent_paired_token_ratio":True,"native_opened":False}


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    print(write(parser.parse_args().output,run()))
