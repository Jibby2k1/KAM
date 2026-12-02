"""Generated inverse/whitening/matching and strict paired controls with separate scope."""
import json

import numpy as np

from grade_e394 import draw_indices,reduce_cells,stats
from metric_e394 import aligned,cosine,fit_one,invert_rotation,whiten
from probe_e377 import choose
from source_e394 import GLOSS_ROLES,cohort,dictionaries,pair_roster,printed_equality
from source_e377 import BITS


def fixture():
    g=np.random.Generator(np.random.PCG64(394151))
    Q=g.standard_normal((192,8))
    A=np.linalg.qr(g.standard_normal((8,8)))[0]
    labels=g.integers(0,6,size=len(Q))
    K=g.standard_normal((len(Q),6,8))
    K[np.arange(len(Q)),labels]=Q@A
    pair_positions=48
    a=g.uniform(-5,5,size=(pair_positions,4))
    c,s=np.cos(a),np.sin(a)
    def rot(x,c,s):
        z,w=x[...,::2],x[...,1::2]
        return np.stack((c*z-s*w,s*z+c*w),axis=-1).reshape(x.shape)
    restored=invert_rotation(rot(K,c[np.asarray(BITS)],s[np.asarray(BITS)]),
                             c[np.asarray(BITS)],s[np.asarray(BITS)])
    miss=float(np.max(np.abs(restored-K)))
    assert miss<2e-15
    state,pick=fit_one(Q[:128],restored[:128],labels[:128],Q[128:],restored[128:],labels[128:])
    pred=choose(aligned(Q[128:],restored[128:],state,pick["rank"]))[0]
    matched=float((pred==labels[128:]).mean())
    raw=float((choose(cosine(Q[128:],restored[128:]))[0]==labels[128:]).mean())
    assert matched>=.75 and matched>=raw+.4
    W,T=whiten(K[:128])
    assert np.max(np.abs(T-T.T))<1e-14 and np.isfinite(W).all()
    roster=pair_roster()
    assert [len(x) for x in roster.values()]==[18,6,12,6]
    # Use one already fitted-pair fixture from a disjoint seed, no role release.
    deck=cohort("fit",roster["fit"][:1],394177)
    left,right=dictionaries(deck,394183)
    assert np.array_equal(printed_equality(left.wire),printed_equality(right.wire))
    assert np.all(left.target!=right.target)
    seed,group=draw_indices()[12]
    values=np.broadcast_to(np.arange(5)[:,None,None]+np.arange(12)[None,None,:],(5,4,12)).astype(float)
    expected=np.quantile([np.mean([values[s,0,k] for s in batch for k in component])
                          for batch,component in zip(seed,group,strict=True)],[.025,.975]).tolist()
    assert stats(values,draw_indices())["conditional_crossed_95"]==expected
    sample={f"literal/{k}/complete":np.zeros(12) for k in (
            "aligned","raw_cosine","inverse_cosine","white_distance","key_mismatch","position_only")}
    sample.update({"key_anchor/aligned/complete":np.ones(12),
                   "key_anchor/key_mismatch/complete":np.zeros(12),
                   "gloss_pair/aligned/both_complete":np.ones(6)})
    sample["literal/aligned/complete"][:]=1
    assert reduce_cells([sample]*20)["decisions"]["both_registered_primary_gates_passed"]
    scenario=dict(sample)
    scenario["literal/position_only/complete"]=np.ones(12)
    assert not reduce_cells([scenario]*20)["decisions"]["literal_readability_passed"]
    scenario=dict(sample)
    scenario["key_anchor/key_mismatch/complete"]=np.ones(12)
    withheld=reduce_cells([scenario]*20)["decisions"]
    assert withheld["literal_readability_passed"] and not withheld["contextual_key_following_passed"]
    return {"generated_only":True,"registered_production_held_materialized":False,
            "analytic_inversion_fixture_max_abs":miss,"known_basis_match_rate":matched,
            "raw_cosine_known_basis_match_rate":raw,"disjoint_pair_count":42,
            "glossary_fixture_source_oracle_exact":True,"paired_bootstrap_matches_independent_count":True,
            "matched_control_negative_stops_correctly":True}

def original_operator_fixture(args):
    """Distinct new toy seed, no release or evaluation carrier was invoked."""
    import run_e377
    from capture_e377 import bits_equal, capture, stock_output
    from development_e377 import capture_panel
    from metric_e394 import fit_states,native_no_phase,phase_buffers,raw_equal,score_role,validate_operands
    from probe_e377 import target_classes

    parent,env,_=run_e377.ancestry(args)
    old=env.cfg.old
    old.runtime(env.p,"cpu")
    pool=pair_roster()["fit"]
    a=cohort("fit",pool[:2],394257)
    b=cohort("calibration",pool[2:4],394263)
    left,right=dictionaries(b,394267)
    good={}
    for family in parent.FAMILIES:
        model=old.make(env.p,parent.SEEDS[0],family,"cpu").eval().requires_grad_(False)
        x=old.tensor(a.reader_batch(0),"cpu")
        before=env.base.parameter_pin(model)
        assert bits_equal(stock_output(old,model,x),capture(old,env.base,model,x).output)
        lanes={k:capture_panel(old,env.base,model,d.wire,"cpu")[0]
               for k,d in (("fit",a),("calibration",b),("left",left),("right",right))}
        for x in lanes.values():
            validate_operands(x)
        assert all(raw_equal(lanes["left"][i][1],lanes["right"][i][1])
                   and raw_equal(lanes["calibration"][i][1],lanes["left"][i][1]) for i in range(2))
        phase=phase_buffers(model)
        states,pick=fit_states({r:native_no_phase(lanes[r],phase) for r in ("fit","calibration")},
                              {"fit":target_classes(a.target),"calibration":target_classes(b.target)})
        claims=score_role(lanes["calibration"],phase,states,pick,"literal")
        assert all(np.isfinite(x).all() for x in claims.values())
        assert claims["key_anchor/aligned"].shape==(24,2,2,2,4,6)
        assert env.base.parameter_pin(model)==before
        good[family]={"exact_stock_capture":True,"exact_unchanged_glossary_earlier_keys":True,
                      "all_matched_control_scores_finite":True,"weights_unchanged":True}
    return good


if __name__=="__main__":
    import argparse
    from pathlib import Path
    cli=argparse.ArgumentParser()
    cli.add_argument("--stage-pin")
    for name in ("e364-stage","e357-stage","e332-stage","e364-result","e357-result"):
        cli.add_argument(f"--{name}",type=Path)
    a=cli.parse_args()
    out=fixture()
    if a.stage_pin:
        out["original_four_architecture_generated_operator_fixtures"]=original_operator_fixture(a)
    print(json.dumps(out,sort_keys=True,indent=2))
