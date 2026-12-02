"""Independent generated conditions and optional original CPU operator wiring fixture."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import final_grade_e377 as grader
import final_score_e377 as scorer
import final_source_e377 as source
from replay_scope_e377 import domain_roles
from source_e377 import glossary_controls, literal_context, role_summary, sidecars, write_array


def fixtures():
    # Different roster, seed and sizes. No production E377 final wire generated.
    edges=domain_roles()["probe_fit"][:12]
    recipe=[(c,i,literal_context(edge,377913,c,i,i,(i+1)%6)[0])
            for c,edge in enumerate(edges) for i in range(4)]
    literal=sidecars(np.stack([x[2] for x in recipe]),[x[0] for x in recipe],[x[1] for x in recipe])
    a,b=glossary_controls(literal)
    decks={source.LITERAL:literal,**dict(zip(source.GLOSS,(a,b),strict=True))}
    equality=source.assess_source(decks)
    truth={r:{k:equality[r] if k=="plain_equality" else getattr(deck,k) for k in source.KEYS[r]}
           for r,deck in decks.items()}
    return decks,truth


def onehot(classes,choices):
    return np.eye(choices,dtype=np.float64)[classes]


def arithmetic_fixture(decks,truth):
    sizes={role:len(deck) for role,deck in decks.items()}
    sample=grader.target_classes(truth[source.LITERAL]["target"])
    ones=np.ones(sample.shape,dtype=np.float64)
    blind={}
    for role in source.ROLES:
        gold=grader.target_classes(truth[role]["target"])
        for name in scorer.RANKS:
            use=name=="actual"
            blind[f"rank/{role}/{name}"]=onehot(gold if use else np.zeros_like(gold),6)
    for axis in ("key","query"):
        for arm in scorer.HYPER:
            refs=np.stack((sample,sample),axis=1)
            blind[f"hybrid/{axis}/{arm}"]=onehot(refs if arm=="actual" else np.zeros_like(refs),6)
    ids=np.arange(len(sample)*2*4).reshape(len(sample),2,1,4)
    blind["collision/0"]=np.broadcast_to(ids,sample.shape).astype(np.int32)
    blind["collision/1"]=np.arange(sample.size,dtype=np.int32).reshape(sample.shape)
    tgt=truth[source.LITERAL]["answer"]
    answers={f"answers/{arm}":onehot(tgt if arm in ("oracle","learned_ranked") else 1-tgt,2)
             for arm in scorer.ANSWERS}
    blind.update({k:answers[k] for k in answers if k not in ("answers/oracle","answers/sham")})
    actions={k:v for k,v in answers.items() if k in ("answers/oracle","answers/sham")}
    m,e=grader.evaluate(blind,actions,truth,sizes)
    assert (e["0"]["strict_empirical_any_deterministic_selector_ceiling"],
            e["1"]["strict_empirical_any_deterministic_selector_ceiling"])==(.5,1.)
    assert np.all(m["glossary_paired/actual/strict_both_dictionary_correct"]==1.)
    assert np.all(m["hybrid/key/actual/balanced_shuffled_both_anchors_complete"]==.5)
    assert np.all(m["rank/gloss_original/symbolic_printed_literal_equality/strict_complete"]==0.)
    out=grader.reduce([m]*20)
    assert all(out["decisions"].values())
    assert all(abs(row["point"]-100.)<1e-12 and row["crossed_conditional_95"]==[100.,100.]
               and row["fixed_seed_conditional_95"]==[100.,100.]
               for row in out["paired_effect_percentage_points"].values())
    blocked=dict(m)
    blocked["rank/final_literal/query_only/strict_complete"]=m["rank/final_literal/actual/strict_complete"]
    assert not grader.reduce([blocked]*20)["decisions"]["registered_literal_address_readable"]
    blocked=dict(m)
    blocked["hybrid/key/key_mismatch/strict_both_anchors_complete"]=m["hybrid/key/actual/strict_both_anchors_complete"]
    hit=grader.reduce([blocked]*20)["decisions"]
    assert hit["registered_literal_address_readable"] and not hit["registered_contextual_key_following"]
    blocked=dict(m)
    blocked["answers/stock_ranked/strict_complete_nonabstaining"]=m["answers/learned_ranked/strict_complete_nonabstaining"]
    hit=grader.reduce([blocked]*20)["decisions"]
    assert hit["registered_contextual_key_following"] and not hit["registered_practical_native_answer_rescue"]
    scores=np.zeros((*ones.shape,6))
    score_out,_=grader.metrics_rank(scores,sample)
    assert score_out["strict_abstain"].all() and score_out["raw_exact_tie"].all()
    answer_out=grader.metrics_answer(onehot(tgt,2),tgt,ones.astype(bool)&False,ones.astype(bool)&False)
    assert answer_out["output_only_strict_complete"].all() and not answer_out["strict_complete_nonabstaining"].any()
    # Conditional paired draws are composed from separated seed/component axes.
    x0=np.arange(5)[:,None,None]
    x1=np.arange(12)[None,None,:]
    arr=np.broadcast_to(x0+x1,(5,4,12)).astype(float)
    gs=grader.bootstrap_draws(40)
    g,s,f=gs
    direct=[float(np.mean([arr[i,0,j] for i in seeds for j in comps])) for seeds,comps in zip(s,g,strict=True)]
    fixed=[float(np.mean([arr[i,0,j] for i in range(5) for j in comps])) for comps in f]
    check=grader.details(arr,gs)
    assert check["crossed_conditional_95"]==np.quantile(direct,[.025,.975]).tolist()
    assert check["fixed_seed_conditional_95"]==np.quantile(fixed,[.025,.975]).tolist()
    return {"separate_address_key_and_answer_gates_checked":True,"blind_strict_address_and_answer_abstention":True,
            "glossary_pair_and_balanced_label_scope":True,"independent_crossed_and_fixed_seed_bootstrap_parity":True,
            "exact_collision_cap_checked":True,"final_production_carrier_constructed":False}


def real_fixture(args,decks,truth):
    import run_e377
    parent,e,_=run_e377.ancestry(args)
    old=e.cfg.old
    old.runtime(e.p,"cpu")
    with tempfile.TemporaryDirectory() as where:
        root=Path(where)
        for name in ("reader","interventions"):
            (root/name).mkdir(mode=0o700)
        roles={r:role_summary(deck) for r,deck in decks.items()}
        for role,deck in decks.items():
            write_array(root/"reader"/f"{role}.npy",deck.wire)
        for role in ("target","sham"):
            write_array(root/"interventions"/f"{role}.npy",getattr(decks[source.LITERAL],role))
        contract={"roles":roles}
        fixture_coeff=np.random.Generator(np.random.PCG64(377937))
        summary={}
        for arch in parent.FAMILIES:
            coef={arm:fixture_coeff.normal(size=48 if arm=="query_only" else 64)
                  for arm in ("actual","query_only","key_mismatch","first_block")}
            model=old.make(e.p,parent.SEEDS[0],arch,"cpu").eval().requires_grad_(False)
            before=e.base.parameter_pin(model)
            raw,layers,a=scorer.run_blind(old,e.base,model,root,contract,coef,"cpu")
            # Validate the two independent durable files without the native path
            # acquiring an answer file or needing any production-provenance data.
            blind_path=root/f"{arch}-blind.npz"
            scorer.write_npz(blind_path,raw)
            external,b=scorer.run_oracles(old,e.base,model,root,contract,"cpu",raw,layers)
            external_path=root/f"{arch}-external.npz"
            scorer.write_npz(external_path,external)
            size={role:len(deck) for role,deck in decks.items()}
            grader.evaluate(scorer.read_npz(blind_path,16*1024**2),
                            scorer.read_npz(external_path,16*1024**2),truth,size)
            assert before==e.base.parameter_pin(model)
            assert a["blind_forwards"]==60 and b["external_action_forwards"]==24
            summary[arch]={"raw_blind_patch_and_oracle_parity":True,"both_glossary_key_invariances":True,
                           "owner_only_scores_graded":True,"initialized_parameters_exact":True}
        return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage-pin")
    for name in ("e364-stage","e357-stage","e332-stage","e364-result","e357-result"):
        p.add_argument(f"--{name}",type=Path)
    a=p.parse_args()
    decks,truth=fixtures()
    result=arithmetic_fixture(decks,truth)
    fake={"all_20_development_seals_verified":False,"calibration_gate_passed":True,
          "permission":"materialize_only_registered_E377_final_generated"}
    try:
        source.final_decks(fake)
    except ValueError as error:
        assert str(error)=="E377F_release_prerequisite"
    else:
        raise AssertionError("production source permitted before complete freeze")
    result["production_final_factory_rejects_incomplete_authority"]=True
    if a.stage_pin:
        result["real_generated_checkpoint_architectures"]=real_fixture(a,decks,truth)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
