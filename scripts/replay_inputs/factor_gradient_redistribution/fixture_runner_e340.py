"""Locally test E340's new generated arms, probes, readbacks and score reduction."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from balance_e340 import CounterAudit
from run_e340 import (checkpoint, causal_readout, counters_match, exact_cell_order, full_probes, inputs,
                      null_energy, probe_prematerialize, reduce_local, run_train, tape)
from source_e340 import need, plan


def synthetic_outcome(lock, denominator):
    demo={**lock,"bootstrap_draws":31}
    rows={}
    for seed,arch,arm in exact_cell_order(lock):
        error=.4 if arm=="balanced" else .65
        rows[(seed,arch,arm)]={"normalized_affine_sse_by_ordered_group_and_block":(denominator*error).tolist(),
                              "native_late_nmse_by_ordered_episode":[.7]*lock["causal_development_episodes"]}
    r=reduce_local(demo,rows,denominator.tolist(),{})
    need(r["both_architectures_pass_development_only"] is True and all(
        x["same_seed_positive_both_and_competent_count"]==5 for x in r["prespecified_by_architecture"].values()),
        "synthetic_same_seed_reduction_failed")
    arch=lock["architectures"][0]
    for seed in lock["seeds"][:2]:
        rows[(seed,arch,"balanced")]["normalized_affine_sse_by_ordered_group_and_block"]=(denominator*.95).tolist()
    miss=reduce_local(demo,rows,denominator.tolist(),{})
    need(miss["both_architectures_pass_development_only"] is False and
         miss["prespecified_by_architecture"][arch]["same_seed_positive_both_and_competent_count"]==3,
         "synthetic_failed_same_seed_gate_not_retained")


def main():
    p=ArgumentParser(description=__doc__)
    for key in ("e337-stage","e337-safe","canary"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    lock=plan()
    c=inputs(a,lock)
    runtime=c.prior.runtime(c.model_plan,"cpu")
    generated=tape(c,"generated_canary",lock["generated_canary_seed"])
    dev=tape(c,"causal_development",lock["causal_development_seed"])
    carriers=probe_prematerialize(c)
    expected=null_energy(c,carriers[1])
    need(len(generated.x)==720 and generated.receipt["x_sha256"]==c.physical["canary_tape"]["x_sha256"],
         "generated_canary_carrier_mismatch")
    synthetic_outcome(lock,expected)
    fixtures={}
    with TemporaryDirectory() as d:
        for arch in lock["architectures"]:
            initial=set()
            for arm in lock["arms"]:
                model=c.prior.model(c.model_plan,lock["generated_canary_seed"],arch,"cpu")
                opt=c.prior.optimize(c.model_plan,model,"cpu")
                start=c.prior.weight_pin(model)
                initial.add(start)
                observations={0:None,1:None}
                stats=run_train(c,model,opt,generated.fields()[:3],arm,0,2,"cpu",CounterAudit(),observations)
                need(counters_match(stats["counts"],2,arm) and all(v is not None for v in observations.values()),
                     "local_actual_training_or_selected_norm_probe_failed")
                current=checkpoint(c,Path(d)/f"{arch}-{arm}.pt",model)
                need(current["tensor_sha256"]!=start,"local_train_did_not_update_model")
                ordinary, per_episode=causal_readout(c,model,dev,"cpu")
                summary,sse,null=full_probes(c,model,carriers,"cpu")
                need(len(per_episode)==384 and ordinary["scores"]["adapted"]["late"]["episodes"]==384 and
                     sse.shape==(192,2) and np.array_equal(null,expected) and
                     summary["surfaces"]["oracle_teacher_features"]["joint_r2"]["raw_identity"]==1 and
                     c.prior.weight_pin(model)==current["tensor_sha256"],"local_feature_or_causal_roles_failed")
                fixtures[f"{arch}/{arm}"]={"updated_two_full_B12x24_steps":True,"new_generated_checkpoint_roundtrip":True,
                                          "full_probe_groups":192,"causal_development_episodes":384,
                                          "strict_shared_reference_and_baselines":True}
            need(len(initial)==1,"local_objective_initial_state_differs")
    print(json.dumps({"generated_only":True,"original_weights_or_held_reads":0,"fixture_GPU_used":False,
                      "runtime":runtime,"positive_and_negative_30_cell_reducer":True,
                      "certified_physical_metadata_read_only":True,"generated_canary_x_prequalified":True,
                      "original_native_canary_full_tape_matches_local_runtime":generated.receipt==c.physical["canary_tape"],
                      "actual_local_training_cells":fixtures},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
