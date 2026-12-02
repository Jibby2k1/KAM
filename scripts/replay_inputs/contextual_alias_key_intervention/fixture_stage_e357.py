"""Replay all four real CPU decoder pathways and independently test the paired reducer."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

import run_e357 as e


def synthetic_gates(keys):
    zero={k:[0.]*e.COMPONENTS for k in keys}
    rows={}
    for seed,family in e.ROSTER:
        item=deepcopy(zero)
        quiet="nonrequested_key_only/"
        request="requested_key_only/"
        item["source/aligned"]=[.25]*e.COMPONENTS
        item["source/inverted"]=[.10]*e.COMPONENTS
        item["source/shuffled"]=[.17]*e.COMPONENTS
        item[request+"donor_rank_both"]=[.65]*e.COMPONENTS
        item[quiet+"donor_rank_both"]=[.10]*e.COMPONENTS
        item[request+"donor_signed_margin"]=[2.]*e.COMPONENTS
        item[quiet+"donor_signed_margin"]=[-.5]*e.COMPONENTS
        item[request+"first_alias_strict_all_both_directions"]=[.20]*e.COMPONENTS
        item[quiet+"first_alias_strict_all_both_directions"]=[.01]*e.COMPONENTS
        item[request+"first_equal_strict_all_both_directions"]=[.90]*e.COMPONENTS
        item[quiet+"first_equal_strict_all_both_directions"]=[.90]*e.COMPONENTS
        rows[seed,family]={"component_means":item}
    good=e.numerical_reduce(rows)
    assert all(good["decisions"].values())
    contrast=good["matched_comparisons"]["requested_minus_nonrequested_signed_margin"]
    assert contrast["units"]=="score_units" and contrast["point"]==2.5 \
        and contrast["fixed_seed_paired_component_interval_95"]==[2.5,2.5]
    for seed,family in e.ROSTER:
        rows[seed,family]["component_means"]["source/inverted"]=[.25]*e.COMPONENTS
    bad=e.numerical_reduce(rows)
    assert not bad["decisions"]["orientation_specificity"] and not bad["decisions"]["complete_causal_answer_transfer"]
    assert bad["decisions"]["output_effect_gate_alone"] and bad["decisions"]["causal_attention_margin"]


def main():
    parser=ArgumentParser()
    parser.add_argument("--e332-stage",type=Path,required=True)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    p,cfg,source,base,inherited,geom=e.engine(args.e332_stage)
    _=cfg.old.runtime(p,"cpu")
    whole,seal=e.fresh(p,source,geom)
    assert e.toy_signed_witness("cpu")
    require_pairs=()
    for fam in e.FAMILIES:
        m=cfg.old.make(p,e.SEEDS[0],fam,"cpu").eval().requires_grad_(False)
        model_pin=base.parameter_pin(m)
        measured=[]
        for left in (0,len(whole.labels[0])-64):
            observed=e.batch(p,cfg.old,base,m,whole,left,"cpu")
            # Identity independently preserves both candidate and full output readouts.
            assert all(np.array_equal(v, observed["raw/"+k.removeprefix("identity/")])
                       for k,v in observed.items() if k.startswith("identity/"))
            measured.append(observed)
        assert model_pin==base.parameter_pin(m)
        require_pairs=tuple(measured[0])
    synthetic_gates(require_pairs)
    result={"study":e.STUDY,"protocol_sha256":e.PROTOCOL_SHA,"CPU_generated_no_parent_weights":True,
            "complete_four_family_real_decoder_cpu_probe":True,"exact_full_14_forward_grid_per_batch":True,
            "first_and_last_real_B64_groups_checked_per_family":True,"synthetic_paired_20_cell_gate_and_failure":True,
            "same_record_hybrid_selected_score_check":True,"source":seal,"readout_metric_count":len(require_pairs)}
    if args.receipt:
        e.write(args.receipt,result)
    print("Verified generated 384-context source, four real inherited CPU decoders, and matched 20-cell reducer.")


if __name__=="__main__":
    main()
