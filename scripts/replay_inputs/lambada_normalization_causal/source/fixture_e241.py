"""E241 generated exact implementations, pooled gate, and role custody fixtures."""
from argparse import ArgumentParser
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from common import read, require, write
from crossover import Decoder
from distal_geometry import build
from generated_fixture import TinyCpuStack
import grade_e241
from late_e241 import ARMS, CENTERS, METHODS, pool, setup, suite
from normalizer_e232 import suite as reference_suite
from probe import timing_rows
from run_e241 import future_gate
from verify_e232 import EXPECTED_COUNTS


def live(lock, limits):
    import torch
    from transformers import LlamaConfig,LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(232529)
    cfg = LlamaConfig(vocab_size=160, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, pad_token_id=0)
    cfg._attn_implementation = "sdpa"
    model = LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(.51,1.71,32).to(torch.bfloat16))
    stack = TinyCpuStack(model,"pretrained")
    dec = Decoder(torch,model,stack,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
    try:
        with torch.inference_mode():
            rows = timing_rows([(95,2)]*8,232530)
            b = build(torch,rows,96,0,"cpu")
            old, o = reference_suite(dec,b,limits)
            new, n = suite(dec,b,limits)
            require(old == new and o["parity_counts"] == n["parity_counts"] == EXPECTED_COUNTS and
                    set(n["by_blind_center"]) == set(CENTERS), "Generated reproduced E232 execution changed")
            for center in CENTERS:
                old_values, new_values = o["by_blind_center"][center], n["by_blind_center"][center]
                require({k:v for k,v in new_values.items() if k!="head_input_movements"} == old_values,
                        "Generated original E232 telemetry changed")
                require(set(new_values["head_input_movements"]) == set(METHODS), "Missing realized movements")
            future = future_gate(dec,0,lock,limits,device="cpu")
    finally:
        stack.close()
    return {"e232_all_original_arms_and_numerics_identical":True, "future_earlier_exact":future["earlier_exact_comparisons"],
            "future_later_arm_sensitive":all(future["later_changed_modes_by_arm"].values())}


def pooled(lock, source, limits):
    value = {"positions":8,"hidden_width":4096,"pointwise_rounding_bound_max_abs_excess":0.,
             "planned_effect_tolerance":1e-6,"planned_marginal_max_abs_error":0.,
             "raw_interaction_coefficient_rms":.5,"projected_interaction_coefficient_rms":.005,
             "rotated_interaction_coefficient_rms":.7,"projected_realized_displacement":.49,
             "rotated_realized_displacement":.51,"projected_bf16_cast_rms":.001,"rotated_bf16_cast_rms":.001,
             "projected_intercept_first_second_rms_drift":[.001]*3,
             "rotated_intercept_first_second_rms_drift":[.001]*3,"live_numerical_gate_passed":True}
    gain = {"gain_ratio_min":.99,"gain_ratio_max":1.01,"gain_ratio_minus_one_rms":.01,
            "actual_normalized_gain_change_rms":.02,"ideal_after_gamma_gain_change_rms":.021,
            "actual_minus_ideal_bf16_pipeline_rms":.001,"raw_frozen_recomputed_changed":10}
    cells = {"pre":value,"post":value,"gain_diagnostics":{d:[gain]*4 for d in ("projected","rotated")},
             "head_input_movements":{m:{"projected":.49,"rotated":.51} for m in METHODS}}
    generated = []
    tail = 27
    for x in source["width_buckets"]:
        width, words = x["ceiling"],x["rows"]
        for offset in range(0,words,8):
            n = min(8,words-offset)
            extra = min(tail,n) if x["max_target_tokens"] == 2 else 0
            tail -= extra
            bundle = {c:deepcopy(cells) for c in CENTERS}
            for z in bundle.values():
                z["pre"]["positions"] = n+extra
                z["post"]["positions"] = n+extra
            generated.append({"index":len(generated),"width":width,"target_steps":n+extra,"hidden_width":4096,
                              "full_shape":[n,width],"parity_counts":EXPECTED_COUNTS,"seconds":1.,
                              "by_blind_center":bundle})
    positive = pool(generated,lock,limits,source)
    require(positive["all_passed"] and positive["target_steps"] == 283, "Generated complete pooled gate failed")
    for g in generated:
        g["by_blind_center"]["b"]["head_input_movements"]["pre_frozen_gain"]["rotated"] = .6
    bad = pool(generated,lock,limits,source)
    require(not bad["all_passed"] and bad["by_blind_center"]["a"]["passed"] and
            not bad["by_blind_center"]["b"]["normalized_head_input_movements"]["pre_frozen_gain"]["passed"] and
            bad["by_blind_center"]["b"]["normalized_head_input_movements"]["post"]["passed"],
            "One method's movement miss did not stop all release")
    return {"fixed_native_denominator_fixture":True,"thin_frozen_movement_miss_stops_release":True}


def roles_blocked(lock, inputs):
    with TemporaryDirectory(prefix="e241-fixture-") as root:
        a = SimpleNamespace(roles=Path(root)/"protected", output=Path(root)/"status",seal="f"*64)
        with patch.object(grade_e241,"setup",return_value=(lock,{},inputs)), \
             patch.object(grade_e241,"current",return_value=({},{})), \
             patch.object(grade_e241,"historical_checks",return_value={"passed":False}), \
             patch.object(grade_e241,"checked",side_effect=AssertionError("Roles opened before exact historical parity")), \
             redirect_stdout(StringIO()):
            try:
                grade_e241.grade(a)
            except SystemExit as code:
                require(code.code == 2 and read(a.output)["roles_opened"] is False,"Historical stop lost custody")
            else:
                raise AssertionError("Failed historical parity released roles")
    return True


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lock,_,inputs=setup()
    _,_,_,source,_,_,e222,_=inputs
    print(write(a.output,{"generated_only":True,"native_read":False,"prior_e232_gate_independently_replayed":True,
         **live(lock,e222["limits"]),**pooled(lock,source,e222["limits"]),
         "role_access_after_negative_exact_historical_stop":not roles_blocked(lock,inputs)},sync=True))
