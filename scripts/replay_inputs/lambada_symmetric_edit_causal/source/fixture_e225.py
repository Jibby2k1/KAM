"""Generated-only E225 causal wiring, case-alignment and sealed stops."""
from argparse import ArgumentParser
from contextlib import nullcontext,redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from common import key, read, require, write
from crossover import Decoder
from distal_geometry import build
from probe import full_fixture_rows
from causal_e225 import (ACTIVE, ARMS, CENTERS, HERE, MODES, SITES, check_e222, configure, numeric_pool,
                         pool_pass, sha, suite)
import grade_e225 as grade
import run_e225 as reader


def live_tiny(e222,lock):
    import torch
    from generated_fixture import TinyCpuStack
    from transformers import LlamaConfig,LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(lock["generated_seed"])
    c=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=8,
                  num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    c._attn_implementation="sdpa"
    model=LlamaForCausalLM(c).eval().to(torch.bfloat16)
    b=build(torch,full_fixture_rows(lock["generated_seed"]+1),64,0,"cpu")
    stack=TinyCpuStack(model,"pretrained")
    try:
        with torch.inference_mode():
            dec=Decoder(torch,model,stack,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
            baseline,edits,telemetry=suite(dec,b,e222,compare_no_hook=True)
            require(all(baseline[m]==dec.evaluate(b,m) for m in MODES),
                    "original generated E200 likelihood reductions differ by combined capture")
            require(all(v[m][0]["target_tokens"]==b.counts[0] for q in edits.values() for v in q.values() for m in ACTIVE),
                    "edited generated likelihood reduction changed target steps")
    finally:
        stack.close()
    summary=numeric_pool([telemetry],e222,len(b.gold))
    require(pool_pass(summary) and telemetry["raw_noop_bit_comparisons"]==20,
            "generated tiny pooled gate or no-op census failed")
    return {"tiny_untouched_sites":summary,"complete_no_op_parity":True,"ten_original_nll_greedy_reductions_exact":True,
            "no_op_logits_compared":telemetry["raw_noop_bit_comparisons"],"target_steps":len(b.gold)}


def sealed_gate(tmp,cfg,e214,source,e222,lock):
    check_legacy={"earlier_prediction_bits_equal":True,"later_base_changes":1,"edited_branch_early_comparisons":16,
                  "numeric_gate_cross_reference":[{"base_gate":True,"future_mutant_gate":True}]}
    joint={"no_hook_gather_and_scatter_noop_bits_equal_all_ten":True,"exact_non_target_bits_all_edits":True,
           "all_live_numeric_gates_passed":True,"by_blind_center":{c:{"live_numerical_gate_passed":True} for c in CENTERS}}
    shape={str(w["ceiling"]):{s:{**joint,"target_predecessor_coordinates":cfg["batch"]*w["max_target_tokens"]} for s in SITES}
           for w in source["width_buckets"]}
    reports={key(c):{"widths":shape,"teacher_forcing":dict.fromkeys(SITES,check_legacy)} for c in e214["checkpoints"]}
    r={"study":e222["study"],"native_fill":None,"native_wire_available":False,"role_map_available":False,
       "generated_only":True,"runtime":cfg["runtime"],"e214_loaded_same_model_registry":True,
       "generated_numeric_and_raw_parity_passed":True,"protocol_sha256":lock["e222_protocol_sha256"],
       "lock_sha256":lock["e222_lock_sha256"],"elapsed_seconds":7.,"peak_device_bytes":10,"generated_reports":reports}
    good=tmp/"mock-e222-positive.json"
    pin=write(good,r)
    require(check_e222(good,pin,cfg,e214,source,e222,lock)["generated_e222_shape_and_precision_admission"],
            "strict generated-only receipt schema rejected synthetic complete result")
    bad=tmp/"mock-e222-stopped.json"
    pin=write(bad,{**r,"generated_numeric_and_raw_parity_passed":False})
    a=SimpleNamespace(e222_receipt=bad,e222_pin=pin,held=tmp/"do-not-read",work=tmp/"frozen-out")
    with patch.object(reader,"runtime",side_effect=AssertionError("activated model before E222 admission")),          patch.object(reader,"native",side_effect=AssertionError("called private native path before release")):
        try:
            reader.run(a)
        except ValueError:
            term=read(a.work/"terminal.json")
            require(term["held_wire_opened"] is False and term["grade_ready"] is False,"failed dependency became native access")
        else:
            raise AssertionError("failed E222 allowed the future stage")
    return True


def fixture_row(i,nll,greedy=1):
    return {"id":i,"context_tokens":48,"target_tokens":1,"word_nll":float(nll),
            "greedy_tokens":greedy,"greedy_word":greedy}


def report_fixture(lock):
    n=8
    roles={}
    original={m:[fixture_row(i,8.) for i in range(n)] for m in MODES}
    patch_cells={s:{a:{m:[fixture_row(i,8.) for i in range(n)] for m in ACTIVE} for a in ARMS} for s in SITES}
    for i in range(n):
        true=CENTERS[i%2]
        normal=CENTERS[(i//2)%2]
        roles[str(i)]={"target_center":true,"target_neighbors":normal}
        both=f"center_{true}_slot_{normal}_content_{normal}"
        original[both][i]=fixture_row(i,6.)
        for s in SITES:
            patch_cells[s]["rotated"][both][i]=fixture_row(i,6.125)
            patch_cells[s]["projected"][both][i]=fixture_row(i,6.5,0)
    private={"original":original,"patched":patch_cells}
    use={**lock,"native_words":n,"paired_source_draws":{"seed":225731,"count":256}}
    tree=grade.vectors({c:grade.oriented(private,roles,c) for c in grade.ROLES})
    r=grade.aggregate(tree,use)
    sums=r["within_center_paired_contrasts"]["true_center"][SITES[0]]
    require(grade.decision(r,use)["both_co_endpoints_and_baselines_passed"] and
            sums["true_joint_projected_minus_rotated_word_nll"]=={"point":.375,"conditional_paired_95":[.375,.375]}
            and sums["interaction_rotated_minus_projected"]=={"point":.375,"conditional_paired_95":[.375,.375]}
            and sums["greedy_word_exact_penalty_rotated_minus_projected"]["point"]==1.
            and r["within_center_paired_contrasts"]["sham_center"][SITES[0]]["interaction_rotated_minus_projected"]["point"]==0.,
            "frozen physical roles, paired causal differences or separate greedy penalty wrong")
    sums["interaction_rotated_minus_projected"]["point"]=0.09
    require(not grade.decision(r,use)["both_co_endpoints_and_baselines_passed"],
            "strong alternate layer or word-NLL effect rescued a failed co-primary interaction threshold")
    return True


def parity_first(tmp,lock,source,e214):
    n=source["rows"]
    tag=key(lock["model"])
    old={m:[fixture_row(i,0.) for i in range(n)] for m in MODES}
    now={m:[fixture_row(i,0.) for i in range(n)] for m in MODES}
    now[MODES[-1]][-1]["word_nll"]=-0.
    current=(tag,{"original":now},{},{"dependent_e222_sha256":"f"*64,"runtime":{}})
    a=SimpleNamespace(run=tmp/"fixture-causal",e200_run=tmp/"fixture-earlier",roles=tmp/"protected",
                      seal="f"*64,output=tmp/"count-only-stop")
    with patch.object(grade,"read_seal",return_value=current),patch.object(grade,"parent_records",return_value={tag:old}),          patch.object(grade,"checked",side_effect=AssertionError("opened roles before exact E200 equality")),redirect_stdout(StringIO()):
        try:
            grade.grade(a)
        except SystemExit as stopped:
            result=read(a.output)
            require(stopped.code==2 and result["roles_opened"] is False
                    and result["historical_scalar_parity"]["rows"]==2560
                    and not result["historical_scalar_parity"]["passed"],"E200 signed-zero mismatch did not fail closed")
        else:
            raise AssertionError("historical strict mismatch activated scoring")
    return True


def main(output):
    cfg,_,e214,source,_,_,e222,lock=configure()
    numerical=live_tiny(e222,lock)
    with TemporaryDirectory(prefix="e225-generated-local-") as d:
        tmp=Path(d)
        external=sealed_gate(tmp,cfg,e214,source,e222,lock)
        parity=parity_first(tmp,lock,source,e214)
    effects=report_fixture(lock)
    print("E225 generated-only setup",write(output,{"study":lock["study"],"generated_only":True,"native_fill":None,
        "raw_native_tokens_weights_or_roles_loaded":False,
        "proof_and_external_scope_checked":True,"mock_e222_dependency_stop_before_wire":external,
        "mock_historical_signed_zero_stop_before_roles":parity,"frozen_co_endpoint_thresholds_and_primary_site":effects,
        "protocol_sha256":sha(HERE/"PROTOCOL_E225.md"),"lock_sha256":sha(HERE/"E225_LOCK.json"),**numerical},sync=True))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args().output)
