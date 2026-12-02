"""Generated-only causal coordinate checks for synthetic states and tiny BF16 Llama."""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

from common import HERE as E214, require
from crossover import Decoder, MODES
from distal_geometry import build
from geometry import raw_equal
from probe import full_fixture_rows
from symmetric_edit import BOUNDARIES, GRID, apply, plan_edits

HERE = Path(__file__).resolve().parent
MANIFESTS = ("E214_STAGE.sha256","E200_GRADER.sha256","E200_STAGE.sha256",
             "E190_STAGE.sha256","INHERITED_E180.sha256")


def fp(p):
    return sha256(p.read_bytes()).hexdigest()


def lock_and_ancestry():
    lock=json.loads((HERE/"LOCK.json").read_bytes())
    require(fp(E214/"E214_STAGE.sha256")==lock["e214_stage_manifest_sha256"]
            and fp(E214/"LAYERWISE_LOCK.json")==lock["e214_study_lock_sha256"]
            and tuple(lock["boundary_roles"])==BOUNDARIES and tuple(lock["grid_order"])==GRID
            and lock["native_fill_run"] is False and lock["native_scoring_authorized"] is False,
            "uncommitted E214 source paths or unapproved native fill")
    require(fp(HERE/"proof-e052"/"FactorialStateProjection.lean")==lock["e052_proof_sha256"]
            and fp(HERE/"proof-e052"/"lean-audit.txt")==lock["e052_audit_sha256"],
            "E052 exact-real proof or audit changed")
    for name in MANIFESTS:
        for line in (E214/name).read_text().splitlines():
            pin,f=line.split("  ",1)
            require(Path(f).name==f and fp(E214/f)==pin,"inherited E214 source-only closure changed")
    return lock


def branch(c, g):
    return f"center_{c}_slot_{g[0]}_content_{g[1]}"


def direct_anticipation(torch,lock):
    limit=lock["limits"]
    x=torch.tensor([[1.,2.,-2.,-1.,.5,-.5,3.,-.75],
                    [.25,-.75,1.,2.,-3.,1.,.125,.5]],dtype=torch.float32)
    a=torch.tensor([[.125,-.25,0.,.25,1.,0.,.5,.5],
                    [1.,0.,-.25,.125,.125,2.,.25,-.25]])
    b=torch.tensor([[.5,.25,-.5,0.,-.75,.5,0.,.25],
                    [0.,1.,0.,0.,-.25,0.,.5,.25]])
    d=torch.tensor([[.125,-.25,.75,.5,-.5,1.,.5,.25],
                    [.25,1.,-1.,.125,-.25,-1.,.75,-.25]])
    original={k:q.to(torch.bfloat16) for k,q in zip(GRID,(x-a-b+d,x-a+b-d,x+a-b-d,x+a+b+d),strict=True)}
    ant=plan_edits(torch,original,limit)
    out=ant.telemetry
    require(out["live_numerical_gate_passed"] and out["projected_interaction_coefficient_rms"]==0.
            and out["projected_bf16_cast_max_abs"]==out["rotated_bf16_cast_max_abs"]==0.
            and abs(out["rotated_interaction_coefficient_rms"]-sqrt(2)*out["raw_interaction_coefficient_rms"])<1e-15,
            "dyadic anticipation does not exhibit exact projection and rotated control")
    moved=("ab","aa","bb","ba")
    relabeled={q:original[k] for q,k in zip(GRID,moved,strict=True)}
    two=plan_edits(torch,relabeled,limit)
    for lane in ("projected","rotated"):
        require(all(raw_equal(torch,getattr(two,lane)[new],getattr(ant,lane)[old])
                    for new,old in zip(GRID,moved,strict=True)),"axis relabeling changed the four physical edits")

    z=torch.tensor([[0.,-0.,1.,-1.],[2.,3.,4.,5.]],dtype=torch.bfloat16)
    flat=plan_edits(torch,{k:z for k in GRID},limit)
    require(flat.telemetry["zero_interaction_grid_is_exact_noop"] and not flat.telemetry["live_numeric_checks"]["live"],
            "true zero interaction should leave the same signed BF16 bits")

    # Quarter-ULP movements on a large common anchor are expected to
    # disappear in BF16. The fixture registers a numerical stop by design.
    base=torch.full((2,8),64.,dtype=torch.bfloat16)
    corner=base.clone()
    corner[0,0]=64.5
    stress=plan_edits(torch,{"aa":base,"ab":base,"ba":base,"bb":corner},limit)
    require(not stress.telemetry["live_numerical_gate_passed"]
            and stress.telemetry["raw_interaction_coefficient_rms"]>0
            and stress.telemetry["projected_bf16_cast_max_abs"]>0,
            "deliberate cast-suppression failure was not caught")
    return {"dyadic_success":out,"zero_exact":flat.telemetry,"purposeful_cast_stop":stress.telemetry,
            "axis_relabeling_preserves_physical_patch":True}


def edited_one_grid(dec,boundary,b,center,lock):
    torch=dec.torch
    grids={}
    captured={}
    for g in GRID:
        mode=branch(center,g)
        logits,hidden=apply(dec,boundary,b,mode)
        grids[g]=logits
        captured[g]=hidden
    variants=plan_edits(torch,captured,lock["limits"])
    edit_logits={}
    for arm,edits in (("projected",variants.projected),("rotated",variants.rotated)):
        edit_logits[arm]={g:apply(dec,boundary,b,branch(center,g),edits[g],captured[g])[0] for g in GRID}
    return grids,edit_logits,variants.telemetry


def causal_future(dec,boundary,b,lock):
    torch=dec.torch
    row=next(i for i,size in enumerate(b.counts) if size>1)
    phys=b.target_positions[b.target_rows==row]
    at=int(phys[1].item())
    ids=b.ids.clone()
    old=int(ids[row,at].item())
    ids[row,at]=(old+11)%int(dec.model.config.vocab_size)
    require(int(ids[row,at].item())!=old,"future perturbation fixture did not mutate its carrier")
    new=replace(b,ids=ids)
    earlier=(b.target_rows!=row)|(b.target_positions<at)
    later=(b.target_rows==row)&(b.target_positions>=at)
    require(bool(earlier.any()) and bool(later.any()),"generated future guard missing exact early or late coordinate")
    caps=[]; changed=0; observations=0
    for c in ("a","b"):
        prefix,original,base_t=edited_one_grid(dec,boundary,b,c,lock)
        moved,patched,moved_t=edited_one_grid(dec,boundary,new,c,lock)
        for g in GRID:
            require(raw_equal(torch,prefix[g][earlier],moved[g][earlier]),
                    "later input affected an earlier unedited target")
            changed+=not raw_equal(torch,prefix[g][later],moved[g][later])
        for arm in original:
            for g in GRID:
                require(raw_equal(torch,original[arm][g][earlier],patched[arm][g][earlier]),
                        "later input changed an earlier target in the all-coordinate patch")
                observations+=1
        caps.append({"center_slot":c,"base_gate":base_t["live_numerical_gate_passed"],
                     "future_mutant_gate":moved_t["live_numerical_gate_passed"]})
    require(changed>0,"no positive later prediction confirmed the synthetic perturbation")
    return {"earlier_prediction_bits_equal":True,"later_base_changes":changed,
            "edited_branch_early_comparisons":observations,"numeric_gate_cross_reference":caps}


def one_boundary(dec,b,boundary,lock,run_future=True):
    torch=dec.torch
    captures={}; original={}
    for mode in MODES:
        no_hook=dec.logits(b,mode)
        gathered,state=apply(dec,boundary,b,mode)
        physical_noop,_=apply(dec,boundary,b,mode,"exact_noop",state)
        require(no_hook.dtype==torch.bfloat16 and raw_equal(torch,no_hook,gathered)
                and raw_equal(torch,no_hook,physical_noop),"gather or exact no-op changed registered raw BF16 logits")
        original[mode]=no_hook
        captures[mode]=state
    table={}
    for c in ("a","b"):
        grids={g:captures[branch(c,g)] for g in GRID}
        results=plan_edits(torch,grids,lock["limits"])
        edits={}
        for arm,variant in (("projected",results.projected),("rotated",results.rotated)):
            changed_logits=0
            for g in GRID:
                mode=branch(c,g)
                edited,_=apply(dec,boundary,b,mode,variant[g],grids[g])
                require(edited.dtype==torch.bfloat16 and bool(torch.isfinite(edited).all()),
                        "nonfinite or unintended dtype after quadrant patch")
                changed_logits+=not raw_equal(torch,original[mode],edited)
            edits[arm]=changed_logits
        table[c]={**results.telemetry,"valid_quartet_modes":len(GRID),"changed_raw_logit_modes":edits}
    safe={"no_hook_gather_and_scatter_noop_bits_equal_all_ten":True,"exact_non_target_bits_all_edits":True,
          "target_predecessor_coordinates":len(b.target_rows),"by_blind_center":table,
          "all_live_numeric_gates_passed":all(x["live_numerical_gate_passed"] for x in table.values())}
    if run_future:
        safe["teacher_forcing_future_mutation"]=causal_future(dec,boundary,b,lock)
    return safe


def tiny(lock):
    import torch
    from generated_fixture import TinyCpuStack
    from transformers import LlamaConfig,LlamaForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(lock["generated_model_seed"])
    cfg=LlamaConfig(vocab_size=160,hidden_size=32,intermediate_size=64,num_hidden_layers=8,
                    num_attention_heads=4,num_key_value_heads=2,pad_token_id=0)
    cfg._attn_implementation="sdpa"
    model=LlamaForCausalLM(cfg).eval().to(torch.bfloat16)
    b=build(torch,full_fixture_rows(lock["generated_coordinate_seed"]),64,0,"cpu")
    results={}
    with torch.inference_mode():
        for arm in ("pretrained","kam","dot"):
            stack=TinyCpuStack(model,arm)
            try:
                dec=Decoder(torch,model,stack,lambda:torch.autocast("cpu",dtype=torch.bfloat16))
                results[arm]={boundary:one_boundary(dec,b,boundary,lock) for boundary in BOUNDARIES}
            finally:
                stack.close()
    return results


def save(path,value):
    with path.open("x") as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    return fp(path)


def main(out):
    import torch
    lock=lock_and_ancestry()
    anticipated=direct_anticipation(torch,lock)
    results=tiny(lock)
    all_numeric=all(x["all_live_numeric_gates_passed"] for arm in results.values() for x in arm.values())
    state={"study":lock["study"],"device_scope":"CPU, generated only","native_fill":None,"study_role_map_loaded":False,
           "native_tokens_loaded":False,"registered_weights_loaded":False,"proof_sha256":lock["e052_proof_sha256"],
           "protocol_sha256":fp(HERE/"PROTOCOL.md"),"lock_sha256":fp(HERE/"LOCK.json"),
           "procedural_generated_checks_passed":True,"direct_anticipation":anticipated,
           "tiny_generated_runtime":results,"tiny_all_live_numeric_gates_passed":all_numeric,
           "generated_native_continuation_status":"registered_gpu_generated_admission_required" if all_numeric else "tiny_numerical_stop"}
    print("E222 generated only",state["generated_native_continuation_status"],save(out,state))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args().output)
