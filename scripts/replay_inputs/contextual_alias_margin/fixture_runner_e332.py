"""Independent generated closure covering checkpoint restore and aggregate gates."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from time import monotonic

import numpy as np
import torch

from aggregate_e332 import design, reduce
from margins_e332 import PAIRINGS, build_views, require
from run_e332 import (canary, engine, generated, generated_admission, load_model, panel_run, read_auth)


def reject(action,message):
    try:
        action()
    except ValueError as e:
        require(message in str(e), "fixture_rejected_for_wrong_reason")
    else:
        raise AssertionError("expected_generated_malformed_case_failure")


def fake_reduce(p):
    all_cells={}
    for i,seed in enumerate(p["paired_seeds"]):
        for family in p["arms"]:
            for objective in ("answer-only","true-address","sham-address"):
                row = {"by_width":{}}
                for w in ("48","80"):
                    fake = {}
                    for ctrl in PAIRINGS:
                        num = 128 if objective=="true-address" and ctrl=="true_swap" and i<4 else 0
                        fake[ctrl] = [{"contexts":32,"strict_terms":num,"complete_contexts":num//8,
                                       "first_alias_strict_terms":num//2,"query_robust":num,"key_robust":0,
                                       "signed_query_minus_key_sum":num,"contexts_with_any_reversal":num//4,
                                       "shuffled_strict_terms":0} for j in range(12)]
                    answer={metric:.5 for metric in ("equality_accuracy","equality_strict","equality_nll",
                                                     "first_accuracy","first_strict","first_nll")}
                    row["by_width"][w] = {"paired_component_reductions":fake,"native_original":{"answer":answer}}
                all_cells[seed,family,objective]=row
    outcome = reduce(p,all_cells)
    main = outcome["by_width"]["48"]
    assert main["registered_localization_gate_at_this_width"] is True
    for item in main["matched_second_block_equality"].values():
        assert item["positive_seeds"]==4 and np.isclose(item["point_pp"],40)
        assert np.allclose(item["paired_component_interval_95_pp"],[40,40])
    assert main["conditional_cross_score_route_by_objective"]["true-address"]["dominant_cross_score_interpretation"]=="query_robust"
    assert main["conditional_cross_score_route_by_objective"]["answer-only"]["conditional_defined_draws"] is None
    reject(lambda:reduce(p,dict(list(all_cells.items())[:-1])),"incomplete_60_cell_telemetry")
    assert np.all(design().sum(1)==12)
    return {"60_cells":True,"paired_group_inference_exact_constant_case":True,
            "four_favorable_seed_gate":True,"empty_conditional_scope_withheld":True}


def auth_fixture(p,cfg,canary_result,path):
    old=cfg.old
    it = path/"physical.json"
    pin = old.seal(it,canary_result)
    reject(lambda:generated_admission(it,pin,p,cfg,canary_result["stage_manifest_sha256"]),
           "positive_generated_physical_admission_required")
    case = [{"slot":i,"seed":s,"family":a,"objective":o} for i,(s,a,o) in enumerate(cfg.cells(p))]
    for prior_held_eligibility in (False,True):
        file = path/f"owner-auth-{int(prior_held_eligibility)}.json"
        binding = {"study":"kam-e332-contextual-alias-margin-v1","manifest_sha256":"a"*64,
                   "verified_native_E322_summary":True,"all_60_final_checkpoint_file_checks":True,
                   "independent_of_original_release_result":True,"held_authority_granted":False,
                   "E322_release_was":prior_held_eligibility,"final_roster":case}
        sha = old.seal(file,binding)
        got = read_auth(SimpleNamespace(authorization=file,authorization_pin=sha,stage_pin="a"*64),p,cfg)
        assert got==binding


def independent_panel(p, source, width):
    import source_e301 as generator

    # Generate brand-new synthetic material with the same 384x8 structural
    # census. Unlike actual E322 development, its alias domains and RNG are
    # independent and this fixture never invokes source.development().
    edges = tuple(source.pair_plan(p)["fit"][:12])
    pairs = np.repeat(source.directed(edges), 16, axis=0)
    built = np.random.Generator(np.random.PCG64(332183)).permutation(pairs)
    return generator.materialize(p,built,332197,332233,width)


def main():
    p,cfg,source,reader,release,_,base = engine()
    old=cfg.old
    fake=fake_reduce(p)
    can = canary(p,cfg,source,reader,base,"cpu","f"*64)
    assert can["passes"] is False
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        auth_fixture(p,cfg,can,root)
        archived = {}
        for width,arm in ((48,"wide-affine"),(80,"bank-qk-silu")):
            seed=332263+width
            m=old.make(p,seed,arm,"cpu").eval()
            # Nonzero fresh optimizer-like displacement without fitting or
            # reading a real checkpoint. This breaks identical initialization.
            rng=torch.Generator().manual_seed(seed+1)
            with torch.no_grad():
                for w in m.parameters():
                    w.add_(torch.randn(w.shape,generator=rng)*.005)
            path=root/f"generated-{width}.pt"
            produced=old.checkpoint(path,m)
            validated={"final_file_sha256":produced["checkpoint_sha256"],"final_tensor_sha256":produced["tensors_sha256"]}
            reload=load_model(old,p,base,"cpu",arm,seed,path,validated)
            error={**validated,"final_tensor_sha256":"0"*64}
            reject(lambda:load_model(old,p,base,"cpu",arm,seed,path,error),"tensor_digest_differs")
            x,y=generated(width)
            views=build_views(x,y,ordinary=False)
            at=source.positions_for_support(p,x,y)
            expected=reader.summarize(reader.score(p,reload,reader.tensor_deck(x,y,at,"cpu"),"cpu"))
            actual=panel_run(old,reader,base,reload,views,x,y,at.target,"cpu",monotonic(),expected=expected)
            assert actual["native_original"]==expected and base.parameter_pin(reload)==validated["final_tensor_sha256"]
            assert actual["exact_E322_reference_metrics_replayed"] is True and actual["b64_forward_calls"]==7
            wrong=deepcopy(expected)
            wrong["answer"]["equality_nll"]+=.001
            reject(lambda:panel_run(old,reader,base,reload,views,x,y,at.target,"cpu",monotonic(),expected=wrong),
                   "archived_development_metrics_replay_failed")
            grouped_x,grouped_y=independent_panel(p,source,width)
            exact=build_views(grouped_x,grouped_y,ordinary=True)
            assert len(set(exact.paired_index))==12 and len(set(exact.directed_index))==24
            assert len(exact.null_flip)==384 and exact.null_flip.sum()==192
            assert all(np.bincount(exact.paired_index)==32)
            archived[str(width)]={"archive_style_tensor_authentication":True,"exact_native_archive_style_score_replay":True,
                                  "wrong_tensor_hash_and_native_endpoint_denied":True,
                                  "independent_384_context_geometry":True}
    print(json.dumps({"native_gpu_physically_exercised":False,"original_E322_checkpoint_reads":0,
                      "held_or_original_E322_dev_panels_constructed_or_read":False,
                      "generated_stock_recorder_checks_by_family_and_width":{
                         a:{w:r["run_instrumented_stock_and_trace_checks_pass"] for w,r in d.items()}
                         for a,d in can["generated_all_four_families_both_widths"].items()},
                      "generated_archive_synthetic":archived,"reducer_fixture":fake,
                      "CPU_admission_explicitly_rejected_for_physical_replay":True,
                      "auth_reference_does_not_require_E322_held_release":True,
                      "runtime":can["runtime"]},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
