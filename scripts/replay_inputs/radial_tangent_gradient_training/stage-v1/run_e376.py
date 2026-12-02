"""Fifty matched generated fits with shared-dose radial and tangent policies."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter


STUDY="kam-e376-shared-dose-radial-tangent-fit-v1"
PROTOCOL="1a6d5d473a20018f2a25570c1d0c68349a154e8105d2652ed9e9544a2575ce3b"
E374_STAGE="c5585ab247619a85afc4752d815af1c59e6a750ee399de0db51fc00b9ffe4d1f"
E374_CANARY="090dcc3652198f116b293d98ce5e1d6ba9248db9a7215d1273a20fd5ba4eaa77"
E340_PARENT="cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e"
ARM_ORDER=("native","full_decrease","tangent_decrease","radial_decrease","scale_only")


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(item):
    return sha256(item.read_bytes()).hexdigest()


def scope(args):
    here=Path(__file__).resolve().parent
    protocol=digest(here/"PROSPECTIVE_E376.md")
    need(protocol==PROTOCOL,"registered_E376_prospective_changed")
    manifest=here/"E376_STAGE.sha256"
    need(digest(manifest)==args.e376_stage_sha256,"unexpected_E376_stage_manifest")
    for line in manifest.read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        item=here/name
        need(item.resolve().parent==here and digest(item)==expected,"own_E376_source_changed")
    root=args.e374_stage.resolve()
    index=root/"E374_STAGE.sha256"
    need(digest(index)==E374_STAGE,"armed_E374_source_stage_changed")
    for line in index.read_text().splitlines():
        expected,name=line.split(maxsplit=1)
        item=root/name
        need(item.resolve().parent==root and digest(item)==expected,"exact_parent_operator_missing_or_changed")
    sys.path.insert(0,str(root))
    inherited=import_module("run_e374")
    need(Path(inherited.__file__).resolve()==root/"run_e374.py" and inherited.ARMS==ARM_ORDER,
         "unexpected_E374_operator_module")
    _,reader,_,_,context,prepared,runtime,operations=inherited.decoder_context(args)
    gate=reader.read(args.e374_canary,E374_CANARY)
    need(gate["passes"] and gate["runtime"]==runtime and gate["generated_only"] is True
         and gate["E360_stage_sha256"]==inherited.E360_STAGE
         and gate["reported_cohort_is_independent_generated_no_parent_fit_opened"] is True
         and set(gate["by_architecture"])==set(context.lock["architectures"])
         and all(row["native_optimizer_state_exact_steps"]==8 and row["common_edit_active_steps"]>=2
                 for row in gate["by_architecture"].values()),"original_E374_physical_gate_not_met")
    return protocol,inherited,reader,context,prepared,runtime,operations


def engagement(arm,edit):
    if arm in ("native","full_decrease"):
        return edit.edit_active
    if arm=="scale_only":
        return abs(edit.scale-1)>.02
    index=1 if arm=="tangent_decrease" else 2
    return edit.cross_norms[index]*edit.strength*edit.scale>.02*edit.stock_norm


def train(args):
    import torch

    start=perf_counter()
    protocol,operator,parent,c,prepared,runtime,operations=scope(args)
    history=parent.read(args.e340_development,E340_PARENT)
    need(history["all_30_matched_fit_terminals_authenticated"] is True and
         history["all_parent_held_roles_remain_closed"] is True,"E340_exact_matched_source_not_admitted")
    cells=tuple((seed,arch,arm) for seed in c.lock["seeds"] for arch in c.lock["architectures"] for arm in ARM_ORDER)
    need(len(cells)==50 and 0<=args.cell<len(cells),"unexpected_E376_roster_cell")
    seed,arch,arm=cells[args.cell]
    fit=parent.tape(c,"fit",seed)
    development=parent.tape(c,"causal_development",c.lock["causal_development_seed"])
    need(fit.receipt==prepared["roles"]["fit"][str(seed)] and
         development.receipt==prepared["roles"]["causal_development"],"exact_tape_commitments_changed")
    native=history["matched_fit_telemetry_aggregate"][f"{seed}/{arch}/native_teacher"]
    model=c.prior.model(c.model_plan,seed,arch,"cuda").train()
    optimizer=c.prior.optimize(c.model_plan,model,"cuda")
    data=tuple(t.to("cuda") for t in fit.fields()[:3])
    size=c.lock["batch_episodes"]
    ages=c.lock["ages"]
    stock_matches={}
    observed={}
    overall=Counter()
    measurements=[]
    last=0
    final=None
    torch.cuda.reset_peak_memory_stats()
    for age in ages:
        model.train()
        counts=Counter()
        clocks=None
        if age:
            def train_segment():
                for index in range(last,age):
                    if index%64==0:
                        parent.time_guard(c,start,"cuda")
                    payload=tuple(v[index*size:(index+1)*size] for v in data)
                    _,edit=operator.same_step(model,optimizer,c,arm,payload,operations)
                    counts["engaged" if engagement(arm,edit) else "inactive"]+=1
                    ratio=edit.updated_norms[arm]/edit.stock_norm if edit.stock_norm>1e-12 else 1.
                    audit=edit.component_audit
                    measured=(edit.strength,edit.scale,ratio,audit["raw_tangent_norm"],audit["raw_radial_norm"])
                    need(all(isfinite(v) for v in measured),"live_gradient_measurement_is_nonfinite")
                    measurements.append(measured)
            _,elapsed,device=c.prior.clocks("cuda",train_segment)
            clocks={"wall_s":elapsed,"device_s":device}
            parent.optimizer_age(model,optimizer,age)
        identity=c.prior.weight_pin(model)
        if arm=="native" or age==0:
            need(identity==native["ages"][str(age)]["new_checkpoint"]["tensor_sha256"],
                 "native_or_initial_weight_identity_mismatch")
            stock_matches[str(age)]=True
        (summary,final),cw,ce=c.prior.clocks("cuda",lambda:parent.causal_readout(c,model,development,"cuda"))
        if arm=="native":
            need(summary==native["ages"][str(age)]["causal_development"],"native_development_summary_changed")
        observed[str(age)]={"weight_tensor_sha256":identity,"causal_development":summary,
                            "update_clocks":clocks,"causal_wall_s":cw,"causal_event_s":ce,"engagement":dict(counts)}
        overall.update(counts)
        last=age
    probes=parent.probe_prematerialize(c)
    (geom,err,denom),pw,pe=c.prior.clocks("cuda",lambda:parent.full_probes(c,model,probes,"cuda"))
    need(arm!="native" or geom==native["new_E337_affine_probe"],"native_affine_probe_scores_changed")
    need(c.source.typed_pin(denom,"<f8")==prepared["ordered_assessment_teacher_null_sha256"] and
         len(measurements)==sum(overall.values())==c.lock["fit_updates"],"computed_fit_census_changed")
    parent.time_guard(c,start,"cuda")
    folder=args.output/f"cell-{args.cell:02d}"
    folder.mkdir(mode=0o700)
    checksum=parent.write(folder/"development.private.json",{"study":STUDY,"cell":args.cell,
        "scores":err.tolist(),"null":denom.tolist(),"late":final})
    names=("strength","shared_scale","applied_to_stock_encoder_norm_ratio","raw_tangent_norm","raw_radial_norm")
    return parent.write(folder/"terminal.safe.json",{"study":STUDY,"status":"complete","protocol_sha256":protocol,
        "stage_manifest_sha256":args.e376_stage_sha256,
        "cell":args.cell,"seed":seed,"architecture":arch,"arm":arm,"runtime":runtime,
        "E374_generated_sha256":E374_CANARY,"E340_development_sha256":E340_PARENT,
        "E340_preparation_sha256":args.prepare_pin,"private_scores_sha256":checksum,
        "fit_tape_sha256":fit.receipt["x_sha256"],"causal_tape_sha256":development.receipt["x_sha256"],
        "native_or_initial_match_ages":stock_matches,"cohort":observed,"probes":geom,
        "updates":c.lock["fit_updates"],"parameters":sum(p.numel() for p in model.parameters()),
        "engagement":dict(overall),"average_selected_gradient":dict(zip(names,map(mean,zip(*measurements)),strict=True)),
        "probe_wall_s":pw,"probe_event_s":pe,"allocator":c.prior.memory("cuda"),"wall_s":perf_counter()-start,
        "prior_fitted_checkpoints_or_held_opened":False})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for field in ("e374-stage","e374-canary","e360-stage","e349-stage","e340-stage","e337-stage","e337-safe",
                  "canary","prepared","e340-development","output"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--e376-stage-sha256",required=True)
    parser.add_argument("--cell",type=int,required=True)
    print(train(parser.parse_args()))
