"""Native-score faithful E322 final-development telemetry. No held code path."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic
import json
import os
import re
import sys

import numpy as np
import torch
from torch.nn import functional as F

from fixture_e332 import SCALE, answer, original_b64
from margins_e332 import MODES, PAIRINGS, build_views, readout, require, summarize_panel


HERE = Path(__file__).resolve().parent
PARENT = HERE / "parent_e322"
STUDY = "kam-e332-contextual-alias-margin-v1"
PROTOCOL = "d63dc27da89c9e04fb74b4752c3890d245f7c8004916cfdcd76fcfc7919db62e"
MANIFEST = "E332_STAGE.sha256"
CASE = "checkpoint-2048.pt"
CANARY = "generated-admission.safe.json"
AUTH = "development-authorization.safe.json"
MAX_BYTES = 6442450944
MAX_FORECAST = 520
MAX_APPLICATION = 650
HEX = re.compile("[0-9a-f]{64}\\Z")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def pinned(path, pin):
    require(type(pin) is str and HEX.fullmatch(pin) and path.is_file() and not path.is_symlink(),
            "invalid_private_pin_or_file")
    value = path.read_bytes()
    require(sha256(value).hexdigest() == pin, "changed_private_file")
    return json.loads(value)


def verify_manifest(folder, name, pin):
    manifest = folder / name
    require(HEX.fullmatch(pin) and digest(manifest) == pin, "changed_stage_manifest")
    seen = set()
    for line in manifest.read_text().splitlines():
        sha, item = line.split(maxsplit=1)
        path = folder / item
        require(item not in seen and path.resolve().is_relative_to(folder) and not path.is_symlink() and
                path.is_file() and HEX.fullmatch(sha) and digest(path) == sha, "changed_frozen_source")
        seen.add(item)
    return seen


def engine():
    require(digest(HERE / "PROSPECTIVE_E332.md") == PROTOCOL, "changed_E332_prospect")
    pins = json.loads((HERE / "SOURCE_PINS_E332.json").read_bytes())
    verify_manifest(PARENT, "E322_STAGE.sha256", pins["E322_STAGE.sha256"])
    sys.path.insert(0, str(PARENT))
    import config_e322 as cfg
    import source_e322 as source
    import model_e322 as reader
    import release_e322 as release
    import run_e322 as fit
    import model_e301 as base
    require(all(Path(x.__file__).resolve().is_relative_to(PARENT) for x in (cfg, source, reader, release, fit, base)),
            "unexpected_inherited_reader_import")
    p = cfg.lock()
    require(p["updates"] == 2048 and p["data"]["widths"] == [48,80] and len(cfg.cells(p)) == 60 and
            p["runtime"]["memory_bytes_max"] == MAX_BYTES,"expected_E322_frozen_constants_changed")
    return p, cfg, source, reader, release, fit, base


def scalar_array(x):
    return x.detach().float().cpu().numpy().copy()


@torch.inference_mode()
def capture(old, reader, model, x, slots, device, legacy_targets=None):
    with reader.record_projections(model, (0,1)) as layers:
        native = model(x)
    require(set(layers) == {0,1} and bool(torch.isfinite(native).all()), "nonfinite_or_missing_native_record")
    qbags, abags, bbags, scored_a, scored_b, stats = [],[],[],[],[],[]
    gather_rows = torch.arange(len(x),device=device)[:,None]
    gather_heads = torch.arange(4,device=device)[None,:]
    for i in (0,1):
        q,k,s = layers[i]
        expected = torch.bfloat16 if device == "cuda" else torch.float32
        require(q.shape == k.shape == (64,4,x.shape[-1],8) and q.dtype == k.dtype == expected and
                s == SCALE and bool(torch.isfinite(q).all()) and bool(torch.isfinite(k).all()),
                "stock_boundary_scope_or_dtype_changed")
        qf = q[:,:,-1,:]
        ka = k[gather_rows,gather_heads,slots[:,:,0]]
        kb = k[gather_rows,gather_heads,slots[:,:,1]]
        qbags.append(scalar_array(qf)); abags.append(scalar_array(ka)); bbags.append(scalar_array(kb))
        projection = reader.final_scores(q,k,s)
        scored_a.append(scalar_array(projection.gather(-1,slots[:,:2,0,None]).squeeze(-1)))
        scored_b.append(scalar_array(projection.gather(-1,slots[:,:2,1,None]).squeeze(-1)))
        if legacy_targets is not None:
            stats.append(reader.projection_stats(q,k,s,legacy_targets))
    layer_arrays = tuple(np.stack(bag) for bag in (qbags,abags,bbags,scored_a,scored_b))
    return native, layer_arrays, stats


def raw_first_equal(a,b):
    # Finite BF16 -> FP32 is injective and preserves the sign bit of zero.
    return all(np.array_equal(x[0].view(np.uint32),y[0].view(np.uint32))
               for x,y in zip(a[:3],b[:3],strict=True))


@torch.inference_mode()
def batch_run(old, reader, base, model, views, left, device, reference=None, *, repeat_query_mask=False):
    sl = slice(left,left+64)
    cached_tokens = {k:old.tensor(v[sl],device) for k,v in views.wires.items()}
    slots = old.tensor(views.bits[sl],device)
    targets = None if reference is None else reference[sl]
    raw_output = {}
    captured = {}
    original_stats = None
    with old.numerics(device):
        stock = model(cached_tokens["original"])
        for name in MODES:
            out, obs, recap = capture(old,reader,model,cached_tokens[name],slots,device,
                                      targets if name=="original" else None)
            captured[name] = obs
            raw_output[name] = out
            if name == "original":
                original_stats = recap
                require(base.bit_exact(stock,out) and base.bit_exact(stock.float(),out.float()),
                        "stock_instrumented_output_parity_failed")
        if repeat_query_mask:
            sample, another, _ = capture(old,reader,model,cached_tokens["queried_mask"],slots,device)
            require(base.bit_exact(sample,raw_output["queried_mask"]) and all(
                np.array_equal(a.view(np.uint32),b.view(np.uint32))
                for a,b in zip(another,captured["queried_mask"],strict=True)), "identical_query_mask_repeat_failed")
    require(all(raw_first_equal(captured[a],captured[b]) for a,b in PAIRINGS.values()),
            "first_block_final_query_or_bit_keys_moved")
    values = {name:readout(captured[a],captured[b]) for name,(a,b) in PAIRINGS.items()}
    require(not values["queried_mask"]["strict"].any() and
            all(not any(values[name][metric][0].any() for metric in ("delta_q_norm","delta_d_norm","strict"))
                for name in values), "exact_first_block_zero_motion_or_mask_self_pair_failed")
    raw_output["stock_original"] = stock
    return raw_output, values, original_stats


def native_legacy_summary(old, reader, raw, legacy, labels, groups, device):
    with old.numerics(device):
        native = torch.cat(raw).float()
        nll = F.cross_entropy(native,labels,reduction="none")
        correct = native.argmax(-1) == labels
    shape = (groups,8)
    return reader.summarize({"correct":correct.reshape(shape).cpu().numpy(),"nll":nll.reshape(shape).cpu().numpy(),
                             "ties":(native[:,0]==native[:,1]).reshape(shape).cpu().numpy(),
                             "slot_stats":{str(i):torch.cat(ls).reshape(*shape,2,5).cpu().numpy()
                                           for i,ls in enumerate(legacy)}})


def answer_summary(old, batches, labels, groups, device):
    with old.numerics(device):
        native = torch.cat(batches).float()
        loss = F.cross_entropy(native,labels,reduction="none")
        delta = native[:,0]==native[:,1]
    require(bool(torch.isfinite(loss).all()), "nonfinite_control_answer")
    valid = (native.argmax(-1)==labels).reshape(groups,8).cpu().numpy()
    return old.summarize({"correct":valid, "nll":loss.reshape(groups,8).cpu().numpy(),
                          "ties":delta.reshape(groups,8).cpu().numpy()})


def guard(start, old, device):
    require(monotonic()-start <= MAX_APPLICATION and max(old.peak(device).values()) <= MAX_BYTES,
            "prospective_E332_time_or_memory_scope")


def panel_run(old, reader, base, model, views, x, y, addresses, device, start, expected=None):
    groups = len(x)
    targets = old.tensor(addresses.reshape(-1,2),device)
    y0, yswap = old.tensor(y.reshape(-1),device), old.tensor(views.swapped_y,device)
    raws = {k:[] for k in MODES}
    fp32_stats = [[],[]]
    parts = {s:[] for s in PAIRINGS}
    for left in range(0,len(y0),64):
        out, values, stats = batch_run(old,reader,base,model,views,left,device,targets)
        for key in MODES:
            raws[key].append(out[key])
        for k,row in enumerate(stats):
            fp32_stats[k].append(row)
        for ctrl in parts:
            parts[ctrl].append(values[ctrl])
        guard(start,old,device)
    native = native_legacy_summary(old,reader,raws["original"],fp32_stats,y0,groups,device)
    require(expected is None or native == expected, "exact_E322_archived_development_metrics_replay_failed")
    report = summarize_panel(parts,views)
    computed = {mode:answer_summary(old,raws[mode],yswap if mode in ("true_swap","sham_mask_swapped") else y0,
                                   groups,device) for mode in MODES}
    require(computed["original"] == native["answer"], "independent_native_answer_reduction_differs")
    return {**report,"exact_E322_reference_metrics_replayed":expected is not None,"native_original":native,
            "mode_answer_metrics_with_typed_per_view_gold":computed,
            "b64_forward_calls":len(y0)//64*7,"sampled_contexts":groups}


def generated(width):
    x = np.asarray(original_b64(width),dtype=np.uint8).reshape(8,8,width)
    y = np.asarray([answer(tuple(row)) for row in x.reshape(-1,width)],dtype=np.int64).reshape(8,8)
    return x,y


def canary(p,cfg,source,reader,base,device,stage_pin):
    old = cfg.old
    start = monotonic()
    runtime = old.runtime(p,device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    runs = {}
    for arm in cfg.ARMS:
        m = old.make(p,332109,arm,device).eval().requires_grad_(False)
        key = base.parameter_pin(m)
        runs[arm] = {}
        for width in (48,80):
            x,y = generated(width)
            views = build_views(x,y,ordinary=False)
            deck = np.stack((views.bits[:,0,0],views.bits[:,1,0]),axis=-1).reshape(8,8,2)
            deck[:,4:,1] = deck[:,4:,0]
            # One deliberately duplicated collapsed-mask control is limited to
            # generated canary, separate from production model traversals.
            reference = old.tensor(deck.reshape(-1,2),device)
            batch_run(old,reader,base,m,views,0,device,reference,repeat_query_mask=True)
            ordinary_tokens = old.tensor(views.wires["original"],device)
            quiet_tokens = old.tensor(views.wires["sham_mask_swapped"],device)
            slots = old.tensor(views.bits,device)

            @torch.inference_mode()
            def timed_single(carrier, labels):
                with old.numerics(device):
                    return capture(old,reader,m,carrier,slots,device,labels)

            warm = []
            singles = []
            for _ in range(2):
                (_, _, _), clock = old.measure(device,lambda:batch_run(old,reader,base,m,views,0,device,reference))
                warm.append(clock)
                _, first = old.measure(device,lambda:timed_single(ordinary_tokens,reference))
                _, second = old.measure(device,lambda:timed_single(quiet_tokens,None))
                singles.append({"registered_original_record":first,"altered_record":second})
            sample = panel_run(old,reader,base,m,views,x,y,deck,device,start)
            require(base.parameter_pin(m) == key and sample["b64_forward_calls"]==7,
                    "generated_PoC_changed_tensors_or_panel")
            runs[arm][str(width)] = {"timed_seven_forward_warm_repeats":warm,
                                     "timed_single_forward_record_warm_repeats":singles,
                                     "run_instrumented_stock_and_trace_checks_pass":True,
                                     "sampled_b64_panel_contexts":8}
        del m
    wall = monotonic()-start
    joint = max(clock["wall_seconds"]/7 for r in runs.values() for z in r.values()
                for clock in z["timed_seven_forward_warm_repeats"])
    single = max(clock["wall_seconds"] for r in runs.values() for z in r.values()
                 for repeat in z["timed_single_forward_record_warm_repeats"] for clock in repeat.values())
    worst_per_forward = max(joint,single)
    forecast = wall + 2*672*worst_per_forward + 40
    require(worst_per_forward>0 and max(old.peak(device).values())<=MAX_BYTES, "E332_generated_admission_invalid")
    return {"study":STUDY,"stage_manifest_sha256":stage_pin,"runtime":runtime,"no_legacy_checkpoint_or_role_read":True,
            "generated_all_four_families_both_widths":runs,"peak_allocator":old.peak(device),
            "worst_warmed_recorded_B64_s":worst_per_forward,"all_admission_steps_wall_s":wall,
            "projected_672_b64_forward_wall_s":forecast,"passes":bool(device=="cuda" and forecast<=MAX_FORECAST)}


def generated_admission(path,pin,p,cfg,stage):
    c = pinned(path,pin)
    rt = p["runtime"]
    scope = c["runtime"]
    details = c["generated_all_four_families_both_widths"]
    require(c["study"]==STUDY and c["stage_manifest_sha256"]==stage and
            c["no_legacy_checkpoint_or_role_read"] is True and c["passes"] is True and
            scope["device"]=="cuda" and scope["gpu"]==rt["gpu"] and scope["torch"]==rt["torch"] and
            scope["cuda"]==rt["cuda"] and scope["precision"]==rt["cuda_precision"] and scope["tf32"] is False and
            set(details)==set(cfg.ARMS), "E332_positive_generated_physical_admission_required")
    elapsed, worst = c["all_admission_steps_wall_s"],c["worst_warmed_recorded_B64_s"]
    require(np.isfinite([elapsed,worst]).all() and min(elapsed,worst)>0 and
            np.isclose(c["projected_672_b64_forward_wall_s"],elapsed+2*672*worst+40,rtol=0,atol=1e-10)
            and c["projected_672_b64_forward_wall_s"]<=MAX_FORECAST and
            0<min(c["peak_allocator"].values())<=max(c["peak_allocator"].values())<=MAX_BYTES,
            "E332_physical_resource_gate_changed")
    reconstructed = []
    for two in details.values():
        require(set(two)=={"48","80"}, "E332_generated_width_gate_changed")
        for one in two.values():
            joint = one["timed_seven_forward_warm_repeats"]
            single = one["timed_single_forward_record_warm_repeats"]
            require(one["run_instrumented_stock_and_trace_checks_pass"] is True and
                    one["sampled_b64_panel_contexts"]==8 and len(joint)==len(single)==2,
                    "E332_bound_canary_support_missing")
            require(all(set(v)=={"registered_original_record","altered_record"} for v in single),
                    "E332_physical_single_forward_cases_changed")
            clocks = joint+[c for r in single for c in r.values()]
            reconstructed.extend([z["wall_seconds"]/7 for z in joint] +
                                 [z["wall_seconds"] for r in single for z in r.values()])
            require(all(np.isfinite([z["wall_seconds"],z["cuda_event_seconds"]]).all() and
                        min(z["wall_seconds"],z["cuda_event_seconds"])>0 for z in clocks),
                    "E332_bound_canary_clock_invalid")
    require(worst==max(reconstructed),"E332_reported_worst_forward_does_not_match_clocks")
    return c


def valid_private_directory(p):
    require(p.is_dir() and not p.is_symlink(), "untrusted_owner_input_directory")


def auth(args,p,cfg,source,release,fit):
    """Rebind the original 60 terminal cells and all final checkpoint bytes only."""
    cfg.old.require(args.owner_development_read_only_authorized, "owner_development_access_unavailable")
    physical = generated_admission(args.generated,args.generated_pin,p,cfg,args.stage_pin)
    previous = pinned(args.e322_development,args.e322_dev_pin)
    meta = fit.read_canary(p,args.e322_canary,previous["canary_sha256"])
    roster = cfg.cells(p)
    require(physical["runtime"]==meta["runtime"] and previous["study"]==p["study"] and
            previous["plan_sha256"]==cfg.PLAN_PIN and previous["held_wires_constructed"] is False and
            previous["matched_cells"]==len(roster)==60 and type(previous["release"]["held_release"]) is bool,
            "wrong_E322_development_scope")
    valid_private_directory(args.fits)
    require({q.name for q in args.fits.glob("cell-*") if q.is_dir()}=={f"cell-{i:02d}" for i in range(60)},
            "expected_exact_60_cell_directory")
    orig_pins = previous["terminal_receipts_sha256"]
    trajectories = previous["checkpoint_trajectories"]
    require(len(orig_pins)==len(trajectories)==60,"wrong_terminal_roster_in_E322_receipt")
    roles = {str(w):meta["source"]["development"][str(w)] for w in p["data"]["widths"]}
    for value in roles.values():
        require(value["groups"]==384 and value["rows"]==3072 and value["unordered_pairs"]==12 and
                value["ordered_pairs"]==24 and value["orientation_count_multiplicities"]=={"16":24},
                "wrong_published_E322_development_shape")
    chosen, runs = [], {}
    for slot,(seed,arm,objective) in enumerate(roster):
        key = cfg.cell_name(seed,arm,objective)
        directory = args.fits / f"cell-{slot:02d}"
        valid_private_directory(directory)
        record = pinned(directory/"receipt.json",orig_pins[key])
        t = record["trajectory"]
        require(t==trajectories[key] and [v["age"] for v in t]==p["ages"] and t[-1]["age"]==2048 and
                (record["cell"],record["seed"],record["arm"],record["objective"])==(slot,seed,arm,objective) and
                record["study"]==p["study"] and record["plan_sha256"]==cfg.PLAN_PIN and
                record["terminal_status"]=="complete" and record["native_attention_inference"] is True and
                record["held_wires_constructed"] is False and record["runtime"]==meta["runtime"] and
                record["canary_sha256"]==previous["canary_sha256"] and
                record["updates"]==2048 and record["answer_labels_seen"]==131072 and
                record["active_auxiliary_terms_computed"]==196608 and record["optimizer"]==p["optimizer"] and
                record["active_nonzero_weight_address_terms"]==(0 if objective=="answer-only" else 196608) and
                record["auxiliary_weight"]==p["e322"]["objectives"][objective] and
                record["fit_source_sha256"]==meta["source"]["fit"][str(seed)]["wire_sha256"] and
                record["fit_address_sha256"]==meta["source"]["fit"][str(seed)]["address_alignment_sha256"] and
                record["shared_initialization_sha256"]==meta["initialization"]["paired"][str(seed)]["shared_sha256"] and
                record["stored_parameters"]==meta["initialization"]["parameters"][arm] and
                record["address_target_role"]==("matched-nonrequested" if objective=="sham-address" else "true") and
                record["head_supervision"]=={"block":1,"equality_heads":[0,1],"first_alias_heads":[0]} and
                0<record["process_wall_seconds"]<=p["runtime"]["fit_process_seconds"] and
                record["development_source_sha256"]=={w:v["wire_sha256"] for w,v in roles.items()},
                "E322_fit_receipt_or_exposure_binding_changed")
        final = t[-1]
        model_path = directory/CASE
        require(final["checkpoint_file"]==CASE and model_path.is_file() and not model_path.is_symlink() and
                HEX.fullmatch(final["tensors_sha256"]) and cfg.old.digest(model_path)==final["checkpoint_sha256"] and
                set(final["development"])==set(roles) and
                all(release.finite_metrics(v,384,int(w)) for w,v in final["development"].items()),
                "E322_final_checkpoint_or_development_unverified")
        runs[seed,arm,objective]={"receipt":record}
        chosen.append({"slot":slot,"seed":seed,"family":arm,"objective":objective,"E322_receipt_sha256":orig_pins[key],
                       "final_file_sha256":final["checkpoint_sha256"],"final_tensor_sha256":final["tensors_sha256"]})
    require(release.final_development_summary(p,runs)==previous["final_equal_seed_development_summary"],
            "original_full_development_summary_does_not_reproduce")
    require(release.decision(p,runs)==previous["release"], "original_E322_development_decision_changed")
    return {"study":STUDY,"manifest_sha256":args.stage_pin,"original_E322_development_sha256":args.e322_dev_pin,
            "E322_canary_sha256":previous["canary_sha256"],"E332_physical_canary_sha256":args.generated_pin,
            "nominal_source_roles":roles,"E322_release_was":previous["release"]["held_release"],
            "independent_of_original_release_result":True,"held_authority_granted":False,
            "verified_native_E322_summary":True,"all_60_final_checkpoint_file_checks":True,
            "final_roster":chosen}


def read_auth(args,p,cfg):
    a = pinned(args.authorization,args.authorization_pin)
    require(a["study"]==STUDY and a["manifest_sha256"]==args.stage_pin and
            a["verified_native_E322_summary"] is True and a["all_60_final_checkpoint_file_checks"] is True and
            a["independent_of_original_release_result"] is True and a["held_authority_granted"] is False and
            type(a["E322_release_was"]) is bool and len(a["final_roster"])==60 and
            all((row["slot"],row["seed"],row["family"],row["objective"])==(i,*slot) for
                i,(row,slot) in enumerate(zip(a["final_roster"],cfg.cells(p),strict=True))),
            "bad_E332_development_authorization")
    return a


def load_model(old,p,base,device,arch,seed,model_path,expected):
    require(model_path.is_file() and not model_path.is_symlink() and old.digest(model_path)==expected["final_file_sha256"],
            "reloaded_model_file_not_exact_final_pin")
    model = old.make(p,seed,arch,device)
    final = torch.load(model_path,map_location="cpu",weights_only=True)
    model.load_state_dict(final,strict=True)
    require(base.parameter_pin(model)==expected["final_tensor_sha256"], "reloaded_tensor_digest_differs")
    return model.eval().requires_grad_(False)


def one_cell(args,p,cfg,source,reader,base):
    start = monotonic()
    a = read_auth(args,p,cfg)
    gate = generated_admission(args.generated,a["E332_physical_canary_sha256"],p,cfg,args.stage_pin)
    old = cfg.old
    device = "cuda"
    runtime = old.runtime(p,device)
    require(runtime==gate["runtime"], "worker_not_using_original_numerics")
    torch.cuda.reset_peak_memory_stats()
    expected = a["final_roster"][args.cell]
    direc = args.fits / f"cell-{args.cell:02d}"
    valid_private_directory(direc)
    original = pinned(direc/"receipt.json",expected["E322_receipt_sha256"])
    require(original["trajectory"][-1]["checkpoint_file"]==CASE and
            original["trajectory"][-1]["tensors_sha256"]==expected["final_tensor_sha256"],
            "E322_authorized_final_receipt_differs")
    outcomes = {}
    model = load_model(old,p,base,device,expected["family"],expected["seed"],direc/CASE,expected)
    for w in (48,80):
        x,y = source.development(p,w)
        provenance, address = source.source_info(p,x,y,"dev")
        require(provenance==a["nominal_source_roles"][str(w)], "original_development_input_digest_changed")
        views = build_views(x,y,ordinary=True)
        result = panel_run(old,reader,base,model,views,x,y,address.target,device,start,
                           expected=original["trajectory"][-1]["development"][str(w)])
        require(result["b64_forward_calls"]==336 and result["sampled_contexts"]==384,
                "original_per_width_source_count_changed")
        outcomes[str(w)] = result
    guard(start,old,device)
    require(base.parameter_pin(model)==expected["final_tensor_sha256"], "reader_changed_frozen_tensors")
    return {"study":STUDY,"manifest_sha256":args.stage_pin,"authorization_sha256":args.authorization_pin,
            "binding":expected,"by_width":outcomes,"run_success":True,"held_read_or_constructed":False,
            "training_performed":False,"number_of_native_B64_forwards":672,"runtime":runtime,
            "elapsed_s":monotonic()-start,"peak_allocator":old.peak(device)}


def reduce_cells(args,p,cfg):
    from aggregate_e332 import reduce

    a = read_auth(args,p,cfg)
    valid_private_directory(args.results)
    require({q.name for q in args.results.glob("cell-*.json")}=={f"cell-{i:02d}.json" for i in range(60)},
            "not_all_60_E332_telemetry_cells_present")
    runs, seals = {}, {}
    for i,k in enumerate(cfg.cells(p)):
        path = args.results/f"cell-{i:02d}.json"
        require(not path.is_symlink(),"linked_telemetry_result_path")
        pin = cfg.old.digest(path)
        data = pinned(path,pin)
        require(data["study"]==STUDY and data["manifest_sha256"]==args.stage_pin and
                data["authorization_sha256"]==args.authorization_pin and data["binding"]==a["final_roster"][i] and
                data["run_success"] is True and data["held_read_or_constructed"] is False and
                data["training_performed"] is False and data["number_of_native_B64_forwards"]==672 and
                data["runtime"]["gpu"]==p["runtime"]["gpu"] and data["runtime"]["precision"]==p["runtime"]["cuda_precision"] and
                0<data["elapsed_s"]<=MAX_APPLICATION and max(data["peak_allocator"].values())<=MAX_BYTES and
                set(data["by_width"])=={"48","80"} and all(z["b64_forward_calls"]==336 and z["sampled_contexts"]==384 and
                    z["exact_E322_reference_metrics_replayed"] is True for z in data["by_width"].values()),
                "incomplete_or_unmatched_worker_binding")
        runs[k],seals[str(i)] = data,pin
    result = reduce(p,runs)
    return {"study":STUDY,"manifest_sha256":args.stage_pin,"authorization_sha256":args.authorization_pin,
            "original_E322_release_was":a["E322_release_was"],"no_effect_on_original_E322_decision":True,
            "private_per_fit_aggregate_receipts":seals,**result}


def main():
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stage-pin",required=True)
    routes = p.add_subparsers(dest="mode",required=True)
    st = routes.add_parser("canary")
    au = routes.add_parser("authorize")
    work = routes.add_parser("cell")
    red = routes.add_parser("reduce")
    for q in (st,au,work,red):
        q.add_argument("--output",type=Path,required=True)
    for q in (au,work):
        q.add_argument("--fits",type=Path,required=True)
        q.add_argument("--generated",type=Path,required=True)
    for k in ("e322-canary","e322-development"):
        au.add_argument("--"+k,type=Path,required=True)
    au.add_argument("--generated-pin",required=True)
    au.add_argument("--e322-dev-pin",required=True)
    au.add_argument("--owner-development-read-only-authorized",action="store_true",required=True)
    for q in (work,red):
        q.add_argument("--authorization",type=Path,required=True)
        q.add_argument("--authorization-pin",required=True)
    work.add_argument("--cell",type=int,choices=range(60),required=True)
    red.add_argument("--results",type=Path,required=True)
    args = p.parse_args()
    require(not args.output.exists() and args.output.parent.is_dir(), "fresh_output_file_required")
    verified = verify_manifest(HERE,MANIFEST,args.stage_pin)
    require({"PROSPECTIVE_E332.md","run_e332.py","margins_e332.py","aggregate_e332.py",
             "parent_e322/E322_STAGE.sha256"}.issubset(verified), "incomplete_E332_stage")
    params,cfg,source,reader,release,fit,base = engine()
    if args.mode=="canary":
        output = canary(params,cfg,source,reader,base,"cuda",args.stage_pin)
    elif args.mode=="authorize":
        output = auth(args,params,cfg,source,release,fit)
    elif args.mode=="cell":
        output = one_cell(args,params,cfg,source,reader,base)
    else:
        output = reduce_cells(args,params,cfg)
    print(cfg.old.seal(args.output,output),flush=True)
    require(args.mode!="canary" or output["passes"] is True, "E332_projected_canary_cap_failed")


if __name__ == "__main__":
    main()
