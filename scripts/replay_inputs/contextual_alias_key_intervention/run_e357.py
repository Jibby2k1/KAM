"""Standalone frozen E357 source, CUDA admission, matched cells and safe reducer."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from causal_e357 import (
    BATCH,DIM,HEADS,MODES,SCALE,WIDTH,Layout,batch_metrics,candidate_for,
    exact,first_block_inert,geometry_check,instrument,require,take_compact,
)


HERE=Path(__file__).resolve().parent
STUDY="kam-e357-alias-key-causal-v1"
PROTOCOL_SHA="ecd33a319aae62436a0c3e7a7789682804890fda5008ed0ee692f4307d1adafb"
PARENT_E332_STAGE="b3b5e75855ec493e774b9dbef050ff282a1f95c374b11011effa43da34c085b4"
PARENT_E332_RESULT="67bd5365b59dfc9d12d4c4550ff3d2dd4db8074c2d7f4f5f1bbe279478e603e3"
PARENT_E332_AUTHORIZATION="428fc41a94efc877962ca90e32cea9d8fbfdb1df09732c4048b084202ebdcc11"
PARENT_E322="0da23f15b7929d43b18bdee446eb3e069ab4f209575c52412a693ccd16ba6f75"
PREPARE="checkpoint-2048.pt"
FAMILIES=("wide-affine","wide-qk-silu","bank-affine","bank-qk-silu")
SEEDS=(322031,322047,322059,322063,322087)
ROSTER=tuple((seed,fam) for seed in SEEDS for fam in FAMILIES)
DATA_SEED, ORDER_PHASE, WIRE_PHASE=357193,357197,357211
GROUPS, COMPONENTS, FITS=384,12,20
REGULAR_BATCHES=48
FORWARDS_PER_BATCH=14
MAX_RELEASE_SECONDS=520
MAX_APP_SECONDS=650
MAX_BYTES=6*1024**3
DRAWS=8192
BOOT_SEED, CROSS_SEED=357271,357273
HEX=re.compile("[0-9a-f]{64}\\Z")
CONTRASTS={
    "correct_orientation_minus_inverted":("source/aligned","source/inverted"),
    "correct_orientation_minus_shuffled":("source/aligned","source/shuffled"),
    "requested_minus_nonrequested_donor_rank_both":
        ("requested_key_only/donor_rank_both","nonrequested_key_only/donor_rank_both"),
    "requested_minus_nonrequested_signed_margin":
        ("requested_key_only/donor_signed_margin","nonrequested_key_only/donor_signed_margin"),
    "requested_minus_nonrequested_all_six_top1_both":
        ("requested_key_only/donor_six_slot_top1_both","nonrequested_key_only/donor_six_slot_top1_both"),
    "requested_minus_query_donor_rank_both":("requested_key_only/donor_rank_both","query_only/donor_rank_both"),
    "requested_minus_nonrequested_first_alias_strict_all_both":
        ("requested_key_only/first_alias_strict_all_both_directions",
         "nonrequested_key_only/first_alias_strict_all_both_directions"),
    "requested_minus_nonrequested_first_unequal_strict_all_both":
        ("requested_key_only/first_unequal_strict_all_both_directions",
         "nonrequested_key_only/first_unequal_strict_all_both_directions"),
    "requested_minus_nonrequested_first_equal_strict_all_both":
        ("requested_key_only/first_equal_strict_all_both_directions",
         "nonrequested_key_only/first_equal_strict_all_both_directions"),
    "requested_minus_nonrequested_equality_strict_all_both":
        ("requested_key_only/equality_strict_all_both_directions",
         "nonrequested_key_only/equality_strict_all_both_directions"),
    "requested_minus_query_first_alias_strict_all_both":
        ("requested_key_only/first_alias_strict_all_both_directions",
         "query_only/first_alias_strict_all_both_directions"),
}


def digest(path):
    with path.open("rb") as fp:
        out=sha256()
        while chunk:=fp.read(1<<20):
            out.update(chunk)
        return out.hexdigest()


def read(path,pin=None):
    require(path.is_file() and not path.is_symlink() and (pin is None or
            (type(pin) is str and HEX.fullmatch(pin) and digest(path)==pin)), "E357_unverified_input_file")
    raw=json.loads(path.read_text())
    require(type(raw) is dict, "E357_expected_bound_receipt_object")
    return raw


def write(path,obj):
    with path.open("xb") as out:
        os.fchmod(out.fileno(),0o600)
        out.write((json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())
        out.flush()
        os.fsync(out.fileno())


def verify_tree(where, name, pin):
    require(digest(where/name)==pin, "E357_inherited_manifest_changed")
    entries=set()
    for line in (where/name).read_text().splitlines():
        fingerprint,relative=line.split(maxsplit=1)
        item=where/relative
        require(relative not in entries and item.resolve().is_relative_to(where.resolve())
                and item.is_file() and not item.is_symlink() and digest(item)==fingerprint,
                "E357_inherited_source_missing_or_changed")
        entries.add(relative)
    return entries


def engine(where):
    require(digest(HERE/"PROSPECTIVE_E357.md")==PROTOCOL_SHA,"E357_prospect_changed")
    files=verify_tree(where,"E332_STAGE.sha256",PARENT_E332_STAGE)
    require({"run_e332.py","fixture_e332.py","parent_e322/E322_STAGE.sha256"}<=files
            and digest(where/"parent_e322/E322_STAGE.sha256")==PARENT_E322,
            "E357_parent_entry_points_changed")
    sys.path.insert(0,str(where))
    import run_e332 as e332
    import fixture_e332 as geometry
    require(Path(e332.__file__).resolve().parent==where.resolve()
            and Path(geometry.__file__).resolve().parent==where.resolve(),"E357_inherited_import_shadowed")
    p,cfg,source,reader,release,fit,base=e332.engine()
    require(tuple(p["paired_seeds"])==SEEDS and tuple(cfg.ARMS)==FAMILIES
            and len(cfg.cells(p))==60 and p["updates"]==2048,
            "E357_inherited_matched_cell_law_changed")
    return p,cfg,source,base,e332,geometry


@dataclass(frozen=True)
class Panel:
    wires: tuple
    labels: tuple
    bits: np.ndarray
    requested: np.ndarray
    quiet: np.ndarray
    activity: np.ndarray
    components: np.ndarray
    shuffled: np.ndarray

    def batch(self,old,left,device):
        sl=slice(left,left+BATCH)
        carriers=[old.tensor(np.ascontiguousarray(x[sl]),device) for x in self.wires]
        arrays=[old.tensor(np.ascontiguousarray(x[sl]),device) for x in (self.bits,self.requested,self.quiet)]
        active=torch.from_numpy(np.ascontiguousarray(self.activity[sl])).to(device=device)
        layout=Layout(*arrays,active)
        layout.validate()
        return carriers,layout


def make_panel(x,y,geometry,*,official):
    g=len(x)
    require(x.shape==(g,8,WIDTH) and y.shape==(g,8)
            and ((g==GROUPS) if official else (g%8==0 and g>0)),
            "E357_incomplete_grouped_generated_carrier")
    src=x.reshape(-1,WIDTH)
    rows=[[],[],[],[]]
    labels=[[],[]]
    bits,requested,quiet,active=[],[],[],[]
    for z,gold in zip(src,y.reshape(-1),strict=True):
        row=tuple(map(int,z))
        swapped,marked,silent,activity=geometry.variant_rows(row)
        same_requested,headers,_=geometry.record_addresses(row)
        actual_addresses=tuple(pos+1 for pos in headers)
        alt0,alt1=geometry.exchange(row,*silent),geometry.exchange(swapped,*silent)
        require(geometry.differences(row,swapped)==set(marked)
                and geometry.differences(row,alt0)==geometry.differences(swapped,alt1)==set(silent)
                and geometry.record_addresses(alt0)[0]==same_requested
                and geometry.record_addresses(alt1)[0]==same_requested[::-1]
                and all(a[p]==row[p] for a in (swapped,alt0,alt1) for p in actual_addresses)
                and all(a[-4:]==row[-4:] for a in (swapped,alt0,alt1)),
                "E357_exact_same_positions_bit_tokens_query_or_sham_layout_changed")
        for lane,value in zip(rows,(row,swapped,alt0,alt1),strict=True):
            lane.append(value)
        before,after=geometry.answer(row),geometry.answer(swapped)
        require(before==gold and geometry.answer(alt0)==before and geometry.answer(alt1)==after,
                "E357_original_or_sham_truth_changed")
        labels[0].append(before)
        labels[1].append(after)
        bits.append(actual_addresses)
        requested.append(same_requested)
        quiet.append(tuple(i+1 for i in silent))
        active.append(activity)
    order=[tuple(map(int,r)) for r in x[:,0,-3:-1]]
    require(np.array_equal(x[:,:,-3:-1],np.broadcast_to(x[:,:1,-3:-1],(g,8,2))),
            "E357_question_orientation_varies_in_a_complete_context")
    keys=sorted({tuple(sorted(pair)) for pair in order})
    component_index={pair:i for i,pair in enumerate(keys)}
    components=np.asarray([component_index[tuple(sorted(pair))] for pair in order])
    shuffled=np.zeros(g,dtype=bool)
    directions=Counter(order)
    if official:
        require(len(directions)==24 and len(keys)==12 and set(directions.values())=={16}
                and all((b,a) in directions for a,b in directions),
                "E357_directed_and_unordered_source_quotas_changed")
    for a,b in directions:
        idx=[i for i,pair in enumerate(order) if pair==(a,b)]
        chosen=sorted(idx,key=lambda i:(sha256(f"kam-e357-sign-v1/{WIDTH}/{a-32}/{b-32}/{i}".encode("ascii")).digest(),i))
        shuffled[chosen[:len(chosen)//2]]=True
    out=Panel(tuple(np.ascontiguousarray(np.asarray(r),dtype=np.uint8) for r in rows),
              tuple(np.asarray(z,dtype=np.uint8) for z in labels),
              np.asarray(bits,dtype=np.int64),np.asarray(requested,dtype=np.int64),
              np.asarray(quiet,dtype=np.int64),np.asarray(active,dtype=bool),
              components,shuffled)
    require(not official or (int(shuffled.sum())==g//2 and tuple(np.bincount(components))==(32,)*12),
            "E357_shuffled_or_group_quota_changed")
    return out


def _row_hashes(a):
    return {sha256(row.tobytes()).digest() for row in a.reshape(-1,WIDTH)}


def _panel_pin(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def fresh(p,source,geometry,auth=None):
    import source_e301 as grammar
    roles=source.pair_plan(p)
    require(set(roles["dev"]).isdisjoint(roles["fit"]) and set(roles["dev"]).isdisjoint(roles["held"]),
            "E357_new_panel_identity_split_collides")
    pairs=np.repeat(source.directed(roles["dev"]),16,axis=0)
    ordered=grammar.rng(DATA_SEED,ORDER_PHASE,WIDTH).permutation(pairs)
    x,y=grammar.materialize(p,ordered,DATA_SEED,WIRE_PHASE,WIDTH)
    grammar.parse(x,y)
    panel=make_panel(x,y,geometry,official=True)
    known,old_y=source.development(p,WIDTH)
    if auth is not None:
        require(grammar.panel_pin(known,old_y)==auth["nominal_source_roles"]["48"]["wire_sha256"],
                "E357_original_development_source_commitment_changed")
    old_original=known.reshape(-1,WIDTH)
    old_swap=np.asarray([geometry.variant_rows(tuple(map(int,row)))[0] for row in old_original],dtype=np.uint8)
    old_hashes=_row_hashes(old_original) | _row_hashes(old_swap)
    current=[_row_hashes(a) for a in panel.wires[:2]]
    require(all(len(c)==3072 and c.isdisjoint(old_hashes) for c in current) and current[0].isdisjoint(current[1]),
            "E357_nonfresh_exact_row_or_duplicate_within_or_across_carriers")
    return panel, {
        "fresh_seed":DATA_SEED,"order_phase":ORDER_PHASE,"wire_phase":WIRE_PHASE,
        "groups":GROUPS,"directed_pairs":24,"groups_per_directed_pair":16,"unordered_components":COMPONENTS,
        "rows_per_carrier":3072,"width":WIDTH,"source_role":"fresh_generated_on_original_E322_development_identity_roles",
        "identity_disjoint_original_E322_fit_and_held_roles":True,"old_E322_held_constructed":False,
        "exact_rows_checked_against_old_development_original_and_swap":True,"verified_exact_overlap_rows":0,
        "new_source_labels_sha256":_panel_pin(np.stack(panel.labels)),
        "new_carrier_sha256":dict(zip(("original","swapped","sham_original","sham_swapped"),
                                     map(_panel_pin,panel.wires),strict=True)),
        "independent_balanced_sign_assignment_sha256":_panel_pin(panel.shuffled),
        "external_addresses_and_groups_sha256":_panel_pin(
            np.column_stack((panel.bits,panel.requested,panel.quiet,panel.activity.astype(int))).astype("<i8")),
    }


def batch(p,old,base,model,panel,left,device):
    carriers,layout=panel.batch(old,left,device)
    outputs={}
    with torch.inference_mode(),old.numerics(device):
        stock=[model(carriers[j]) for j in range(2)]
        captures=[instrument(base,model,x,layout) for x in carriers]
        require(all(exact(stock[j],captures[j][0]) for j in range(2))
                and first_block_inert(captures[0][1][0],captures[1][1][0],layout),
                "E357_stock_instrumented_bits_or_first_block_motion_check_failed")
        want=torch.bfloat16 if device=="cuda" else torch.float32
        require(all(v[1][1].q.dtype==v[1][1].k.dtype==want for v in captures),
                "E357_stock_attention_input_precision_changed")
        outputs["raw"]=tuple((stock[j],captures[j][1][1]) for j in range(2))
        for mode in MODES[1:]:
            edited=[]
            for j in range(2):
                donor_ix=j if mode=="identity" else 2+j if mode=="nonrequested_key_only" else 1-j
                out,taps=instrument(base,model,carriers[j],layout,mode=mode,donor=captures[donor_ix][1][1])
                edited.append((out,taps[1]))
                if mode=="identity":
                    require(exact(stock[j],out) and all(exact(getattr(taps[1],field),getattr(outputs["raw"][j][1],field))
                                for field in ("q","k")),"E357_identity_transplant_not_bit_exact")
            outputs[mode]=tuple(edited)
        for j in range(2):
            geometry_check(captures[j][1][1],captures[1-j][1][1],
                           tuple(outputs[name][j][1] for name in ("query_only","requested_key_only")),layout)
    sl=slice(left,left+BATCH)
    result=batch_metrics(outputs,layout,*(z[sl] for z in panel.labels),panel.shuffled[left//8:(left+BATCH)//8])
    return result


def guard(old,device,start):
    elapsed=monotonic()-start
    mem=old.peak(device)
    require(math.isfinite(elapsed) and elapsed<=MAX_APP_SECONDS
            and set(mem)=={"allocated_bytes","reserved_bytes"}
            and 0<mem["allocated_bytes"]<=mem["reserved_bytes"]<=MAX_BYTES,
            "E357_worker_time_or_L4_allocator_budget_exceeded")
    return mem


def toy_signed_witness(device):
    from fixture_e357 import fixture
    lay,q,k,v=fixture()
    layout=Layout(*(getattr(lay,n).to(device) for n in ("bits","requested","quiet","active")))
    values=tuple(x.to(device,dtype=torch.bfloat16 if device=="cuda" else torch.float32) for x in (q,k,v))
    q,k,v=values
    donor=take_compact(q,-k,SCALE,layout)
    swapped=candidate_for(q,k,v,layout,"requested_key_only",donor)
    baseline=F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=SCALE)
    outcome=F.scaled_dot_product_attention(*swapped,is_causal=True,scale=SCALE)
    row,head=layout.active.nonzero(as_tuple=True)
    changed=bool((baseline[row,head,-1,0]>0).all()) and bool((outcome[row,head,-1,0]<0).all())
    require(changed and swapped[0] is q and swapped[2] is v,
            "E357_generated_signed_fixed_query_and_value_readout_failed")
    return True


def canary(p,cfg,base,geometry,stage_pin):
    device="cuda"
    old=cfg.old
    start=monotonic()
    runtime=old.runtime(p,device)
    torch.cuda.reset_peak_memory_stats()
    x=np.asarray(geometry.original_b64(WIDTH),dtype=np.uint8).reshape(8,8,WIDTH)
    y=np.asarray([geometry.answer(tuple(row)) for row in x.reshape(-1,WIDTH)],dtype=np.uint8).reshape(8,8)
    panel=make_panel(x,y,geometry,official=False)
    with old.numerics(device):
        ready=toy_signed_witness(device)
    measured={}
    for arm in FAMILIES:
        model=old.make(p,SEEDS[0],arm,device).eval().requires_grad_(False)
        batch(p,old,base,model,panel,0,device)
        timings=[]
        for _ in range(2):
            met,clocks=old.measure(device,lambda:batch(p,old,base,model,panel,0,device))
            require(all(math.isfinite(value) and value>0 for value in clocks.values())
                    and set(CONTRASTS["correct_orientation_minus_inverted"])<=met.keys(),
                    "E357_invalid_warmed_grid_observation")
            timings.append(clocks)
        measured[arm]={"full_grid_warmed_repeats":timings,
                      "stock_identity_and_all_intervention_checks_exact":True}
        del model
        guard(old,device,start)
    peak=guard(old,device,start)
    elapsed=monotonic()-start
    worst=max(row["wall_seconds"] for family in measured.values() for row in family["full_grid_warmed_repeats"])
    projected=elapsed+2*REGULAR_BATCHES*worst+40
    return {
        "study":STUDY,"protocol_sha256":PROTOCOL_SHA,"stage_manifest_sha256":stage_pin,
        "parent_E332_manifest_sha256":PARENT_E332_STAGE,"runtime":runtime,
        "generated_initialization_only_no_trained_checkpoint_or_old_held":True,
        "generated_signed_SDPA_witness":ready,"physical_B64_full_grid":measured,
        "whole_admission_wall_s":elapsed,"worst_warmed_full_B64_grid_wall_s":worst,
        "full_cell_projection_s":projected,"forward_calls_per_B64_grid":FORWARDS_PER_BATCH,
        "forward_calls_per_physical_cell":FORWARDS_PER_BATCH*REGULAR_BATCHES,
        "allocator_peaks":peak,"passes":bool(projected<=MAX_RELEASE_SECONDS),
    }


def check_canary(path,pin,stage,runtime):
    body=read(path,pin)
    measurements=body.get("physical_B64_full_grid",{})
    require(body.get("study")==STUDY and body.get("protocol_sha256")==PROTOCOL_SHA
            and body.get("stage_manifest_sha256")==stage and body.get("parent_E332_manifest_sha256")==PARENT_E332_STAGE
            and body.get("runtime")==runtime and runtime.get("device")=="cuda" and runtime.get("gpu")=="NVIDIA L4"
            and body.get("generated_initialization_only_no_trained_checkpoint_or_old_held") is True
            and body.get("generated_signed_SDPA_witness") is True
            and body.get("passes") is True and set(measurements)==set(FAMILIES)
            and body.get("forward_calls_per_B64_grid")==FORWARDS_PER_BATCH
            and body.get("forward_calls_per_physical_cell")==FORWARDS_PER_BATCH*REGULAR_BATCHES,
            "E357_positive_physical_canary_required")
    observed=[]
    for entry in measurements.values():
        times=entry["full_grid_warmed_repeats"]
        require(entry.get("stock_identity_and_all_intervention_checks_exact") is True and len(times)==2
                and all(set(t)=={"wall_seconds","cuda_event_seconds"}
                        and all(type(z) in (float,int) and math.isfinite(z) and z>0 for z in t.values())
                        for t in times),"E357_invalid_completed_physical_warm_study")
        observed.extend(t["wall_seconds"] for t in times)
    worst=max(observed)
    time=body["whole_admission_wall_s"]
    proj=body["full_cell_projection_s"]
    peaks=body["allocator_peaks"]
    require(math.isfinite(time) and time>0 and worst==body["worst_warmed_full_B64_grid_wall_s"]
            and proj==time+2*REGULAR_BATCHES*worst+40 and proj<=MAX_RELEASE_SECONDS
            and 0<peaks["allocated_bytes"]<=peaks["reserved_bytes"]<=MAX_BYTES,
            "E357_physical_resource_or_clock_budget_did_not_reproduce")
    return body


def authority(args,p,cfg):
    telemetry=read(args.e332_result,PARENT_E332_RESULT)
    auth=read(args.e332_authorization,PARENT_E332_AUTHORIZATION)
    roster=cfg.cells(p)
    require(telemetry.get("study")=="kam-e332-contextual-alias-margin-v1"
            and telemetry.get("manifest_sha256")==PARENT_E332_STAGE
            and telemetry.get("authorization_sha256")==PARENT_E332_AUTHORIZATION
            and telemetry.get("development_only") is True and telemetry.get("no_effect_on_original_E322_decision") is True
            and telemetry.get("original_E322_release_was") is False
            and auth.get("study")==telemetry["study"] and auth.get("manifest_sha256")==PARENT_E332_STAGE
            and auth.get("verified_native_E322_summary") is True and auth.get("all_60_final_checkpoint_file_checks") is True
            and auth.get("E322_release_was") is False and auth.get("held_authority_granted") is False
            and len(auth.get("final_roster",[]))==len(roster)==60
            and all((row["slot"],row["seed"],row["family"],row["objective"])==(i,*bound)
                    for i,(row,bound) in enumerate(zip(auth["final_roster"],roster,strict=True))),
            "E357_exact_E332_development_and_final_fit_lock_not_met")
    true_roster=tuple(record for record in auth["final_roster"] if record["objective"]=="true-address")
    require(tuple((r["seed"],r["family"]) for r in true_roster)==ROSTER and all(
        HEX.fullmatch(r[k]) for r in true_roster for k in
        ("E322_receipt_sha256","final_file_sha256","final_tensor_sha256")),
        "E357_original_twenty_true_address_checkpoint_pins_changed")
    return auth,true_roster


def group_metrics(blocks,panel):
    require(len(blocks)==REGULAR_BATCHES and all(set(b)==set(blocks[0]) for b in blocks)
            and tuple(np.bincount(panel.components))==(32,)*COMPONENTS,
            "E357_complete_canonical_batch_or_component_roster_failed")
    results={}
    for name in sorted(blocks[0]):
        all_contexts=np.concatenate([b[name] for b in blocks]).astype(np.float64)
        require(all_contexts.shape==(GROUPS,) and np.isfinite(all_contexts).all(),
                "E357_context_geometry_or_finiteness_changed")
        results[name]=(np.bincount(panel.components,weights=all_contexts,minlength=COMPONENTS)/32).tolist()
    return results


def run_cell(args,p,cfg,source,base,e332,geometry,auth,true_roster):
    old=cfg.old
    device="cuda"
    runtime=old.runtime(p,device)
    start=monotonic()
    gate=check_canary(args.canary,args.canary_pin,args.stage_pin,runtime)
    torch.cuda.reset_peak_memory_stats()
    require(0<=args.cell<FITS and args.fits.is_dir() and not args.fits.is_symlink(),
            "E357_invalid_cell_or_original_fit_directory")
    record=true_roster[args.cell]
    panel,provenance=fresh(p,source,geometry,auth)
    parent_dir=args.fits/f"cell-{record['slot']:02d}"
    require(parent_dir.is_dir() and not parent_dir.is_symlink(),"E357_unverified_parent_fit_cell")
    native=read(parent_dir/"receipt.json",record["E322_receipt_sha256"])
    terminal=native["trajectory"][-1]
    require((native["cell"],native["seed"],native["arm"],native["objective"])
            ==(record["slot"],record["seed"],record["family"],"true-address")
            and native["terminal_status"]=="complete" and native["held_wires_constructed"] is False
            and terminal["age"]==2048 and terminal["checkpoint_file"]==PREPARE
            and terminal["checkpoint_sha256"]==record["final_file_sha256"]
            and terminal["tensors_sha256"]==record["final_tensor_sha256"],
            "E357_parent_fit_receipt_or_final_age_changed")
    model=e332.load_model(old,p,base,device,record["family"],record["seed"],parent_dir/PREPARE,record)
    results=[]
    for left in range(0,len(panel.labels[0]),BATCH):
        results.append(batch(p,old,base,model,panel,left,device))
        memory=guard(old,device,start)
    require(base.parameter_pin(model)==record["final_tensor_sha256"],
            "E357_frozen_parameters_changed_during_inference")
    return {
        "study":STUDY,"protocol_sha256":PROTOCOL_SHA,"stage_manifest_sha256":args.stage_pin,
        "E332_result_sha256":PARENT_E332_RESULT,"E332_authorization_sha256":PARENT_E332_AUTHORIZATION,
        "E357_canary_sha256":args.canary_pin,"parent_fit":record,"cell":args.cell,"runtime":runtime,
        "status":"complete","source":provenance,"physical_batches":REGULAR_BATCHES,
        "complete_match_grid":True,"forward_calls":FORWARDS_PER_BATCH*REGULAR_BATCHES,
        "stock_identity_first_block_and_locality_all_pass":True,
        "source_or_donor_or_checkpoint_assets_exported":False,"E322_held_access":False,
        "component_means":group_metrics(results,panel),"hardware":{
            "allocator_peaks":memory,"whole_application_wall_s":monotonic()-start,
            "admission_projected_seconds":gate["full_cell_projection_s"],
        },
    }


def _array(stacked,k):
    return np.asarray([[stacked[(s,a)]["component_means"][k] for a in FAMILIES]
                       for s in SEEDS],dtype=np.float64)


def _bootstrap(effects,component_draws,seed_draws,*,points_per_unit=100):
    require(effects.shape==(5,4,12) and np.isfinite(effects).all(),"E357_invalid_contrast_geometry")
    by_seed=effects.mean(axis=(1,2))*points_per_unit
    per_seed_draw=effects.mean(axis=1)[:,component_draws].mean(axis=2).T*points_per_unit
    fixed=per_seed_draw.mean(axis=1)
    crossed=per_seed_draw[np.arange(len(seed_draws))[:,None],seed_draws].mean(axis=1)
    return {
        "point":float(by_seed.mean()),"units":"percentage_points" if points_per_unit==100 else "score_units",
        "by_fixed_seed":{str(s):float(v) for s,v in zip(SEEDS,by_seed,strict=True)},
        "by_fixed_family":{a:float(v) for a,v in zip(FAMILIES,effects.mean(axis=(0,2))*points_per_unit,strict=True)},
        "fixed_seed_paired_component_interval_95":np.quantile(fixed,[.025,.975]).tolist(),
        "crossed_seed_component_sensitivity_interval_95":np.quantile(crossed,[.025,.975]).tolist(),
        "positive_seed_count":int((by_seed>0).sum()),
        "leave_one_seed_out_min_max":[float(z) for z in sorted(
            [np.delete(by_seed,i).mean() for i in range(len(SEEDS))])[::4]],
    }


def numerical_reduce(stacked):
    require(set(stacked)==set(ROSTER),"E357_required_twenty_final_cells_missing")
    known=stacked[ROSTER[0]]["component_means"]
    klist=tuple(sorted(known))
    require(len(klist)==211 and all(set(x["component_means"])==set(klist) for x in stacked.values())
            and all(v in known for pair in CONTRASTS.values() for v in pair),
            "E357_paired_readout_metric_roster_changed")
    draws=np.random.Generator(np.random.PCG64(BOOT_SEED)).integers(0,COMPONENTS,size=(DRAWS,COMPONENTS))
    seed_draws=np.random.Generator(np.random.PCG64(CROSS_SEED)).integers(0,len(SEEDS),size=(DRAWS,len(SEEDS)))
    tallies={name:_array(stacked,name) for name in klist}
    require(all(a.shape==(len(SEEDS),len(FAMILIES),COMPONENTS) and np.isfinite(a).all() for a in tallies.values()),
            "E357_invalid_complete_component_input")
    absolute={k:{"equal_weight_mean":float(v.mean()),
                 "by_family":dict(zip(FAMILIES,map(float,v.mean(axis=(0,2))),strict=True)),
                 "by_seed":dict(zip(map(str,SEEDS),map(float,v.mean(axis=(1,2))),strict=True))}
              for k,v in tallies.items()}
    comparison={k:_bootstrap(tallies[a]-tallies[b],draws,seed_draws,
                              points_per_unit=1 if k.endswith("signed_margin") else 100)
                for k,(a,b) in CONTRASTS.items()}
    def pass_rate(name,threshold):
        v=comparison[name]
        return (v["point"]>=threshold-1e-12 and v["fixed_seed_paired_component_interval_95"][0]>0
                and v["positive_seed_count"]>=4)
    source=pass_rate("correct_orientation_minus_inverted",2.)
    rank=pass_rate("requested_minus_nonrequested_donor_rank_both",5.)
    signed=comparison["requested_minus_nonrequested_signed_margin"]["fixed_seed_paired_component_interval_95"][0]>0
    output=pass_rate("requested_minus_nonrequested_first_alias_strict_all_both",5.)
    retained=comparison["requested_minus_nonrequested_first_equal_strict_all_both"][
        "fixed_seed_paired_component_interval_95"][0]>-5
    return {"decisions":{"orientation_specificity":source,"causal_attention_margin":rank and signed,
                         "output_effect_gate_alone":output,"equal_bit_noninferiority":retained,
                         "complete_causal_answer_transfer":source and rank and signed and output and retained},
            "matched_comparisons":comparison,"absolute_complete_grid":absolute,
            "bootstrap":{"draws":DRAWS,"components":COMPONENTS,"fixed_families":len(FAMILIES),"fit_seeds":len(SEEDS),
                         "PCG64_component_seed":BOOT_SEED,"PCG64_crossed_seed":CROSS_SEED,"source_rows":3072},
            "original_E322_held_release_changed":False,"original_E322_held_read":False,
            "causal_scope":"Externally selected operands at one layer of a fixed generated reader."}


def reduce_cells(args, p,cfg,source,geometry,auth,true_roster):
    runtime={"device":"cuda","gpu":p["runtime"]["gpu"],"torch":p["runtime"]["torch"],"cuda":p["runtime"]["cuda"],
             "precision":p["runtime"]["cuda_precision"],
             "sdpa":"forced CUDA Flash for BF16 fit and readout; FP32 math parity only","tf32":False}
    check_canary(args.canary,args.canary_pin,args.stage_pin,runtime)
    _,expected_source=fresh(p,source,geometry,auth)
    names={f"cell-{i:02d}.safe.json" for i in range(FITS)}
    require(args.cells.is_dir() and not args.cells.is_symlink()
            and {v.name for v in args.cells.glob("cell-*")}==names,"E357_expected_full_local_cell_roster")
    data,pins={},{}
    for i,record in enumerate(true_roster):
        path=args.cells/f"cell-{i:02d}.safe.json"
        pin=digest(path)
        item=read(path,pin)
        require(item.get("study")==STUDY and item.get("protocol_sha256")==PROTOCOL_SHA
                and item.get("stage_manifest_sha256")==args.stage_pin and item.get("E357_canary_sha256")==args.canary_pin
                and item.get("E332_result_sha256")==PARENT_E332_RESULT
                and item.get("E332_authorization_sha256")==PARENT_E332_AUTHORIZATION and item.get("cell")==i
                and item.get("parent_fit")==record and item.get("runtime")==runtime
                and item.get("source")==expected_source and item.get("status")=="complete"
                and item.get("physical_batches")==REGULAR_BATCHES
                and item.get("forward_calls")==FORWARDS_PER_BATCH*REGULAR_BATCHES
                and item.get("complete_match_grid") is True
                and item.get("stock_identity_first_block_and_locality_all_pass") is True
                and item.get("source_or_donor_or_checkpoint_assets_exported") is False
                and item.get("E322_held_access") is False,
                "E357_bound_cell_scope_or_lineage_changed")
        clocks=item["hardware"]
        peaks=clocks["allocator_peaks"]
        require(0<clocks["whole_application_wall_s"]<=MAX_APP_SECONDS
                and 0<peaks["allocated_bytes"]<=peaks["reserved_bytes"]<=MAX_BYTES,
                "E357_bad_completed_cell_resource_bound")
        data[record["seed"],record["family"]]=item
        pins[str(i)]=pin
    return {
        "study":STUDY,"protocol_sha256":PROTOCOL_SHA,"stage_manifest_sha256":args.stage_pin,
        "E332_result_sha256":PARENT_E332_RESULT,"E332_authorization_sha256":PARENT_E332_AUTHORIZATION,
        "E357_canary_sha256":args.canary_pin,"matched_cells":FITS,
        "source":expected_source,"owner_terminal_receipts_sha256":pins,
        **numerical_reduce(data),
    }


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--e332-stage",type=Path,required=True)
    parser.add_argument("--stage-pin",required=True)
    phase=parser.add_subparsers(dest="phase",required=True)
    a=phase.add_parser("canary")
    a.add_argument("--output",type=Path,required=True)
    for cmd in ("cell","reduce"):
        a=phase.add_parser(cmd)
        for key in ("canary","e332-result","e332-authorization","output"):
            a.add_argument("--"+key,type=Path,required=True)
        a.add_argument("--canary-pin",required=True)
        if cmd=="cell":
            a.add_argument("--cell",required=True,type=int)
            a.add_argument("--fits",required=True,type=Path)
        else:
            a.add_argument("--cells",required=True,type=Path)
    args=parser.parse_args()
    require(HEX.fullmatch(args.stage_pin) and args.output.parent.is_dir() and not args.output.exists(),
            "E357_untrusted_stage_or_output")
    own=verify_tree(HERE,"E357_STAGE.sha256",args.stage_pin)
    require({"run_e357.py","PROSPECTIVE_E357.md","causal_e357.py","fixture_e357.py"}<=own,
            "E357_missing_root_source_manifest")
    p,cfg,source,base,e332,geometry=engine(args.e332_stage)
    if args.phase=="canary":
        report=canary(p,cfg,base,geometry,args.stage_pin)
    else:
        auth,roster=authority(args,p,cfg)
        report=(run_cell(args,p,cfg,source,base,e332,geometry,auth,roster) if args.phase=="cell"
                else reduce_cells(args,p,cfg,source,geometry,auth,roster))
    write(args.output,report)
    if args.phase=="canary" and not report["passes"]:
        raise SystemExit("E357 physical resource gate missed")


if __name__=="__main__":
    main()
