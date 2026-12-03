"""Profile the tested score family over every trained radial head, without labels."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import math
import os
import re

import numpy as np
import torch

from audit_e701 import AuditStop, audit_rows, capture_all
import cohort_e697 as source
from project_e697 import fit_fixed_keys
from run_e697 import SEEDS, load_pair
from wire_e697 import need, read_array, read_wire, room, write_wire

E697 = "61b84c1a05c676d7c8c36dbc1ee813bc31a315185ece566ddfba48a72383a8c2"
ROLES = {
    "commissioning": (32,"e57fd291f71580352753fe66da177b3fa4bdec607d3167cc262b23d118481e9e"),
    "assessment": (128,"bc99beb039993adf13a4816c2c7d43cec5417cb6004369ea6f4688e66d6ead3d"),
}
FIELDS = (
    "visible_keys","key_rank","weighted_key_smallest_retained_singular_ratio","bandwidth","metric_max_min_ratio","metric_effective_spread",
    "metric_effective_mean","prepared_key_max_unit_norm_error","raw_key_norm_rms",
    "h_weighted_rms","h_residual_weighted_rms","h_residual_raw_share","fixed_key_forward_kl",
    "local_kl_quadratic","value_centered_rms","value_orthogonal_rms",
    "tangent_pre_ov_rms","tangent_post_ov_rms","tangent_normalized_coupling",
    "finite_probability_half_l1","finite_pre_ov_rms","finite_post_ov_rms","native_pre_ov_rms","native_post_ov_rms",
    "finite_pre_over_native_rms","finite_post_over_native_rms","native_mass_error",
    "anchored_score_error","analytic_probability_half_l1_error","native_write_relative_error","fitted_key_moment_error",
    "finite_write_recheck_relative_error",
)



def stock_inputs(parent, role, limit):
    families,pin = ROLES[role]
    worker = parent / f"{role}-v1" / "input"
    lock = read_wire(worker/"worker.safe.json", pin)
    need(lock["study"] == source.STUDY and lock["role"] == role
         and lock["families"] == families and lock["program_sha256"] == E697
         and lock["labels_emitted"] is False, "e701-parent-keyless-roster")
    raw = read_array(worker/"raw.local.npy",lock["raw_sha256"],(families,2,257,237),"<f4")
    query = read_array(worker/"query.local.npy",lock["query_sha256"],(families,2),"<i8")
    if limit is not None:
        return raw[:limit],query[:limit]
    return raw,query


def compute_profile(model, repo, raw, query, device):
    profiles = [[] for _ in range(8)]
    for first in range(0,len(raw),8):
        role = slice(first,first+8)
        physical_raw = torch.from_numpy(np.array(raw[role])).reshape(16,257,237).to(device)
        views = torch.from_numpy(np.array(query[role])).reshape(16).to(device)
        tokens,actual = source.prepare(repo,physical_raw,views)
        captured = capture_all(model,tokens.contiguous(),actual)
        observation = audit_rows(captured,fit_fixed_keys)
        need(len(observation)==8 and all(len(rows)==16 for rows in observation),
             "e701-complete-fixed-head-row-order")
        for existing,rows in zip(profiles,observation,strict=True):
            existing.extend(rows)
    return profiles


def summarize_slot(rows, calibration):
    complete = [row for row in rows if row["status"]=="complete"]
    unresolved = Counter(row["reason"] for row in rows if row["status"]=="unresolved")
    need(len(complete)+sum(unresolved.values())==len(rows)
         and all(re.fullmatch(r"e701-[a-z0-9_-]+",reason) for reason in unresolved),
         "e701-known-slot-dispositions")
    result = {"views":len(rows),"complete_views":len(complete),"unresolved":dict(unresolved)}
    stats = {}
    fields = (*FIELDS,"calibration_relative_post_ov_rms")
    def collect(row,key):
        if key=="calibration_relative_post_ov_rms":
            return row["finite_post_ov_rms"]/calibration if calibration else None
        return row[key]
    for key in fields:
        values = [value for row in complete if (value:=collect(row,key)) is not None]
        need(all(math.isfinite(v) for v in values),"e701-finite-aggregate-members")
        if values:
            quantile = np.quantile(values,[.1,.5,.9],method="linear")
            stats[key] = {"n":len(values),"mean":float(np.mean(values)),
                          "p10":float(quantile[0]),"median":float(quantile[1]),"p90":float(quantile[2]),
                          "max":float(max(values))}
        else:
            stats[key] = {"n":0}
    qualifiers=[]
    kl,dose=0,0
    for row in rows:
        complete_row = row["status"]=="complete"
        if not complete_row or calibration is None:
            qualifiers.append(False)
            continue
        k = row["fixed_key_forward_kl"] - 1e-10 >= .001
        d = row["finite_post_ov_rms"] >= .01*calibration
        kl += int(k)
        dose += int(d)
        qualifiers.append(k and d)
    result.update(calibration_post_ov_rms=calibration,quantiles=stats,
                  kl_floor_views=kl,analytic_dose_floor_views=dose,
                  both_numeric_floors_views=sum(qualifiers),
                  both_worlds_numeric_floors_families=sum(a and b for a,b in zip(
                      qualifiers[::2],qualifiers[1::2],strict=True)))
    return result


def scan(args):
    parent=args.parent.resolve(strict=True)
    repo=parent/"stage-v1/repo"
    device=torch.device(args.device)
    need(device.type=="cuda" or args.generated_cpu,"e701-specified-device")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if device.type=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, decoder, _ = source.source_modules(repo,source.read_lock())
    limit=8 if args.generated_cpu else None
    commission=stock_inputs(parent,"commissioning",limit)
    assessment=None if args.generated_cpu else stock_inputs(parent,"assessment",None)
    records=[]
    for i,seed in enumerate(SEEDS):
        if args.generated_cpu:
            model=decoder.make_decoder("radial_without_position",seed,device).eval()
        else:
            models,_=load_pair(args.checkpoints,i,decoder.make_decoder,device)
            model=models["radial"]
            del models
        commissioning=compute_profile(model,repo,*commission,device)
        held = None if assessment is None else compute_profile(model,repo,*assessment,device)
        for slot,rows in enumerate(commissioning):
            natives=[row["native_post_ov_rms"] for row in rows if row["status"]=="complete"]
            calibration=None if len(natives)!=len(rows) else float(np.sqrt(np.mean(np.square(natives))))
            records.append({
                "seed":seed,"block":slot//4,"head":slot%4,
                "commissioning":summarize_slot(rows,calibration),
                "assessment":None if held is None else summarize_slot(held[slot],calibration),
            })
        if args.generated_cpu:
            break
    return {"study":"kam-e701-radial-head-geometry-v1","status":"descriptive-aggregate",
            "parent_e697":E697,"e701_stage_sha256":args.stage_sha256,
            "device":device.type,"generated_cpu":args.generated_cpu,"logits_exported":False,
            "task_labels_opened":False,"scope":"read-only label-free E697 cohorts",
            "physical_attested_stock_capture_pristine":True,
            "model_job_id":os.environ.get("SLURM_JOB_ID"),"slots":records}


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("parent","checkpoints","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--stage-sha256",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--generated-cpu",action="store_true")
    args=p.parse_args()
    os.umask(0o077)
    room(args.output.parent)
    need(not args.output.exists(),"e701-fresh-aggregate-receipt")
    try:
        result=scan(args)
    except AuditStop as error:
        reason=str(error)
        if not re.fullmatch(r"e701-[a-z0-9_-]{1,110}",reason):
            reason="e701-typed-physical-audit-stop"
        write_wire(args.output,{"study":"kam-e701-radial-head-geometry-v1","status":"typed-stop","reason":reason})
        raise SystemExit(2)
    print(write_wire(args.output,result))


if __name__=="__main__":
    main()
