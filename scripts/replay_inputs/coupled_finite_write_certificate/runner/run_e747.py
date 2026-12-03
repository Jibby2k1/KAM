"""Owner-local coupled finite coefficient-chart exclusion on existing text roles."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from archive_e713 import MODELS, archive_plan, restore
from coupled_e747 import METHODS, RADII, certify
from canary_e713 import configure
from native_e716 import _build_requested_grid, _native_banks, capture_native_e716
from run_e739 import get_selection, TINY_VALID_WORKER
from run_e735 import E716_STAGE, SELECTION, TINY, TINY_QUAL, WIKI, WIKI_QUAL, WIKI_WORKER
from source_e716 import load_role
from source_e720 import load_worker
from wire_e697 import room, write_wire
from write_geometry_e729 import affine_chart, solve_ball

STUDY="kam-e747-native-coupled-chart-exclusion-v1"
PROTOCOL="73071bebc6001f16f726b97127b08ed53649d119e4e93b6a571f1ad889aee48c"
WIKI_SOURCE_STAGE="72c141a068aab3aeac23c69971ea45a4bff1c022e3be6d24fa18f40bd05f15b5"
EARLY_SOURCE=TINY.parent/"kam_e716_learned_score_text_20261203_v1/qualified-v1"
COUNTS={"TinyStories":64,"WikiText":128}
WIDTH,BATCH=128,16


def need(condition,reason):
    if not condition:
        raise ValueError("e747-"+reason)


def data_role(role,pairs):
    if role=="TinyStories":
        _,data=load_role(EARLY_SOURCE/"validation/worker",TINY_VALID_WORKER,
                         qualification_sha256=TINY_QUAL,role="validation")
        return data,TINY_VALID_WORKER
    worker,data=load_worker(WIKI/"held-role-v1/worker",WIKI_WORKER,
                            qualification_sha256=WIKI_QUAL,selection_sha256=SELECTION,
                            source_stage_sha256=WIKI_SOURCE_STAGE)
    need(worker["selected_ordinals"]==pairs and worker["labels_in_worker"] is False,"wiki-worker-frozen-roles")
    return data,WIKI_WORKER


def result_counts(reports,views,chart_stops):
    admitted = [row for row in reports if row is not None]
    n = len(admitted)
    by_method = {name: [sum(row[j][i] for row in admitted) for i in range(len(RADII))]
                 for j, name in enumerate(METHODS)}
    union = [sum(any(outcomes[i] for outcomes in row) for row in admitted) for i in range(len(RADII))]
    need(len(reports)+chart_stops == views and all(b <= a <= n for a,b in zip(union,union[1:])),
         "complete-owner-counts-and-certificate-order")
    return {"views":views,"nontrivial_complete_targets":n,"target_norm_at_or_below_floor":len(reports)-n,
            "chart_or_parent_geometry_stops":chart_stops,"radius_factors":list(RADII),
            "method_certified_exclusions":by_method,"union_exclusions":union,
            "eligible_not_excluded":[n-u for u in union]}


def run(args):
    configure()
    need(torch.cuda.is_available(),"native-cuda")
    start=monotonic()
    device=torch.device("cuda")
    pairs=get_selection()
    data,worker_pin=data_role(args.role,pairs)
    n=COUNTS[args.role]
    raw=np.frombuffer(data,dtype=np.uint8).copy().reshape(n,WIDTH)
    specs=archive_plan(args.archive)
    reports=[]
    by_model=[]
    stops=0
    for m,spec in enumerate(specs):
        ordinal=pairs[m][1]
        beta=(ordinal-8)/16
        model=restore(args.archive,spec,device)
        seen=[]
        missed=0
        for first in range(0,n,BATCH):
            words=torch.from_numpy(raw[first:first+BATCH]).to(device=device,dtype=torch.int64).contiguous()
            capture=capture_native_e716(model,words)
            requests,status,_,ranks,_,_,_,_= _build_requested_grid(capture)
            projection=np.ascontiguousarray(capture.head_projection.detach().cpu().numpy(),dtype="<f8")
            pre_delta=np.ascontiguousarray(
                (requests[1,ordinal].double()-capture.stock.issued_head.double()).detach().cpu().numpy(),dtype="<f8")
            for row,(bank,mass) in enumerate(_native_banks(capture)):
                if status[1,row]!=0:
                    missed+=1
                    continue
                try:
                    chart=affine_chart(bank.keys,bank.p,int(ranks[row]))
                except ValueError:
                    missed+=1
                    continue
                target=projection@pre_delta[row]
                stock = bank.p / bank.p.sum()
                values = (projection @ bank.values.T) * stock
                jacobian = mass * (values @ (chart.scores - stock @ chart.scores))
                tangent_witness = solve_ball(abs(beta) * jacobian, target).witness
                result = certify(chart.scores, bank.values, projection, bank.p, mass, target,
                                 (target, tangent_witness), beta)
                seen.append(result)
            need(monotonic()-start<1800 and torch.cuda.max_memory_allocated() < (8<<30),
                 "packed-audit-engineering-fence")
        by_model.append({"seed":MODELS[m][0],"model":MODELS[m][1],
                        **result_counts(seen,n,missed)})
        reports.extend(seen)
        stops+=missed
        del model
    return {
        "study":STUDY,"status":"complete-pooled-coupled-chart-exclusion","role":args.role,"pooled_only":True,
        "protocol_sha256":PROTOCOL,"stage_sha256":args.stage_sha256,"worker_sha256":worker_pin,
        "parent_train_selection_sha256":SELECTION,"parent_native_stage_sha256":E716_STAGE,
        "physical_native_stock_replay_verified":True,"target_words_original_native_requested_residual":True,
        "test_labels_used":False,"terminal_outputs_used_for_certificate":False,
        "representational_scope":"exact-real-coefficients-in-retained-represented-chart",
        "pooled":result_counts(reports,n*6,stops),"by_model":by_model,
        "slurm_job_id":os.environ.get("SLURM_JOB_ID"),
    }


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=tuple(COUNTS),required=True)
    cli.add_argument("--archive",type=Path,required=True)
    cli.add_argument("--stage-sha256",required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    os.umask(0o077)
    room(args.output.parent)
    need(not args.output.exists(),"owner-immutable-output")
    try:
        safe=run(args)
    except (KeyError,AttributeError,ValueError,TypeError,RuntimeError,OSError,ArithmeticError) as error:
        reason=str(error)
        if re.fullmatch(r"e\d{3}-[a-z0-9-]{1,128}",reason) is None:
            reason="e747-private-"+type(error).__name__.lower()
        print(write_wire(args.output.with_name("stop.safe.json"),{"study":STUDY,
              "status":"typed-stop","reason":reason,"role":args.role,"slurm_job_id":os.environ.get("SLURM_JOB_ID")}))
        return 2
    print(write_wire(args.output,safe))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
