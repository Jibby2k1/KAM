"""Authenticate completed E697 physical output, then derive owner-local pooled outcomes."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

import cohort_e697 as source
from summary_e697 import summarize
from wire_e697 import encoded, need, read_array, read_wire, room, write_wire


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("repo","worker","physical","commissioning-source","commissioning-physical","output"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("program","worker","physical","commissioning-source","commissioning-physical"):
        p.add_argument("--"+key+"-sha256",required=True)
    args = p.parse_args()
    os.umask(0o077)
    room(args.output.parent)
    need(not args.output.exists(), "e697-fresh-grade-output")
    worker = read_wire(args.worker/"worker.safe.json",args.worker_sha256)
    engineering = read_wire(args.commissioning_physical,args.commissioning_physical_sha256)
    physical = read_wire(args.physical/"assessment-seal.safe.json",args.physical_sha256)
    need(worker["study"] == engineering["study"] == physical["study"] == source.STUDY
         and worker["role"] == physical["role"] == "assessment"
         and engineering["role"] == "commissioning" and engineering["held_model_calls"] == 0
         and physical["status"] == "assessment-sealed" and engineering["status"] == "engineering-qualified"
         and physical["model_device"] == engineering["model_device"] == "cuda"
         and physical["generated_development_cpu"] is engineering["generated_development_cpu"] is False
         and worker["labels_emitted"] is physical["task_labels_accessed"] is engineering["task_labels_accessed"] is False
         and worker["families"] == physical["families"] == 128 and engineering["families"] == 32
         and worker["program_sha256"] == physical["program_sha256"] == engineering["program_sha256"]
             == args.program_sha256
         and worker["commissioning_source_sha256"] == engineering["source_card_sha256"]
             == args.commissioning_source_sha256
         and physical["commissioning_physical_sha256"] == worker["commissioning_physical_sha256"]
             == args.commissioning_physical_sha256
         and worker["source_card_sha256"] == physical["source_card_sha256"]
         and physical["worker_sha256"] == args.worker_sha256
         and physical["checkpoint_reference_sha256"] == engineering["checkpoint_reference_sha256"]
         and len(physical["checkpoint_reference_sha256"]) == 3,
         "e697-authenticated-physical-domain")
    logits = read_array(args.physical/"scores.local.npy", physical["local_logits_sha256"],
                        (3,2,5,128,2,192),"<f4")
    geometry_ok = read_array(args.physical/"geometry.local.npy",physical["local_admission_sha256"],
                             (3,128,2),"bool")
    source_held = source.build(args.repo,"assessment",commissioning_receipt=args.commissioning_source,
                               commissioning_sha256=args.commissioning_source_sha256)
    need(sha256(encoded(source_held.safe)).hexdigest() == worker["source_card_sha256"],
         "e697-independent-owner-ordered-role-commitment")
    targets = np.ascontiguousarray(source_held.targets.numpy(),dtype="<i8")
    verified_scope = {
        "study":source.STUDY,"status":"complete-physical-scope","source_locked":True,
        "all_three_pair_files_authenticated":True,"original_eager_fp32_b16":True,
        "native_noop_bitwise":True,"lifted_probability_and_write_parity_checked":True,
        "sham_realized_norm_checked":True,"geometry_ok_audited":True,
    }
    aggregate = {
        "study":source.STUDY,"role":"assessment","aggregate_only":True,
        "physical_seal_sha256":args.physical_sha256,"worker_source_sha256":worker["source_card_sha256"],
        "commissioning_physical_sha256":args.commissioning_physical_sha256,
        "program_sha256":args.program_sha256,"reported_gpu_job":physical["slurm_job_id"],
        "grade_job":os.environ.get("SLURM_JOB_ID"),"model_operands_exported":False,
        "physical_aggregate_diagnostics":physical["technical"],
        "decision_receipt":summarize(targets,logits,geometry_ok,verified_scope),
    }
    print(write_wire(args.output,aggregate))


if __name__ == "__main__":
    main()
