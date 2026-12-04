"""Authenticate three stock-only WikiSQL head geometry reports and freeze candidate masks."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from select_head_masks import describe_pair_geometry, select_masks


STUDY = "kam-wikisql-development-block9-12-head-geometry-v1"
SEEDS = (731201, 731211, 731221)
PINS = {
    "protocol_sha256": "cb2c861a0354dec7786ea3c28d1fc0598fc9799a411ca266b0ddae1f289ffe6b",
    "held_half_receipt_sha256": "7b76fd818966462de1b890b96b434a51f2b10a8aae86771305eea65a2e2312c3",
    "geometry_manifest_sha256": "4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e",
    "development_receipt_sha256": "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a",
}
COMMON = {
    "study": STUDY, "layers": [9, 10, 11, 12], "query_heads": 32, "kv_heads": 8,
    "head_dimension": 128, "worlds_per_case": 3, "mirrors_per_world": 2,
    "stock_logits_exact": True, "stock_margins_exact": True, "archived_stock_margins_exact": True,
    "all_registered_geometry_layers_checked": True, "stock_output_unchanged": True,
    "held_worlds_accessed": False, "outcomes_exported": False, **PINS,
}


def authenticated(path, digest):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError("expected an ordinary receipt file and its independent SHA-256")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("receipt bytes differ from their independent seal")
    return json.loads(payload)


def admit(report, seed, job, development, *, canary):
    required = COMMON | {
        "phase": "canary" if canary else "stock_only", "seed": seed, "array_index": SEEDS.index(seed),
        "paired_components": 2 if canary else 48, "job_id": job, "stock_profiles_exported": not canary,
        "wire_sha256": development["layout_wire_sha256"],
        "archived_worker_tape_sha256": development["worker_tape_sha256_by_seed"][str(seed)],
        "source_checkpoint_sha256": development["worker_source_checkpoint_sha256_by_seed"][str(seed)],
    }
    if canary:
        required["distinct_native_widths_checked"] = True
    if (re.fullmatch(r"[1-9][0-9]*", job) is None
            or set(report) != set(required) | {"adapter_sha256"} | (set() if canary else {"profiles"})
            or any(type(report[name]) is not type(expected) or report[name] != expected
                   for name, expected in required.items())
            or not isinstance(report["adapter_sha256"], str)
            or re.fullmatch(r"[a-f0-9]{64}", report["adapter_sha256"]) is None):
        raise ValueError("report does not match the sealed study, phase, fit, authority, or Slurm job")


def write_receipt(out, receipt):
    with NamedTemporaryFile(prefix=".head-selection-", dir=out.parent) as handle:
        handle.write(json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        handle.flush()
        os.link(handle.name, out)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, type=Path)
    parser.add_argument("--canary", nargs=3, required=True, metavar=("FILE", "SHA", "JOB"))
    parser.add_argument("--fit", nargs=4, action="append", required=True, metavar=("SEED", "FILE", "SHA", "JOB"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair-geometry-out", type=Path)
    args = parser.parse_args()
    outputs = [args.out] if args.pair_geometry_out is None else [args.out, args.pair_geometry_out]
    if len({path.resolve() for path in outputs}) != len(outputs) or any(
            path.exists() or path.is_symlink() for path in outputs):
        parser.error("receipts require distinct new output paths")

    development = authenticated(args.development, PINS["development_receipt_sha256"])
    canary_path, canary_sha, canary_job = args.canary
    control = authenticated(canary_path, canary_sha)
    admit(control, SEEDS[0], canary_job, development, canary=True)
    profiles, commitments, jobs = {}, {}, {canary_job}
    for seed_text, path, digest, job in args.fit:
        seed = int(seed_text)
        if seed not in SEEDS or seed in profiles or job in jobs:
            raise ValueError("the three distinct registered seed receipts and jobs are required")
        report = authenticated(path, digest)
        admit(report, seed, job, development, canary=False)
        if seed == SEEDS[0] and report["adapter_sha256"] != control["adapter_sha256"]:
            raise ValueError("the full stock replay and native canary must use the same checkpoint")
        profiles[seed] = report["profiles"]
        commitments[str(seed)] = {"job_id": job, "sha256": digest, "adapter_sha256": report["adapter_sha256"]}
        jobs.add(job)
    if set(profiles) != set(SEEDS):
        raise ValueError("the three distinct registered seeds are required")

    receipt = {"study": "kam-wikisql-development-head-mask-selection-v1", **PINS,
               "canary": {"job_id": canary_job, "sha256": canary_sha}, "fit_receipts": commitments,
               "scope": "stock development geometry only", "selection": select_masks(profiles)}
    if args.pair_geometry_out is not None:
        diagnostic = {"study": "kam-wikisql-development-projected-pair-geometry-v1", **PINS,
                      "fit_receipts": commitments, "selection_sha256": receipt["selection"]["selection_sha256"],
                      **describe_pair_geometry(profiles, receipt["selection"])}
        write_receipt(args.pair_geometry_out, diagnostic)
    write_receipt(args.out, receipt)


if __name__ == "__main__":
    main()
