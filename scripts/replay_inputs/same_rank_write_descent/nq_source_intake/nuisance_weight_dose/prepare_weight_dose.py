"""Bind six authorized native directions and issue matched BF16 weight words without scores."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from types import SimpleNamespace

import torch

from native_learning import ROUTES, SEEDS, load_parent, native_stage, read_private, require, unique_fields, write_tensors
from weight_dose import smallest_common_radius, word_view


STUDY = "kam-nq-evidence-specific-weight-geometry-v1"
SOURCE_OF_DIRECTIONS = "kam-nq-evidence-specific-native-basis-v1"
DIRECTION_STAGE = "295ae3a4063b58bad2ca7b752076d8ba69bd452183548e9a02cfcd992aa756ea"
DIRECTION_PROTOCOL = "848f93e4dd379681370f3d22da811d8e22a78a424e94e711df58ff09a1418369"
ROLE = "0fdde284f9b7e8286b1ca9dfbbc7cb0e8362d8b544574fd3bc8306e10792be46"
MATERIAL = "5c024611f5c169157d93b3b5ea0fbc522e95d1c585a2a3b2d770e77d1e6c1d90"
JOB = re.compile(r"[1-9][0-9]*", re.ASCII)
DIGEST = re.compile(r"[a-f0-9]{64}", re.ASCII)
ACCOUNTS = ("joel.harley", "uf-dsi")
SLOTS = tuple((seed, route) for seed in SEEDS for route in ROUTES)


def account_check(entries):
    require(type(entries) is list and len(entries) == 6
            and all(type(row) is dict and set(row) == {"job", "account", "seed", "route", "execution_sha256"}
                    and type(row["job"]) is str and JOB.fullmatch(row["job"])
                    and type(row["execution_sha256"]) is str and DIGEST.fullmatch(row["execution_sha256"])
                    and row["account"] in ACCOUNTS for row in entries)
            and tuple((row["seed"], row["route"]) for row in entries) == SLOTS
            and len({row["job"] for row in entries}) == 6, "need all six independently pinned native jobs")
    info = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(row["job"] for row in entries),
                           "-o", "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"],
                          check=True, capture_output=True, text=True).stdout
    records = {}
    for line in info.splitlines():
        if not line:
            continue
        job, state, exit_code, account, partition, tres = line.split("|")
        require(job not in records and state == "COMPLETED" and exit_code == "0:0"
                and partition == "hpg-rtx6000" and "gres/gpu=1" in tres.split(","),
                "a native basis job lacks complete single-GPU fidelity")
        records[job] = account
    require(records == {row["job"]: row["account"] for row in entries},
            "basis account lineage changed or is incomplete")


def direction_inputs(args, base, entries, native):
    cohorts, provenance, frozen = {}, {}, {}
    for slot in entries:
        seed, route, job = slot["seed"], slot["route"], slot["job"]
        key = f"{seed}-{route}"
        root = base / "kam_nq_evidence_specific_native_basis_results_v1" / f"directions-{key}-{job}"
        raw = read_private(root / "execution.safe.json", slot["execution_sha256"])
        receipt = json.loads(raw, object_pairs_hook=unique_fields)
        expected = {"study": SOURCE_OF_DIRECTIONS, "seed": seed, "route": route, "job_id": job,
                    "materialization_sha256": MATERIAL, "basis_role_sha256": ROLE,
                    "protocol_sha256": DIRECTION_PROTOCOL, "native_precision": native.REFERENCE_PRECISION,
                    "basis_articles": 16, "geometry_passed": True, "zero_state_replayed_both_widths": True,
                    "archived_backbone_unchanged": True, "development_or_held_opened": False,
                    "removed_covectors_or_case_rows_exported": False}
        require(all(receipt.get(field) == value for field, value in expected.items()),
                "the exact full basis role must pass before issuing finite weight words")
        log = base / "kam_nq_evidence_specific_native_basis_logs_v1" / f"directions-{key}-{job}.out"
        require(f"{slot['execution_sha256']} execution.safe.json" in log.read_text().splitlines(),
                "basis execution record lacks scheduler stdout attestation")
        archive, checkpoint = load_parent(SimpleNamespace(seed=seed, fit_work=args.fit_work,
                                                            fit_authority=args.fit_authority,
                                                            model_root=args.model_root), native)
        require(checkpoint == receipt["archive_checkpoint_sha256"], "frozen up weight archive changed")
        stock = archive.up.weight.detach().cpu().bfloat16().contiguous()
        require(stock.shape == (4096, 64) and torch.isfinite(stock).all().item(), "invalid archived weight shape")
        if seed in frozen:
            require(torch.equal(word_view(stock), word_view(frozen[seed])), "stock weights differ between paired routes")
        else:
            frozen[seed] = stock
        content = read_private(root / "unit-directions.private.pt", receipt["direction_tape_sha256"])
        tensors = torch.load(BytesIO(content), weights_only=True, map_location="cpu")
        cohorts[key] = (stock, tensors)
        provenance[key] = slot | {"stock_weight_sha256": native_stage.tensor_fingerprint(stock),
                                   "private_direction_tape_sha256": receipt["direction_tape_sha256"]}
    return cohorts, provenance


def run(args):
    job = os.environ.get("SLURM_JOB_ID", "")
    require(JOB.fullmatch(job) and os.getenv("SLURM_JOB_PARTITION") == "hpg-default"
            and os.getenv("SLURM_JOB_ACCOUNT") == "uf-dsi" and not os.getenv("SLURM_JOB_GPUS"),
            "physical dose must run in its registered owner CPU job")
    own = args.out.parent.lstat()
    require(stat.S_ISDIR(own.st_mode) and own.st_uid == os.geteuid()
            and not (own.st_mode & 0o077) and not os.path.lexists(args.out),
            "need a fresh owner-only result directory")
    base = Path("/blue/uf-dsi") / os.environ["USER"]
    native_stage.pinned(args.protocol, args.protocol_sha256)
    native_stage.verify_imports()
    native = native_stage.native_helper(args.native_helper)
    data = json.loads(read_private(args.registry, args.registry_sha256), object_pairs_hook=unique_fields)
    require(set(data) == {"study", "direction_stage_sha256", "jobs"}
            and data["study"] == "kam-nq-evidence-specific-direction-jobs-v1"
            and data["direction_stage_sha256"] == DIRECTION_STAGE, "wrong direction manifest registry")
    account_check(data["jobs"])
    candidates, lineage = direction_inputs(args, base, data["jobs"], native)
    radius, issued, diagnostics = smallest_common_radius(candidates)
    args.out.mkdir(mode=0o700)
    safe = {"study": STUDY, "job_id": job, "direction_registry_sha256": args.registry_sha256,
            "direction_protocol_sha256": DIRECTION_PROTOCOL, "physics_protocol_sha256": args.protocol_sha256,
            "six_conditions": lineage, "physics_admitted": radius is not None, "selected_frobenius_radius": radius,
            "exact_attempt_diagnostics": diagnostics, "score_or_prompt_opened": False,
            "model_forward_run": False, "independent_holdout_opened": False}
    if radius is not None:
        safe["private_issued_weight_sha256"] = write_tensors(args.out / "issued-weights.private.pt", issued)
    pin = native_stage.write_once(args.out / "execution.safe.json", safe)
    print(pin, "execution.safe.json")


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    cli = ArgumentParser(description=__doc__)
    for name in ("registry", "protocol", "native-helper", "model-root", "fit-work", "fit-authority", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registry-sha256", "protocol-sha256"):
        cli.add_argument(f"--{name}", required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
