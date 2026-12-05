"""Capture three aggregate covectors on the already authorized basis role."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import stat

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from native_learning import (JOB, ROUTES, SEEDS, admit_materialization, case_tensors, load_parent,
                             native_stage, read_private, require, rows_for_role, scoring_function,
                             unique_fields, write_tensors)
from native_objective import VIEWS, capture_write_derivative, mean_token_nll
from protected_direction import build_directions, native_weight_covector
from route_control import fixed_route_write
from same_rank_core import _parent_basis


STUDY = "kam-nq-evidence-specific-native-basis-v1"
ROLE_PIN = "0fdde284f9b7e8286b1ca9dfbbc7cb0e8362d8b544574fd3bc8306e10792be46"
MATERIAL_PIN = "5c024611f5c169157d93b3b5ea0fbc522e95d1c585a2a3b2d770e77d1e6c1d90"

def stock_replay(rows, archived, adapter, score):
    stock = deepcopy(archived.up).cuda().requires_grad_(False)
    with torch.no_grad():
        for band in ("2k-4k", "4k-8k"):
            row = next(row for row in rows if row["width_band"] == band)
            prompts, targets = case_tensors(row)
            standard = score(prompts["I"], targets, adapter)
            active, adapter.up = adapter.up, stock
            try:
                unchanged = score(prompts["I"], targets, adapter)
            finally:
                adapter.up = active
            require(native_stage.same_words(standard, unchanged),
                    "zero correction does not replay the exact native readout")


def capture(rows, archived, score, route):
    parent, _ = _parent_basis(archived.up.weight.bfloat16().double())
    groups, present, removed = [], [], []
    position_counts = dict.fromkeys(VIEWS, 0)
    with fixed_route_write(archived, parent, route) as adapter:
        adapter.cuda().requires_grad_(False)
        stock_replay(rows, archived, adapter, score)
        immutable = native_stage.module_version(adapter)
        for row in rows:
            prompts, targets = case_tensors(row)
            columns = {}
            expected_positions = row["prompt_width"] + len(row["target"]) - 1
            for view in VIEWS:
                gradient = capture_write_derivative(
                    adapter.up, lambda: score(prompts[view], targets, adapter),
                    lambda logits: mean_token_nll(logits, targets),
                )
                require(gradient.positions.numel() == expected_positions, "native causal row count changed")
                position_counts[view] += expected_positions
                columns[view] = native_weight_covector(gradient.features, gradient.covectors)
            present.append((columns["I"] + columns["S"]) / 2.)
            removed.append(columns["R"])
            groups.append(row["width_band"])
        require(native_stage.module_version(adapter) == immutable,
                "one of the frozen adapter operands changed during derivative measurement")
    return torch.stack(present), torch.stack(removed), parent, groups, position_counts


def run(args):
    native_stage.verify_imports()
    native = native_stage.native_helper(args.native_helper)
    native_stage.pinned(args.protocol, args.protocol_sha256)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and native.native_precision(torch) == native.REFERENCE_PRECISION,
            "the exact registered single-RTX native runtime is required")
    data = json.loads(read_private(args.materialization, MATERIAL_PIN), object_pairs_hook=unique_fields)
    basis = json.loads(read_private(args.role_file, ROLE_PIN), object_pairs_hook=unique_fields)
    admit_materialization(data, basis, "basis", ROLE_PIN)
    rows = rows_for_role(basis, "basis", native.USER_HEADER[0], 128256)
    model = native.load_reader(native.admit_model(args.model_root))
    archived, checkpoint = load_parent(args, native)
    model_stamp = native_stage.module_version(model)
    score = scoring_function(model, model.model.layers[native_stage.BLOCK - 1],
                             lambda: torch.autocast("cuda", dtype=torch.bfloat16))
    job = os.environ.get("SLURM_JOB_ID", "")
    parent_stat = args.out.parent.lstat()
    require(JOB.fullmatch(job) and stat.S_ISDIR(parent_stat.st_mode) and parent_stat.st_uid == os.geteuid()
            and not (parent_stat.st_mode & 0o077) and not os.path.lexists(args.out),
            "expected an exact fresh owner-private result directory")
    args.out.mkdir(mode=0o700)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        present, removed, parent, bands, positions = capture(rows, archived, score, args.route)
    require(native_stage.module_version(model) == model_stamp and all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "frozen model changed during the authorized basis measurement")
    seed = int.from_bytes(sha256(f"kam:nq:evidence-specific-sham:v1:{args.seed}".encode()).digest()[:7], "big")
    provenance = {"study": STUDY, "job_id": job, "seed": args.seed, "route": args.route,
                  "archive_checkpoint_sha256": checkpoint, "basis_role_sha256": ROLE_PIN,
                  "materialization_sha256": MATERIAL_PIN, "protocol_sha256": args.protocol_sha256,
                  "native_precision": native.REFERENCE_PRECISION, "position_counts": positions,
                  "basis_articles": len(rows), "zero_state_replayed_both_widths": True,
                  "archived_backbone_unchanged": True, "development_or_held_opened": False,
                  "removed_covectors_or_case_rows_exported": False}
    try:
        result = build_directions(present, removed, parent, bands, seed=seed)
    except ValueError as issue:
        result_safe = provenance | {"geometry_passed": False, "reason": str(issue)}
    else:
        tape = write_tensors(args.out / "unit-directions.private.pt",
                             {name: getattr(result, name) for name in ("full", "protected", "sham")})
        result_safe = provenance | {"geometry_passed": True, "direction_tape_sha256": tape,
                                    "geometry": result.summary}
    pin = native_stage.write_once(args.out / "execution.safe.json", result_safe)
    print(pin, "execution.safe.json")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("materialization", "role-file", "native-helper", "model-root", "fit-work", "fit-authority",
                 "protocol", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--route", choices=ROUTES, required=True)
    cli.add_argument("--protocol-sha256", required=True)
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args)


if __name__ == "__main__":
    main()
