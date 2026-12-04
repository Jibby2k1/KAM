"""Bind every completed native learning state before the developmental role is scored."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess

from native_learning import AGES, BASES, HEX, JOB, ROUTES, SEEDS
from native_learning import STUDY as FIT_STUDY, read_private, require, unique_fields
from native_rank_commission import pinned, write_once


STUDY = "kam-nq-native-learning-development-seal-v1"


def completed_jobs(output, jobs):
    records = {}
    for line in output.splitlines():
        if not line:
            continue
        job, state, status, allocation, partition, requested = line.split("|")
        if job not in jobs:
            continue
        require(job not in records and state == "COMPLETED" and status == "0:0" and partition == "hpg-rtx6000"
                and allocation in ("joel.harley", "uf-dsi") and "gres/gpu=1" in requested.split(","),
                "development stage needs complete non-Bala native job receipts")
        records[job] = allocation
    require(set(records) == set(jobs), "scheduler accounting did not confirm all native bases and fits")
    return records


def slot_paths(root, pairs, fits):
    require(type(pairs) is dict and type(fits) is dict, "expected the complete declared registry")
    pair_names = {f"{seed}-{route}" for seed in SEEDS for route in ROUTES}
    fit_names = {f"{seed}-{route}-{basis}" for seed in SEEDS for route in ROUTES for basis in BASES}
    require(set(pairs) == pair_names and set(fits) == fit_names, "complete basis and trajectory slots are required")
    jobs, paths = set(), {}
    for kind, rows in (("basis", pairs), ("fit", fits)):
        for name, item in rows.items():
            require(type(item) is dict and set(item) == {"job_id", "execution_sha256"}
                    and type(item["job_id"]) is str and JOB.fullmatch(item["job_id"])
                    and type(item["execution_sha256"]) is str and HEX.fullmatch(item["execution_sha256"])
                    and item["job_id"] not in jobs,
                    "every sealed slot requires its own independently confirmed native job")
            jobs.add(item["job_id"])
            paths[kind, name] = root / f"{kind}-{name}-{item['job_id']}" / "execution.safe.json"
    return paths, jobs


def read_receipt(path, record, phase, seed, route, materialization_sha, role_sha, training_sha):
    row = json.loads(read_private(path, record["execution_sha256"]), object_pairs_hook=unique_fields)
    require(row["study"] == FIT_STUDY and row["phase"] == phase
            and row["job_id"] == record["job_id"] and row["seed"] == seed and row["route"] == route
            and row["protocol_sha256"] == training_sha and row["materialization_sha256"] == materialization_sha
            and row["role_sha256"] == role_sha and row["development_scores_opened"] is False
            and row["held_scores_opened"] is False and row["native_base_frozen"] is True,
            "native worker lineage does not match the sealed training condition")
    return row


def seal(registry, material, *, root, registry_sha, materialization_sha, training_sha, development_sha, accounted):
    require(registry["study"] == "kam-nq-native-learning-jobs-v1"
            and registry["materialization_sha256"] == materialization_sha
            and registry["training_protocol_sha256"] == training_sha
            and material["study"] == "kam-nq-write-learning-role-materialization-v1"
            and material["model_run"] is False and material["predecessor_source_or_membership_opened"] is False
            and material["development_targets_owner_only"] is True and material["technical_violations"] == 0,
            "cannot seal these jobs against a different source or training prospect")
    expected_keys = {"study", "materialization_sha256", "training_protocol_sha256", "basis", "fits"}
    require(set(registry) == expected_keys, "unexpected information in the native training job registry")
    files, jobs = slot_paths(root, registry["basis"], registry["fits"])
    require(set(accounted) == jobs, "some planned native training slots did not complete")
    role_pins = material["artifact_sha256"]
    output = {}
    for seed in SEEDS:
        for route in ROUTES:
            key = f"{seed}-{route}"
            source = registry["basis"][key]
            path = files["basis", key]
            basis = read_receipt(path, source, "basis", seed, route, materialization_sha,
                                 role_pins["basis/tokens.private.json"], training_sha)
            require(basis["basis_passed"] is True and basis["examples"] == 16,
                    "an unresolved native basis closes developmental scoring")
            read_private(path.with_name("bases.private.pt"), basis["basis_tape_sha256"])
            trajectories = {}
            for candidate in BASES:
                fitkey = f"{key}-{candidate}"
                receipt = registry["fits"][fitkey]
                fit_path = files["fit", fitkey]
                fit = read_receipt(fit_path, receipt, "fit", seed, route, materialization_sha,
                                   role_pins["optimizer/tokens.private.json"], training_sha)
                require(fit["candidate"] == candidate and fit["examples"] == 32 and fit["checkpoints"] == list(AGES)
                        and fit["checkpoint_sha256"] == basis["checkpoint_sha256"]
                        and fit["basis_receipt_sha256"] == source["execution_sha256"]
                        and fit["native_precision"] == basis["native_precision"]
                        and fit["exact_initial_stock_replayed_in_both_width_bands"] is True,
                        "fit did not preserve its common initialization and exact basis")
                read_private(fit_path.with_name("coefficients.private.pt"), fit["checkpoint_tape_sha256"])
                read_private(fit_path.with_name("training_trace.private.json"), fit["private_fit_trace_sha256"])
                trajectories[candidate] = receipt | {"checkpoint_tape_sha256": fit["checkpoint_tape_sha256"]}
            output[key] = {"basis": source | {"basis_tape_sha256": basis["basis_tape_sha256"]}, "fits": trajectories,
                           "archived_parent_sha256": basis["checkpoint_sha256"]}
    return {"study": STUDY, "training_job_registry_sha256": registry_sha, "materialization_sha256": materialization_sha,
            "training_protocol_sha256": training_sha, "development_protocol_sha256": development_sha,
            "development_wire_sha256": role_pins["development/worker/tokens.private.json"],
            "development_orientation_sha256": role_pins["development/owner/orientation.private.json"],
            "groups": output, "development_articles": 16, "development_orientation_opened": False,
            "independent_holdout_opened": False, "model_run": False}


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("registry", "materialization", "training-protocol", "development-protocol", "fit-root", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registry-sha256", "materialization-sha256", "training-sha256", "development-sha256"):
        cli.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    require(os.environ.get("SLURM_JOB_PARTITION") == "hpg-default" and not os.environ.get("SLURM_JOB_GPUS")
            and JOB.fullmatch(os.environ.get("SLURM_JOB_ID", "")),
            "independent fit seal must run in the registered CPU phase")
    registry = json.loads(read_private(args.registry, args.registry_sha256), object_pairs_hook=unique_fields)
    material = json.loads(read_private(args.materialization, args.materialization_sha256), object_pairs_hook=unique_fields)
    pinned(args.training_protocol, args.training_sha256)
    pinned(args.development_protocol, args.development_sha256)
    _, jobs = slot_paths(args.fit_root, registry["basis"], registry["fits"])
    raw = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(sorted(jobs)), "-o",
                          "JobIDRaw,State,ExitCode,Account,Partition,AllocTRES"], check=True,
                         capture_output=True, text=True).stdout
    value = seal(registry, material, root=args.fit_root, registry_sha=args.registry_sha256,
                 materialization_sha=args.materialization_sha256, training_sha=args.training_sha256,
                 development_sha=args.development_sha256, accounted=completed_jobs(raw, jobs))
    value["seal_job"] = os.environ["SLURM_JOB_ID"]
    print(write_once(args.out, value), args.out.name)


if __name__ == "__main__":
    main()
