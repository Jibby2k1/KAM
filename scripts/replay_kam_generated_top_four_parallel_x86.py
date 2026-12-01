#!/usr/bin/env python3
"""Verify the four-arm CPU replay or reconstruct the frozen HiPerGator source stage."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

from replay_kam_generated_top_four_oracle_x86 import checked, source_files as reference_files

REPO = Path(__file__).resolve().parents[1]
SOURCES = REPO / "scripts/replay_inputs/generated_top_four_parallel_x86"
RESULTS = REPO / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-generated-top-four-parallel-x86"
JOB = "53644359"
DIGESTS = {
    "arm-smoke.json": "15aeca2b6674cdf62ca6fb90d1e2dc4e6ca027592e3867bae2bb18676557fd62",
    "manifest.json": "92f21dffe3b8b895b6751ad4e123c37640301b63519db9ae981b8a501a987045",
    "provenance.json": "c65454efb73b0e1d69ec223098bf7f77de77136415a0f67406e9de543337fcb1",
    "scheduling.txt": "98955714d1e2d19c2d3b30720efd8f4ace4ceb4fd531299839e54717f07adc31",
    "smoke.json": "d20855a12ac16eae630a62d8b8a7cc23d06bb6fdcb312f1e00cda40ecfcd495f",
    "summary.json": "497f340e45ea554ddb8cdcdd3dff50f5d6d907df6fba3495de668e027c441acf",
    "verification.json": "8bd9050e389adad4647ae17a2622102c3048ebdd3b4c38262397a7ee9d8f28c2",
}


def evidence():
    out = {}
    for name, digest in DIGESTS.items():
        path = RESULTS / f"{PREFIX}-{name}"
        checked(path.read_bytes(), digest, path.name)
        out[name] = path
    return out


def source_stage(repo, evidence_paths):
    lock_path = evidence_paths["manifest.json"]
    lock_bytes = lock_path.read_bytes()
    lock = json.loads(lock_bytes)
    old_manifest = RESULTS / "ld-generated-top-four-oracle-x86-manifest.json"
    old_bytes = checked(old_manifest.read_bytes(), lock["original_reference_sha256"], old_manifest.name)
    reference = reference_files(repo, old_bytes)
    list_path = SOURCES / "launch-sources.sha256"
    list_bytes = checked(list_path.read_bytes(), lock["launch_sources_sha256"], list_path.name)
    stage = {"manifest.json": lock_bytes, "launch-sources.sha256": list_bytes,
             **{f"reference/{p}": value for p, value in reference.items()}}
    seen = set()
    for line in list_bytes.decode().splitlines():
        signature, name = line.split("  ", 1)
        path = Path(name)
        if name in seen or path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"Invalid launch source path {name}")
        content = stage[name] if name in stage else (SOURCES / name).read_bytes()
        stage[name] = checked(content, signature, name)
        seen.add(name)
    proposal = SOURCES / "candidate/proposed-timing-manifest.json"
    checked(proposal.read_bytes(), lock["proposal_sha256"], proposal.name)
    return stage, proposal


def verification(paths, proposal):
    provenance = json.loads(paths["provenance.json"].read_bytes())
    assert provenance["raw_sha256"] == {k: v for k,v in DIGESTS.items() if k != "provenance.json"}
    lock = json.loads(paths["manifest.json"].read_bytes())
    smoke = json.loads(paths["smoke.json"].read_bytes())
    local = json.loads(paths["arm-smoke.json"].read_bytes())
    assert smoke["manifest_sha256"] == DIGESTS["manifest.json"] and smoke["runtime"] == lock["runtime"]
    assert all(v for k,v in smoke["placement"]["checks"].items() if k != "registered_amd_model")
    assert smoke["direct_fixture"]["direct_case_count"] == local["direct"]["direct_case_count"] == 41
    assert smoke["worker_fixtures"]["floating_environment_switch_fixture"] == "passed"
    assert local["worker_fixtures"]["floating_environment_switch_fixture"] == "passed"
    x86_fit, arm_fit = smoke["local_fit_fixture"], local["matched_training"]
    pin = provenance["generated_smoke"]
    for fit in (x86_fit, arm_fit):
        assert fit["seed"] == pin["seed"] and fit["generated_bytes_sha256"] == pin["generated_bytes_sha256"]
        assert fit["model_and_full_adam_state_exact_after_each_update"]
        assert fit["same_slot_routes_scores_weights_logits_losses_and_gradients_exact"]
    assert x86_fit["updates"] == pin["hpg_updates"] == lock["x86_smoke_updates"]
    assert arm_fit["updates"] == pin["local_arm_updates"] == 76
    prerecord = provenance["prerecorded_index_control"]
    inputs = json.loads(proposal.read_bytes())
    assert prerecord["arm"] == "known_indices" and prerecord["arm"] in inputs["arms"]
    assert prerecord["ordered_top_four_ids_shape_per_seed"] == [
        inputs["warmup_steps"] + inputs["timed_steps"], prerecord["routed_tokens_per_update"], 4]
    assert prerecord["routed_tokens_per_update"] == 8 * 128
    assert prerecord["score_shape_per_update"] == [prerecord["routed_tokens_per_update"], 64]
    assert prerecord["index_dtype"] == "int64" and prerecord["raw_ids_shipped"] is False

    verifier = SOURCES / "verify_summary.py"
    checked(verifier.read_bytes(), provenance["source_provenance"]["independent_verifier_sha256"], verifier.name)
    spec = importlib.util.spec_from_file_location("verify_parallel_cpu", verifier)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    reproduced = audit.verify(paths["summary.json"], paths["scheduling.txt"], paths["manifest.json"], proposal, JOB)
    encoded = (json.dumps(reproduced, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    if encoded != paths["verification.json"].read_bytes():
        raise SystemExit("Recomputed comparisons differ from the archived verification")
    return reproduced, prerecord["ordered_top_four_ids_shape_per_seed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "prepare"))
    parser.add_argument("--work", type=Path, help="fresh directory for the reconstructed source stage")
    parser.add_argument("--code-root", type=Path, default=REPO, help="Git checkout containing the locked reference revision")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3,10):
        parser.error("Use Python 3.10 or later with assertions enabled")
    if args.action == "prepare" and args.work is None:
        parser.error("prepare requires --work")
    paths = evidence()
    files, proposal = source_stage(args.code_root, paths)
    audit, index_shape = verification(paths, proposal)
    exact = audit["checks"]
    print(f"Verified {len(files)} source-stage files and {exact['audited_comparisons']} stepwise "
          f"comparisons for Slurm job {JOB}.")
    print(f"Prerecorded ordered int64 indices per seed {index_shape}. "
          f"All-seed speed gate {audit['all_seed_registered_speed_gate']}.")
    if args.action == "prepare":
        output = args.work.resolve()
        output.mkdir(parents=True, exist_ok=False)
        (output / "logs").mkdir()
        for name, data in files.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Reconstructed the frozen HPG source stage at {output}.")


if __name__ == "__main__":
    main()
