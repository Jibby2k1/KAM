#!/usr/bin/env python3
"""Verify and unpack the frozen generated Fisher study archive."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "scripts/replay_inputs/generated_fisher/archive-lock.json"
LOCK_SHA256 = "1028b1cb63b557c73a9780f28f52a734e0e318c53d14c06fe7f3a490df7e6043"


def digest(data):
    return sha256(data).hexdigest()


def archive_files():
    raw = LOCK.read_bytes()
    assert digest(raw) == LOCK_SHA256
    lock = json.loads(raw)
    assert lock["protocol"] == "kam-generated-fisher-public-archive-v1" and len(lock["files"]) == 17
    files = {}
    for item in lock["files"]:
        path, target = (Path(item[name]) for name in ("file", "replay"))
        assert not path.is_absolute() and ".." not in path.parts
        assert not target.is_absolute() and ".." not in target.parts and item["replay"] not in files
        data = (REPO / path).read_bytes()
        assert digest(data) == item["public_sha256"]
        if item["encoding"] == "gzip":
            data = gzip.decompress(data)
        else:
            assert item["encoding"] == "identity"
        assert digest(data) == item["payload_sha256"]
        files[item["replay"]] = data
    return files


def write_to(root, files):
    for destination, data in files.items():
        path = root / destination
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(data)


def verify_fixed(files):
    plan, before, after, failure, result = [json.loads(files[name]) for name in (
        "fixed/protocol.json", "fixed/run-v1/manifest.json", "fixed/run-v2/manifest.json",
        "fixed/run-v1/failure.json", "fixed/run-v2/summary.json",
    )]
    assert before["protocol"] == after["protocol"] == result["protocol"] == plan["protocol"]
    assert before["plan_sha256"] == after["plan_sha256"] == digest(files["fixed/protocol.json"])
    assert before["input_hashes"] == after["input_hashes"] and len(after["input_hashes"]) == 27
    assert before["runner_sha256"] == failure["runner_sha256"] == digest(files["fixed/run-v1/benchmark-failed-source.py"])
    assert after["runner_sha256"] == digest(files["fixed/benchmark.py"])
    assert failure["manifest_sha256"] == digest(files["fixed/run-v1/manifest.json"]) and failure["result_bytes"] == 0
    assert result["manifest_sha256"] == digest(files["fixed/run-v2/manifest.json"])
    assert set(result["results"]) == set(after["input_hashes"])
    fixed = plan["arms"][-1]
    all_numeric, practical_gate = [], []
    for key,row in result["results"].items():
        numerical = row["numerical"]
        assert Counter(map(tuple,row["paired_block_order"])) == Counter(list(permutations(plan["arms"])) * 2)
        assert max(numerical["operator_errors"].values()) <= plan["accuracy"]["operator_rel_error_max"]
        if "-clear-" not in key:
            assert not numerical["registered_gap_resolved"]
            continue
        accuracy = numerical["subspace_checks"][fixed][str(plan["subspace_rank"])]
        numeric_pass = (accuracy["ld08_overlap"] >= plan["accuracy"]["overlap_min_clear"] and
                        accuracy["normalized_invariance_residual"] <= plan["accuracy"]["invariance_residual_max_clear"])
        assert numerical["clear_numeric_fidelity"] == numeric_pass
        all_numeric.append(numeric_pass)
        if key.startswith("256-clear-"):
            timing, memory = [], []
            for arm in plan["arms"][:-1]:
                wall = row["wall_samples_us"]
                saving = [a-b for a,b in zip(wall[arm], wall[fixed], strict=True)]
                effect = median(saving)
                mad = median(abs(sample-effect) for sample in saving)
                timing.append(effect > 2*mad and sum(value > 0 for value in saving) >= 9 and effect / median(wall[arm]) >= .10)
                allocated = row["tracked_peak_bytes"]
                memory.append(median(allocated[fixed]["samples"]) <= median(allocated[arm]["samples"]))
            would_pass = numeric_pass and all(timing) and all(memory)
            assert row["clear_w256_practical_pass"] == would_pass
            practical_gate.append(would_pass)
    assert len(all_numeric) == 9 and len(practical_gate) == 3
    assert result["all_clear_numeric_fidelity"] == all(all_numeric) is False
    assert result["clear_w256_practical_gate"] == all(practical_gate) is False


def verify_adaptive(directory):
    package = directory / "adaptive"
    with tempfile.TemporaryDirectory(prefix="kam-fisher-archive-audit-") as audit:
        output = Path(audit) / "verification.json"
        subprocess.run([sys.executable, "-B", str(package / "verify.py"), str(package / "run"), "--output", str(output)], check=True)
        assert output.read_bytes() == (package / "run/verification.json").read_bytes()
    proof = package / "SpectralGapResidual.lean"
    lean_audit = (package / "lean-audit.txt").read_text()
    assert digest(proof.read_bytes()) in lean_audit and "sorryAx" not in lean_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "prepare"))
    parser.add_argument("--work", type=Path, help="fresh destination for prepare")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 10):
        parser.error("verification requires active assertions and Python 3.10 or later")
    if args.action == "prepare" and args.work is None:
        parser.error("prepare requires --work")
    files = archive_files()
    verify_fixed(files)
    if args.action == "verify":
        with tempfile.TemporaryDirectory(prefix="kam-fisher-archive-") as root:
            scratch = Path(root)
            write_to(scratch, files)
            verify_adaptive(scratch)
    else:
        root = args.work.resolve()
        root.mkdir(parents=True, exist_ok=False)
        write_to(root, files)
        verify_adaptive(root)
        print(f"Restored exact replay sources and receipts at {root}.")
    print("Verified both generated studies and the original serialization failure. No timing ran.")


if __name__ == "__main__":
    main()
