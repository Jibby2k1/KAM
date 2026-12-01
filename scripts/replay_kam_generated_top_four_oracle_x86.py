#!/usr/bin/env python3
"""Verify the archived x86 oracle result or reconstruct its exact HPG source stage."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


REPO = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO / "scripts/replay_inputs/generated_top_four_oracle_x86"
RESULT_DIR = REPO / "results/general_benchmarks_evidence_loss"
PREFIX = "ld-generated-top-four-oracle-x86"
RECEIPT_DIGESTS = {
    "manifest.json": "93b8be548bdd647c6a78d3840b1b9214b0e1681a1ea23e83197b6f778393ff15",
    "placement-failure.json": "58b9d7653cec7e8924680b1e773491faa1a6e1a64c5f1948541967d8b5b3fcc4",
    "scheduling.txt": "8f4f45176bcff65e308ccfd156655aa548b17647f6989390fb8038758b5ace44",
    "smoke.json": "ae9735a89164a556e4625db694017d200b06f9e4053ba141a019c80f8fb81c11",
    "summary.json": "2fd2dfee8181399cd5d89711587e7674f71b01e2b095048f75ab9678a33ee307",
    "verification.json": "419eb2da6e598d2a067ce81b1571b6f9b1dd1fc981dc20065226d40223af4cbf",
}
AUDITOR_DIGEST = "3ef52b0a84da49d4a81011450042e17b25199cd27a3d5905b30eb68596fb6b21"


def checked(data, digest, filename):
    if sha256(data).hexdigest() != digest:
        raise SystemExit(f"SHA-256 mismatch for {filename}")
    return data


def load_receipts():
    receipts = {}
    for name, digest in RECEIPT_DIGESTS.items():
        path = RESULT_DIR / f"{PREFIX}-{name}"
        receipts[name] = checked(path.read_bytes(), digest, path.name)
    return receipts


def source_files(repo, manifest_bytes):
    manifest = json.loads(manifest_bytes)
    source_lock = checked((SOURCE_DIR / "sources.sha256").read_bytes(), manifest["source_lock_sha256"], "sources.sha256")
    revision = manifest["source_repository_commit"]
    archive = subprocess.run([
        "git", "-C", str(repo), "archive", revision, "kam", "scripts/kam_native_support_study.py",
        "scripts/kam_native_support_fixture.py", "scripts/profile_kam_small_top_four.py", "scripts/kam_guarded_top_four.cpp",
        "scripts/replay_inputs/generated_top_four_oracle/oracle_fit_replay.py",
    ], stdout=subprocess.PIPE, check=True).stdout
    files = {"manifest.json": manifest_bytes, "sources.sha256": source_lock}
    with tarfile.open(fileobj=BytesIO(archive)) as pinned:
        for line in source_lock.decode().splitlines():
            digest, name = line.split("  ", 1)
            if name in files or Path(name).is_absolute() or ".." in Path(name).parts:
                raise SystemExit(f"Invalid path in source lock: {name}")
            if name.startswith("source/"):
                with pinned.extractfile(name.removeprefix("source/")) as original:
                    data = original.read()
            else:
                data = (SOURCE_DIR / name).read_bytes()
            files[name] = checked(data, digest, name)
    return files


def verify_results(receipts):
    failure = json.loads(receipts["placement-failure.json"])
    smoke = json.loads(receipts["smoke.json"])
    assert failure["manifest_sha256"] == smoke["manifest_sha256"] == RECEIPT_DIGESTS["manifest.json"]
    assert failure["cpu_topology"][0]["numa"] != failure["cpu_topology"][1]["numa"]
    attempts = {
        row.split(b"|", 1)[0].decode(): row for row in receipts["scheduling.txt"].splitlines(keepends=True)
    }
    failed, completed = failure["job_id"], failure["retry_job_id"]
    assert set(attempts) == {failed, completed}
    first = attempts[failed].decode().strip().split("|")
    assert first[:6] == [failed, failure["account"], failure["partition"], "FAILED", failure["exit_code"], failure["elapsed"]]
    assert first[6] == "billing=2,cpu=2,mem=3G,node=1" and first[7] == failure["node"]
    auditor = SOURCE_DIR / "verify_receipt.py"
    checked(auditor.read_bytes(), AUDITOR_DIGEST, auditor.name)
    with tempfile.TemporaryDirectory(prefix="kam-oracle-x86-audit-") as tmp:
        root = Path(tmp)
        (root / "manifest.json").write_bytes(receipts["manifest.json"])
        (root / "summary.json").write_bytes(receipts["summary.json"])
        (root / "sacct.txt").write_bytes(attempts[completed])
        verified = subprocess.run([
            sys.executable, "-B", str(auditor), completed, str(root / "manifest.json"), str(root),
        ], stdout=subprocess.PIPE, check=True).stdout
    if verified != receipts["verification.json"]:
        raise SystemExit("Independent verification differs from the archived receipt")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Preparation copies only verified source and locks. The preserved launcher targets the original HPG Python environment.",
    )
    parser.add_argument("action", choices=("verify", "prepare"))
    parser.add_argument("--work", type=Path, help="fresh directory for a reconstructed HPG source stage")
    parser.add_argument("--code-root", type=Path, default=REPO, help="Git checkout containing the locked source revision")
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires Python assertions to be enabled")
    if args.action == "prepare" and args.work is None:
        parser.error("prepare requires --work")
    receipts = load_receipts()
    files = source_files(args.code_root, receipts["manifest.json"])
    verify_results(receipts)
    print(f"Verified {len(files) - 2} HPG source files, both scheduler attempts, and the independent result audit.")
    if args.action == "prepare":
        work = args.work.resolve()
        work.mkdir(parents=True, exist_ok=False)
        (work / "logs").mkdir()
        for name, data in files.items():
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Reconstructed the exact HPG stage at {work}. No timing ran.")


if __name__ == "__main__":
    main()
