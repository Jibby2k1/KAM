"""Authenticate the E389 and E002 checkpoints and compare their adapter bytes on CPU."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import torch


SEEDS = (731201, 731211, 731221)
ARMS = ("kam", "dot")
ARCHIVE = "results/general_benchmarks_evidence_loss/ld-llama-trajectories-outcomes.json.gz"
ARCHIVE_SHA256 = "43c5848fce17151d4a52c7f0ff371fbd48362c2ce8ae18d1075d2aebc532154d"
QUALIFICATION = "scripts/replay_inputs/timedial_matched/qualification-v1.safe.json"
QUALIFICATION_SHA256 = "9c7a342f61cefbc557d861fc6cd85373e3745a2b456051ac41ac0b450ef88e5f"


def file_digest(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path, expected):
    obtained = file_digest(path)
    if obtained != expected:
        raise ValueError(f"Checkpoint or authority hash differs for {path.name}")
    return obtained


def read_authorities(archive, qualification):
    check_file(archive, ARCHIVE_SHA256)
    check_file(qualification, QUALIFICATION_SHA256)
    with gzip.open(archive, "rt") as handle:
        records = {key: json.loads(value) for key, value in json.load(handle).items()}
    readers = json.loads(qualification.read_text())["readers"]
    expected = {f"{seed}-lower_lr_kl05-{arm}" for seed in SEEDS for arm in ARMS}
    originals = {row["model_key"]: row["adapter_sha256"] for row in readers if row["adapter_sha256"]}
    if len(readers) != 7 or set(originals) != expected:
        raise ValueError("The pinned E389 reader roster differs")
    return records, originals


def compare_adapters(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict) or set(before) != set(after) or not before:
        raise ValueError("Checkpoint adapter tensor names differ")
    digests = sha256(), sha256()
    mismatches = []
    for key in sorted(before):
        left, right = before[key], after[key]
        if (not torch.is_tensor(left) or not torch.is_tensor(right) or left.shape != right.shape
                or left.dtype != right.dtype or left.device.type != "cpu" or right.device.type != "cpu"):
            raise ValueError(f"Adapter tensor schema differs for {key}")
        header = json.dumps((key, list(left.shape), str(left.dtype)), separators=(",", ":")).encode() + b"\0"
        raw = tuple(t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() for t in (left, right))
        for digest, data in zip(digests, raw, strict=True):
            digest.update(header)
            digest.update(data)
        if raw[0] != raw[1]:
            mismatches.append(key)
    original_hash, trajectory_hash = (digest.hexdigest() for digest in digests)
    return {"tensor_count": len(before), "mismatched_tensor_names": mismatches,
            "original_tensor_sha256": original_hash, "trajectory_tensor_sha256": trajectory_hash,
            "exact_tensor_parity": not mismatches}


def audit(original, trajectory, archive, qualification):
    records, originals = read_authorities(archive, qualification)
    manifest = records["llama-trajectory-manifest"]
    if manifest["ages"][-1] != 256:
        raise ValueError("E002 archive has an unexpected terminal age")
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            tag = f"{seed}-{arm}"
            registered = f"{seed}-lower_lr_kl05-{arm}"
            lock = manifest["locked_originals"][tag]
            record = records[f"llama-trajectory-{tag}"]
            if (originals[registered] != lock["untouched_checkpoint"]
                    or (record["seed"], record["arm"]) != (seed, arm)):
                raise ValueError(f"E389 and E002 authority mismatch for {tag}")
            old_path = original / f"adapter-{registered}.pt"
            old_receipt = original / f"train-{registered}.json"
            new_path = trajectory / tag / "snapshots/256.pt"
            old_pin = check_file(old_path, lock["untouched_checkpoint"])
            check_file(old_receipt, lock["original_sha256"])
            new_pin = check_file(new_path, record["observation"]["points"]["256"]["snapshot_sha256"])
            old = torch.load(old_path, map_location="cpu", weights_only=True)
            new = torch.load(new_path, map_location="cpu", weights_only=True)
            if (new["step"] != 256 or (old["identity"]["seed"], old["identity"]["arm"],
                                       old["identity"]["recipe"]) != (seed, arm, "lower_lr_kl05")
                    or any(old["identity"][key] != value or record["fit"][key] != value
                           for key, value in lock["exposure"].items())):
                raise ValueError(f"The archived checkpoints have unexpected training identity for {tag}")
            rows.append({"seed": seed, "arm": arm, "e389_checkpoint_sha256": old_pin,
                         "e002_age256_snapshot_sha256": new_pin,
                         **compare_adapters(old["adapter"], new["adapter"])})
    return {"study": "kam-timedial-native-trajectory-terminal-parity-v1", "terminal_age": 256,
            "reference_archive_sha256": ARCHIVE_SHA256, "e389_qualification_sha256": QUALIFICATION_SHA256,
            "all_exact_tensor_parity": all(row["exact_tensor_parity"] for row in rows), "models": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[4]
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=repo / ARCHIVE)
    parser.add_argument("--qualification", type=Path, default=repo / QUALIFICATION)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = audit(args.original, args.trajectory, args.archive, args.qualification)
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return 0 if result["all_exact_tensor_parity"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
