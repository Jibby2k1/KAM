"""Build a sealed E419 role from one authenticated training blind wire."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import stat
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage-v2"))
from project_tokens import SOURCE_LOCK, digest, initialize_tokenizer, project, require

TRAIN_SOURCE = "570a1776d484138ecbe15f2635eadc11184f254a106931eefac8f1269767b4c3"
POLICY = "38a2b7cca1ca32fe3c9dbdf99386205ad00480fec3c4d590667f8412c7ca05c4"
COUNTS = {"fit": 3021, "tuning": 449}


def main(args):
    receipt = args.projection / "source.safe.json"
    require(digest(receipt) == TRAIN_SOURCE, "training projection commitment differs")
    state = json.loads(receipt.read_bytes())
    require(state["status"] == "train_roles_verified_after_whole_component_quarantine"
            and state["census"]["native_dev_rows_unmodified"] == 883
            and state["census"]["role_counts"][args.role]["questions"] == COUNTS[args.role],
            "frozen training role ledger differs")
    name = f"{args.role}-blind-wire.jsonl"
    blind = args.projection / "owner-private" / name
    info = blind.stat(follow_symlinks=False)
    require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
            and info.st_uid == os.getuid() and digest(blind) == state["artifacts"][name],
            "owner blind wire differs")
    with blind.open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    candidates = sum(len(row["candidates"]) for row in rows)
    tokenizer = initialize_tokenizer(args.tokenizer)
    arrays, note = project(rows, tokenizer, expected_rows=COUNTS[args.role],
                           expected_candidates=candidates)
    require(digest(blind) == state["artifacts"][name], "blind wire changed during projection")
    args.output.mkdir(mode=0o700)
    data = args.output / "tokens.private.npz"
    with os.fdopen(os.open(data, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
        np.savez_compressed(stream, **arrays)
    emitted = {
        "study": "kam-finqa-frozen-e5-train-input-e419-v1",
        "role": args.role,
        "source_safe_sha256": TRAIN_SOURCE,
        "blind_input_sha256": state["artifacts"][name],
        "tokenizer_sha256": SOURCE_LOCK["files"]["tokenizer.json"],
        "encoder_revision": SOURCE_LOCK["revision"],
        "tokens_sha256": digest(data),
        "long_input_policy_sha256": POLICY,
        **note,
    }
    safe = args.output / "token-receipt.safe.json"
    safe.write_text(json.dumps(emitted, sort_keys=True, separators=(",", ":")) + "\n")
    print(digest(safe))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("projection", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--role", choices=sorted(COUNTS), required=True)
    main(parser.parse_args())
