"""Fail closed if the count-only package differs from its sealed source and reader scope."""

from hashlib import sha256
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
EXPECTED_RECEIPT = "d720686e57784fde711a107b11caffc8c116c0a53eec0ba31d9d275efe91976f"
EXPECTED_LOCK = "36f6c246c10e37f906cbf0589591fde636c5557dc8cb8ae159ec1ea769388e51"
SYSTEM_FILES = {"README.md", "PROTOCOL.md", "execution-lock.json", "reader-receipt.json",
                "materialize.py", "oracle.py", "verify_public.py"}


def check(predicate, message):
    if not predicate:
        raise ValueError(message)


def pin(path, expected):
    payload = path.read_bytes()
    check(sha256(payload).hexdigest() == expected, f"Pin mismatch for {path.name}")
    return payload


def main():
    check({p.name for p in HERE.iterdir()} == SYSTEM_FILES, "Unexpected public package member")
    receipt = json.loads(pin(HERE / "reader-receipt.json", EXPECTED_RECEIPT))
    locked = json.loads(pin(HERE / "execution-lock.json", EXPECTED_LOCK))
    check(locked["locked_before_natural_prompt_rendering"], "Reader source was not prelocked")
    check(set(locked["code_and_protocol_sha256"]) == {"PROTOCOL.md", "materialize.py", "oracle.py"},
          "Unexpected prelock scope")
    for name, digest in locked["code_and_protocol_sha256"].items():
        pin(HERE / name, digest)
    check(receipt["execution_lock_sha256"] == EXPECTED_LOCK, "Wrong receipt lock")
    check(receipt["no_model_run"] and receipt["independent_clock_oracle"] and
          not receipt["raw_prompt_or_truth_or_identifiers_exported"] and
          not receipt["model_training_admitted_from_this_source"], "Incorrect materialization status")
    check(set(receipt["counts"]) == {"development", "test"}, "Incorrect source phases")
    commitments = receipt["private_commitments"]
    check(set(commitments) == {f"{part}/{phase}.json" for phase in receipt["counts"]
                                for part in ("blind", "truth")}, "Unexpected private commitment names")
    for row in commitments.values():
        check(set(row) == {"sha256", "bytes"} and row["bytes"] > 0 and
              bool(re.fullmatch(r"[0-9a-f]{64}", row["sha256"])), "Expected only a byte length and SHA-256")
    for phase, n, n_blocks in (("development", 2, 2), ("test", 27, 8)):
        row = receipt["counts"][phase]
        check(row["pairs"] == n and row["source_storms"] == 2 * n and
              row["unique_archived_source_bodies"] == 4 * n, "Wrong independent source unit totals")
        check(row["rows"] == row["inference_visible_oracle_exact_rows"] == 32 * n and
              row["answer_slots"] == {"A": 16 * n, "B": 16 * n}, "Wrong mirror or oracle totals")
        check(len(row["blocks"]) == n_blocks and sum(row["blocks"].values()) == n,
              "Wrong fixed basin–year totals")
    print("Sealed NHC materialization, 928 oracle checks, and count-only public package verified.")


if __name__ == "__main__":
    main()
