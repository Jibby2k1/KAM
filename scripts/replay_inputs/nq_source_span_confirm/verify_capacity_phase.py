"""Authenticate the exact first-passing source result before using its owner seal."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


STUDY = "kam-nq-fresh-publisher-train-hf-parquet-source-v1"
HF_PROSPECT = "afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68"
HF_AUTHORITY = "e630a8196c6d72636eb5f47e19e38a6517e0e4ffbd9bf259779eb12ba2c2a739"
HISTORY = "15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b"
LADDER = (6, 12, 24)
HEX = re.compile(r"[0-9a-f]{64}")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify(source, prefix):
    require(source["study"] == STUDY and source["status"] == "provisional_capacity_pass"
            and source["protocol_sha256"] == HF_PROSPECT and source["metadata_sha256"] == HF_AUTHORITY
            and source["history_ledger_sha256"] == HISTORY and source["first_passing_prefix"] == prefix
            and source["registered_prefix_plan"] == list(LADDER)
            and source["worker_tokens_materialized"] is False and source["model_run"] is False
            and source["mechanism_or_score_used"] is False,
            "capacity outcome differs from the fixed source design")
    ladder = [step for step in LADDER if step <= prefix]
    receipts = source["prefixes"]
    require([item["prefix"] for item in receipts] == ladder
            and all(item["provisional_gate_passed"] is (index == len(ladder) - 1)
                    for index, item in enumerate(receipts)),
            "capacity did not stop at the first passing prefix")
    require(source["provisional_membership_sealed"] is False, "expected initial capacity only")


def verify_sealed(initial, issued):
    candidate = dict(issued)
    require(candidate.pop("provisional_membership_sealed") is True, "owner did not issue a membership seal")
    key = candidate.pop("membership_key_sha256")
    roles = candidate.pop("membership_files_sha256")
    require(HEX.fullmatch(key) is not None and set(roles) == {"engineering", "confirmation"}
            and all(HEX.fullmatch(pin) is not None for pin in roles.values())
            and len(set(roles.values())) == 2,
            "owner did not seal two distinct role files")
    candidate["provisional_membership_sealed"] = False
    require(candidate == initial, "owner seal did not reproduce the complete capacity outcome")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--capacity", type=Path, required=True)
    cli.add_argument("--capacity-sha256", required=True)
    cli.add_argument("--prefix", type=int, choices=LADDER, required=True)
    cli.add_argument("--seal", type=Path)
    args = cli.parse_args()
    original = args.capacity.read_bytes()
    require(HEX.fullmatch(args.capacity_sha256) is not None and sha256(original).hexdigest() == args.capacity_sha256,
            "capacity receipt failed external SHA-256 authentication")
    initial = json.loads(original)
    verify(initial, args.prefix)
    if args.seal is not None:
        verify_sealed(initial, json.loads(args.seal.read_bytes()))


if __name__ == "__main__":
    main()
