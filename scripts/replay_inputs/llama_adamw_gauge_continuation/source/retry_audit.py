"""Verify a reporting-only retry against complete fields from the interrupted report."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


EXPECTED_FIRST = "872248255bd92d1c043aab490ee546cac535e37de51c0b4432eb32c011427c7a"
FIT_SEAL = "d0589fdb8f21dcff39f0b5b9bf066d0a2dffafd2066aa6f2d33e0caa960a3a8b"


def object_prefix(content):
    """Read each complete initial JSON field and retain the name of any truncated one."""
    partial, decoder = {}, json.JSONDecoder()
    block = content.lstrip()
    assert block.startswith("{")
    i = 1
    while True:
        match = re.compile(r"\s*(?:,\s*)?").match(block, i)
        i = match.end()
        name, i = decoder.raw_decode(block, i)
        assert isinstance(name, str) and name not in partial
        match = re.compile(r"\s*:\s*").match(block, i)
        assert match
        try:
            value, i = decoder.raw_decode(block, match.end())
        except json.JSONDecodeError:
            return partial, name
        partial[name] = value


def verify(first, second):
    initial_digest = sha256(first).hexdigest()
    second_digest = sha256(second).hexdigest()
    assert initial_digest == EXPECTED_FIRST
    previous, broken = object_prefix(first.decode())
    complete = json.loads(second)
    assert broken == "fixed_architecture_interaction_passed"
    names = {"absolute", "canonical_logged_logit_and_route_parity_all_held", "contrasts",
             "data_seal_sha256", "fit_group_seal_sha256"}
    assert set(previous) == names and all(previous[k] == complete[k] for k in names)
    assert len(complete["absolute"]) == 31 and complete["held_books"] == 96
    assert complete["fit_group_seal_sha256"] == FIT_SEAL
    gates = ["fixed_kam_gauge_passed", "fixed_architecture_interaction_passed"]
    assert all(type(complete[k]) is bool for k in gates)
    return {"first_incomplete_sha256": initial_digest, "complete_retry_sha256": second_digest,
            "complete_prefix_fields_preserved_exact": sorted(names), "failed_field": broken,
            "fixed_gate_fields_are_python_bool": True,
            "held_books": complete["held_books"], "repeat_checkpoint_summary_cells": len(complete["absolute"]),
            "private_rows_exported": 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("retry", type=Path)
    args = parser.parse_args()
    assert object_prefix('{"first":{"n":0},"second": ') == ({"first":{"n":0}}, "second")
    print(json.dumps(verify(args.original.read_bytes(), args.retry.read_bytes()), sort_keys=True))
