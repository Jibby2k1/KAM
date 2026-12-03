"""Check the WikiSQL qualification receipt and optionally verify owner-only wire/key custody."""

from argparse import ArgumentParser
from pathlib import Path
import json

from qualify import COUNTS, ROLES, STUDY, diff, file_sha


def verify(receipt, private=None):
    safe = json.loads(receipt.read_bytes())
    valid = dict(zip(ROLES, COUNTS, strict=True))
    if (safe["study"] != STUDY or safe["requested"] != valid or safe["selected"] != valid
            or safe["qualified"] is not True or safe["source_only"] is not True or safe["model_evaluated"] is not False
            or safe["reservations"]["archived_oracle_cases_resolved"] != 128):
        raise ValueError("Incomplete WikiSQL source qualification")
    if private is None:
        return safe["selected"]
    if private.is_symlink() or (private.stat().st_mode & 0o777) != 0o700:
        raise ValueError("Owner-only result directory required")
    seen_ids, seen_families = set(), set()
    for role, size in valid.items():
        data = []
        for lane in ("wire", "key"):
            path = private / f"{role}.{lane}.private.json"
            if (path.is_symlink() or (path.stat().st_mode & 0o777) != 0o600
                    or file_sha(path) != safe["private_commitments"][role][lane + "_sha256"]):
                raise ValueError("Private source receipt mismatch")
            item = json.loads(path.read_bytes())
            if item["study"] != STUDY or len(item["rows"]) != size:
                raise ValueError("Wrong private role coverage")
            data.append(item["rows"])
        for wire, key in zip(*data, strict=True):
            if (wire.keys() != {"id", "worlds"} or wire["id"] != key["id"] or key["id"] in seen_ids
                    or key["family"] in seen_families or len(wire["worlds"]) != 3 or len(key["worlds"]) != 3):
                raise ValueError("Private roles overlap or wire reveals gold metadata")
            seen_ids.add(key["id"])
            seen_families.add(key["family"])
            tokens, labels = {}, {}
            for sample, label in zip(wire["worlds"], key["worlds"], strict=True):
                if (sample.keys() != {"presentations"} or len(sample["presentations"]) != 2
                        or label["role"] not in {"factual", "changed", "sham"} or label["role"] in tokens
                        or sorted(label["expected"]) != [0, 1]):
                    raise ValueError("Unblinded world or malformed mirrored presentation")
                tokens[label["role"]] = sample["presentations"]
                labels[label["role"]] = label["expected"]
            if labels["factual"] != labels["sham"] or labels["factual"] != labels["changed"][::-1]:
                raise ValueError("Wrong labels for counterfactual worlds")
            if len({len(ids) for pair in tokens.values() for ids in pair}) != 1:
                raise ValueError("Mirrored world widths changed")
            for other in ("changed", "sham"):
                span = tuple(key[f"factual_{other}_token_span"])
                if any(diff(before, after) != span for before, after in zip(tokens["factual"], tokens[other], strict=True)):
                    raise ValueError("Physical edit span mismatch")
    return safe["selected"]


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--private-root", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.receipt, args.private_root), sort_keys=True))
