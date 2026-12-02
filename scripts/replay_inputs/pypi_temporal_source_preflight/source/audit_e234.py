"""Source-only recorded-upload qualification within the fixed E234 time range."""
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from oracle_e231 import assess, hydrate, roster_check, timestamp

PARENT = "116a7bb4c9fae87ca702e3cf2d86c36156e22d11be2d60134f57d7d4e3d6a041"
LOWER = datetime(2018, 1, 1, tzinfo=timezone.utc)


def bounded_files(files, role):
    kept = []
    counts = Counter()
    for row in files:
        original = row.get("upload-time")
        instant = timestamp(original)
        if instant is not None and instant < LOWER:
            counts["excluded_verified_before_2018"] += 1
        else:
            counts["retained_unknown_or_in_range"] += 1
            counts["retained_without_verified_time"] += instant is None
            kept.append(row)
    alternate = []
    for row in files:
        t = row.get("upload-time")
        canonical_utc = timestamp(t)
        if canonical_utc is not None and canonical_utc.strftime("%Y") < "2018":
            continue
        alternate.append(row)
    if kept != alternate:
        raise ValueError(f"independent year-membership replay changed for {role}")
    return kept, counts


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    previous = args.prior
    cap_path = previous / "private-capture-v1"
    cap_raw = (cap_path / "capture.json").read_bytes()
    assert sha256(cap_raw).hexdigest() == PARENT
    lock_raw = (previous / "SOURCE_LOCK_E231.json").read_bytes()
    assert sha256(lock_raw).hexdigest() == "cd084bb8fc4056d1852af19ec1d8974e0c05a41b7f7b64cc32f6c2bdbe8714f0"
    lock = json.loads(lock_raw)
    cap = json.loads(cap_raw)
    snapshots, total, commitment = hydrate(cap_path, cap, lock, roster_check(lock))
    filtered, totals = {}, {}
    for role, roster in lock["roster"].items():
        counts = Counter()
        for r in roster:
            name = r["project"]
            before = snapshots[name]
            files, counted = bounded_files(before["files"], role)
            counts.update(counted)
            filtered[name] = {**before, "files": files}
        totals[role] = dict(sorted(counts.items()))
    a = assess(lock, filtered)
    output = {
        "study": "kam-e234-pypi-bounded-retained-sdist-v1", "parent_capture_sha256": PARENT,
        "parent_canonical_capture_commitment": commitment, "previous_verified_metadata_bytes": total,
        "lower_retained_upload_bound_utc": "2018-01-01T00:00:00Z",
        "new_network_requests": 0, "distribution_body_bytes": 0,
        "model_or_case_rows_exported": False, "bounded_filter_by_role": totals,
        "registered_source_decision": a,
    }
    with args.output.open("x") as f:
        json.dump(output, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
