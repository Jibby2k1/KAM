"""Count why the fixed E231 type gate stopped without producing any winners."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from packaging.utils import InvalidSdistFilename, parse_sdist_filename
from packaging.version import InvalidVersion

from oracle_e231 import exact_version, hydrate, roster_check, timestamp

ROOT = Path(__file__).resolve().parent
CAPTURE_PIN = "116a7bb4c9fae87ca702e3cf2d86c36156e22d11be2d60134f57d7d4e3d6a041"


def main():
    lock_path = ROOT / "SOURCE_LOCK_E231.json"
    cap_root = ROOT / "private-capture-v1"
    raw = (cap_root / "capture.json").read_bytes()
    assert sha256(raw).hexdigest() == CAPTURE_PIN
    lock = json.loads(lock_path.read_bytes())
    capture = json.loads(raw)
    snapshots, bytes_read, canonical_commitment = hydrate(cap_root, capture, lock, roster_check(lock))
    tallies = {}
    for role, groups in lock["roster"].items():
        counters = Counter()
        for group in groups:
            project = group["project"]
            source = snapshots[project]
            declared = {v for s in source["versions"] if (v := exact_version(s)) is not None}
            group_hits = 0
            for f in source["files"]:
                if not f["filename"].endswith(tuple(lock["oracle"]["literal_filename_suffixes"])):
                    continue
                try:
                    name, version = parse_sdist_filename(f["filename"])
                except (InvalidSdistFilename, InvalidVersion):
                    counters["parser_rejected"] += 1
                    continue
                counters["parsed"] += 1
                checks = (name == project, version in declared)
                if all(checks):
                    continue
                group_hits += 1
                counters["typed_mismatches"] += 1
                counters["wrong_project"] += not checks[0]
                counters["missing_declared_version"] += not checks[1]
                when = timestamp(f.get("upload-time"))
                era = "unresolved_upload_time" if when is None else ("before_2018" if when.year < 2018 else "2018_or_later")
                counters[era] += 1
            counters["projects_with_type_mismatch"] += group_hits > 0
        tallies[role] = dict(sorted(counters.items()))
    outcome = {"study": lock["study"], "status": "stop-typed-file-project-or-version-not-attested",
               "capture_sha256": CAPTURE_PIN, "transport_metadata_requests": capture["network_metadata_gets"],
               "transport_total_bytes": bytes_read, "stable_projects": capture["stable_projects"],
               "canonical_capture_commitment": canonical_commitment, "distribution_requests": 0,
               "projects_or_artifact_rows_exported": 0, "typed_diagnostic_only_no_winners_or_held_released": True,
               "by_role": tallies}
    path = ROOT / "typed-stop-counts.json"
    with path.open("x") as out:
        json.dump(outcome, out, sort_keys=True, indent=2)
        out.write("\n")
    print(path.read_text(), end="")


if __name__ == "__main__":
    main()
