"""Grade two frozen output-score corrections on the existing NOAA development tape."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from statistics import median

import reduce_development_reader as owner


STUDY = "kam-noaa-western-reader-format-diagnostic-v1"
PROTOCOL = "48eb4dca4378410b6020877142feea6ed814bc0e4cc0f3212266b59b6db72e6d"
RAW = "2df5e9f9c1b9e42d83c86d1de12b0b6cbe8709b5e90a3ebc1d8eac9e2e271814"
RELEASE = "cda198e073734b3867a67f3b1c9a34edd8fd4be295668f9ac51a194822d6349e"
BASELINE = "62c2bf60526f48365bef0bbc97c9e28247ce718d544d9d5f1f119b4f2ed7f117"


def corrected(pair, offset=None):
    if offset is None:
        offset = (pair[0] + pair[1]) / 2
    return [value - offset for value in pair]


def diagnose(raw, wire, key):
    owner.checked_scores(raw, wire, key, owner.WIRE_SHA256)
    filler = [row for row in raw["records"] if key[row["id"]][2] == "filler"]
    offsets = {arm: median(value for row in filler for value in row["margins"][arm]) for arm in owner.CONTROLS}
    summaries = {}
    for label in ("original", "filler_median", "mirror_centered"):
        scores = deepcopy(raw)
        if label != "original":
            for row in scores["records"]:
                for arm, pair in row["margins"].items():
                    row["margins"][arm] = corrected(pair, offsets[arm] if label == "filler_median" else None)
        diagnostic = owner.checked_scores(scores, wire, key, owner.WIRE_SHA256)["diagnostic"]
        summaries[label] = owner.summarize_lane(diagnostic, 0)
    return offsets, summaries


def run(stage, release_path, output):
    for directory in (stage, release_path, release_path / "worker", release_path / "custody"):
        owner.private_directory(directory)
    if owner.digest((stage / "FORMAT_DIAGNOSTIC.md").read_bytes()) != PROTOCOL:
        raise ValueError("the frozen format-analysis protocol changed")
    raw = owner.authenticated(stage / "noaa-reader-raw-scores.private.json", RAW, 4 * 1024 * 1024)
    wire = owner.validate_wire(owner.authenticated(stage / "noaa-reader-wire.private.json", owner.WIRE_SHA256, 8 * 1024 * 1024))
    baseline = owner.authenticated(stage / "noaa-reader-development.safe.json", BASELINE, 128 * 1024)
    release = owner.authenticated(release_path / "custody/release.private.json", RELEASE, 64 * 1024)
    pins = owner.admit_release(release)
    evidence = owner.authenticated(release_path / "worker/evidence.json", pins["worker/evidence.json"], 512 * 1024)
    requests = owner.authenticated(release_path / "worker/requests.json", pins["worker/requests.json"], 512 * 1024)
    grade = owner.authenticated(release_path / "custody/grade_key.json", pins["custody/grade_key.json"], 512 * 1024)
    key = owner.typed_key(grade, evidence, requests)
    offsets, summaries = diagnose(raw, wire, key)
    if summaries["original"] != baseline["cohorts"]["diagnostic"] or baseline["decision"] != "competence_stop":
        raise ValueError("the original frozen competence outcome failed to replay")
    owner.write_private(output, owner.encode({"study": STUDY, "registered_diagnostic_sha256": PROTOCOL,
                                              "prior_worker_scores_sha256": RAW,
                                              "prior_safe_outcome_sha256": BASELINE,
                                              "filler_median_b_minus_a": offsets, "diagnostic": summaries,
                                              "independent_role_opened": False, "original_competence_decision": "stop"}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("stage", "release", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    options = parser.parse_args()
    run(options.stage, options.release, options.output)
