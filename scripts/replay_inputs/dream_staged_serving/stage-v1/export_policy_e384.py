"""Extract only the frozen policy constants from exact separate owner receipts."""
from argparse import ArgumentParser
from fractions import Fraction
import json
import os
from pathlib import Path

from run_e384 import E371, E371_CAL, E371_FIT, E371_GRADE, STUDY, digest, require


def authenticated(path, expected):
    require(path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0,
            "DREAM policy source custody differs")
    raw = path.read_bytes()
    require(digest(raw) == expected, "DREAM policy source receipt differs")
    return json.loads(raw)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("owner", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    original = authenticated(args.owner/"fit.private.json", E371_FIT)
    calibrated = authenticated(args.owner/"calibration.private.json", E371_CAL)
    grade = authenticated(args.owner/"assessment.safe.json", E371_GRADE)
    require(original["groups"] == 192 and calibrated["groups"] == 384 and calibrated["rank"] == 382
            and calibrated["fit_sha256"] == grade["fit_sha256"] == E371_FIT
            and grade["cal_sha256"] == E371_CAL and grade["passes_empirical_group_assessment"] is True
            and grade["author_key_accessed"] is False, "completed frozen E371 policy scope changed")
    betas, radius = original["slopes"], calibrated["radius"]
    require(len(betas) == 7 and all(Fraction(1,4) <= Fraction(slope) <= 4 for slope in betas)
            and Fraction(radius) >= 0, "fit constants outside predeclared scope")
    readers = ["0-untouched-pretrained", *(f"{seed}-lower_lr_kl05-{which}"
               for seed in (731201,731211,731221) for which in ("kam","dot"))]
    item = {"study": STUDY, "E371_manifest_sha256": E371, "E371_grade_sha256": E371_GRADE,
            "E371_fit_sha256": E371_FIT, "E371_calibration_sha256": E371_CAL, "reader_names": readers,
            "betas": betas, "radius": radius, "fit_and_calibration_only": True}
    raw = (json.dumps(item, sort_keys=True, separators=(",", ":"))+"\n").encode()
    with args.output.open("xb") as handle:
        os.fchmod(handle.fileno(), 0o600)
        handle.write(raw)
    print(digest(raw))


if __name__ == "__main__":
    main()
