"""Grade fixed complete generated banks only after authenticating the fit choices."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from fit_e683 import AXES, METHODS, STUDY, canonical, digest, dot, require


LANES = ("aligned", "tilted", "reverse-second")
THRESHOLDS = (F(0), *(F(sign, base) for base in (4096, 1024, 256, 64, 32) for sign in (1, -1)))


def draw(fields, name):
    stamp = "|".join(("kam-e683-v1", "held", *map(str, fields), str(name))).encode("ascii")
    return int.from_bytes(sha256(stamp).digest()[:8], "big")


def scale(scalar, vector):
    return tuple(v*scalar for v in vector)


def role_bank(axis, lane, role, fields):
    if lane == "tilted":
        amount = F((-2, -1, 1, 2)[draw(fields, "tilt") % 4], 4)
        axis = (axis[0] - amount*axis[1], axis[1] + amount*axis[0])
    if lane == "reverse-second" and role == 1:
        axis = scale(-1, axis)
    permutation = tuple(sorted(range(4), key=lambda position: (draw(fields, f"pos{position}"), position)))
    threshold = THRESHOLDS[draw(fields, "threshold") % len(THRESHOLDS)]
    gains = tuple(F(3+draw(fields, f"gain{query}") % 3, 4) for query in (0,1))
    raw_keys = (scale(F(1, 2), axis), scale(F(-1, 2), axis), (F(0), F(0)), (F(0), F(0)))
    views = []
    for query, sign in ((0, 1), (1, -1)):
        anchor = (-sign*threshold/2, sign*threshold/2, F(-1,2), F(-1,2))
        elements = tuple((scale(sign*gains[query], raw_keys[j]), anchor[j]) for j in permutation)
        views.append((elements, permutation.index(query)))
    tag = (list(map(str,axis)), str(threshold), tuple(map(str,gains)), permutation)
    return views, tag


def strict(view, coefficients):
    bank, target = view
    scores = [dot(features, coefficients) + base for features, base in bank]
    return all(margin < scores[target] for i, margin in enumerate(scores) if i != target)


def build_held(fitted, fit_sha):
    expected = [(panel, h, role) for panel,h,role in product(range(12),
                  ("isotropic", "aligned", "rotated"), AXES)]
    require([(r["panel"], r["curvature"], r["roles"]) for r in fitted["source_fits"]] == expected,
            "exact fit-only evaluation roster")
    require(fitted["study"] == STUDY and fitted["fit_roles_only"] is True
            and fitted["all_held_families_closed"] is True and tuple(fitted["methods"]) == METHODS,
            "fit seal is not an admitted fit-only roster")
    families = {}
    family_digest = sha256(b"kam-e683-new-complete-bank-family-v1\n")
    for panel, roles, lane, case in product(range(12), AXES, LANES, range(8)):
        grouped = []
        for role, axis in enumerate(AXES[roles]):
            views, tag = role_bank(axis, lane, role, (panel, roles, lane, case, role))
            grouped.extend(views)
            family_digest.update(canonical([panel, roles, lane, case, role, tag]))
        families[(panel, roles, lane, case)] = grouped
    counts = {}
    for row in fitted["source_fits"]:
        panel, hess, roles = (row["panel"], row["curvature"], row["roles"])
        for lane, method, common in product(LANES, METHODS, range(2)):
            key = f"{hess}/{roles}/{lane}/{method}/{common}"
            metrics = counts.setdefault(key, {"complete_families": 0, "plus": 0, "complement": 0,
                                             "plus_only": 0, "complement_only": 0,
                                             "plus_role_a": 0, "plus_role_b": 0})
            fits = [tuple(map(F, w)) for w in row["selection"][method]["fit"][common]]
            for case in range(8):
                views = families[(panel, roles, lane, case)]
                by_fit = [[strict(view, output) for view in views] for output in fits]
                plus, comp = (all(votes) for votes in by_fit)
                metrics["complete_families"] += 1
                metrics["plus"] += plus
                metrics["complement"] += comp
                metrics["plus_only"] += plus and not comp
                metrics["complement_only"] += comp and not plus
                metrics["plus_role_a"] += all(by_fit[0][:2])
                metrics["plus_role_b"] += all(by_fit[0][2:])
    require(all(row["complete_families"] == 96
                and row["plus"] - row["complement"] == row["plus_only"] - row["complement_only"]
                for row in counts.values()), "fixed paired held denominator")
    return {"study": STUDY, "fit_sha256": fit_sha, "role": "new-held-generated-complete-banks",
            "family_commitment_sha256": family_digest.hexdigest(), "distinct_held_families": len(families),
            "fitting_weights_unchanged": True, "score_interval_needed": False, "all_metrics": counts}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--fit-sha256", required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    stage = (root / "E683_STAGE.sha256").read_bytes()
    require(digest(stage) == args.stage_sha256, "current exact stage")
    for row in stage.decode("ascii").splitlines():
        expected, name = row.split("  ", 1)
        require(digest((root / name).read_bytes()) == expected, "current source member drift")
    raw = args.fit.read_bytes()
    require(digest(raw) == args.fit_sha256, "fit SHA mismatch before new held generation")
    record = json.loads(raw)
    require(canonical(record) == raw and record["prospective_sha256"] ==
            digest((root / "PROSPECTIVE_E683.md").read_bytes()), "exact frozen fit source")
    result = canonical(build_held(record, args.fit_sha256))
    with args.output.open("xb") as stream:
        stream.write(result)
    print(digest(result))


if __name__ == "__main__":
    main()
