"""Diagnose sealed four-corner canary margins without changing reader competence."""

from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import grade_canary as original


STUDY = "kam-quartz-style-canary-margin-diagnostic-v1"
PROTOCOL_SHA256 = "2f74a89dad3a49317caa4dc9356e4563f2f7c5bd7327c63e228b6c38fc4e2d41"
PROTOCOL_COMMIT = "de51287c"
ORDERS = ("ordinary", "aligned_reversed", "aligned_average")
SIGNS = tuple((1 - 2 * i, 1 - 2 * j) for i, j in original.CORNERS)
GOLD = tuple(-a * b for a, b in SIGNS)


@dataclass(frozen=True)
class Coefficients:
    c: Fraction
    r: Fraction
    s: Fraction
    t: Fraction

    @property
    def threshold(self):
        return max(self.c + abs(self.r + self.s), -self.c + abs(self.r - self.s))

    @property
    def slack(self):
        return self.t - self.threshold


def represented_float32(value):
    try:
        represented = struct.unpack("!f", struct.pack("!f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("raw margin is not a finite represented binary32 word") from error
    original.require(math.isfinite(represented) and represented == value,
                     "raw margin is not a finite represented binary32 word")
    return Fraction(represented)


def walsh(corners):
    c = sum(corners) / 4
    r = sum(margin * a for margin, (a, _) in zip(corners, SIGNS, strict=True)) / 4
    s = sum(margin * b for margin, (_, b) in zip(corners, SIGNS, strict=True)) / 4
    t = sum(margin * sign for margin, sign in zip(corners, GOLD, strict=True)) / 4
    return Coefficients(c, r, s, t)


def decode(corners):
    return tuple(margin * gold > 0 for margin, gold in zip(corners, GOLD, strict=True))


def summary(values):
    return {"mean": float(sum(values) / len(values)), "minimum": float(min(values)), "maximum": float(max(values))}


def count_decodes(scores, correct):
    return {"views": sum(map(sum, correct)), "families": sum(map(all, correct)),
            "ties": sum(margin == 0 for corners in scores for margin in corners),
            "view_denominator": len(correct) * len(GOLD), "family_denominator": len(correct)}


def changes(before, after):
    gains = losses = 0
    for old, new in zip(before, after, strict=True):
        gains += int(new and not old)
        losses += int(old and not new)
    return {"gains": gains, "losses": losses, "net": gains - losses}


def forensic(raw_correct, alternate):
    corrected = [decode(row) for row in alternate]
    view_changes = changes((item for row in raw_correct for item in row), (item for row in corrected for item in row))
    return {"correct": count_decodes(alternate, corrected), "view_changes": view_changes,
            "family_changes": changes(map(all, raw_correct), map(all, corrected))}


def order_analysis(families):
    coefficients = [walsh(corners) for corners in families]
    correct = [decode(corners) for corners in families]
    centered = []
    only_interaction = []
    for corners, fit, row in zip(families, coefficients, correct, strict=True):
        reconstructed = tuple(fit.c + fit.r * a + fit.s * b - fit.t * a * b for a, b in SIGNS)
        original.require(reconstructed == corners and all(row) == (fit.slack > 0),
                         "exact Walsh reconstruction or strict-threshold parity failed")
        centered.append(tuple(score - fit.c for score in corners))
        residual = tuple(score - fit.c - fit.r * a - fit.s * b for score, (a, b) in zip(corners, SIGNS, strict=True))
        original.require(residual == tuple(fit.t * gold for gold in GOLD), "interaction-only forensic replay drifted")
        only_interaction.append(residual)
    report = {"observed": count_decodes(families, correct), "positive_t_families": sum(fit.t > 0 for fit in coefficients),
              "threshold_equality_families": sum(fit.slack == 0 for fit in coefficients),
              "geometry": {name: summary([getattr(fit, name) for fit in coefficients])
                           for name in ("c", "r", "s", "t", "threshold", "slack")},
              "forensic_subtract_c": forensic(correct, centered),
              "forensic_subtract_c_r_s": forensic(correct, only_interaction)}
    return report, correct, coefficients


def aligned_views(observed, families, arm):
    result = {name: [] for name in ORDERS}
    for family in families:
        pairs = [tuple(map(represented_float32, observed[family[corner][0]][arm])) for corner in original.CORNERS]
        ordinary = tuple(pair[0] for pair in pairs)
        reverse = tuple(-pair[1] for pair in pairs)
        averaged = tuple((a + b) / 2 for a, b in zip(ordinary, reverse, strict=True))
        for order, values in zip(ORDERS, (ordinary, reverse, averaged), strict=True):
            result[order].append(values)
    return result


def check_original(arm, reports, correct, coefficients, published):
    public_scores = published["scores"][arm]
    first = reports["ordinary"]["observed"]
    second = reports["aligned_reversed"]["observed"]
    joint = [tuple(a and b for a, b in zip(left, right, strict=True))
             for left, right in zip(correct["ordinary"], correct["aligned_reversed"], strict=True)]
    counts = {"ordinary": first["views"], "reversed": second["views"], "pooled": first["views"] + second["views"],
              "both_orders": sum(map(sum, joint)), "strict_families": sum(map(all, joint))}
    ties = [first["ties"], second["ties"]]
    original.require(all(count == public_scores[name]["correct"] for name, count in counts.items())
                     and ties == public_scores["tied_by_order"] and sum(ties) == public_scores["tied_presentations"],
                     "retrospective strict, per-order or tie count differs from the authenticated original grade")
    exact_t = float(sum(fit.t for fit in coefficients["aligned_average"]) / len(joint))
    original_t = public_scores["signed_four_corner_mean_logits"]
    original.require(math.isclose(exact_t, original_t, rel_tol=1e-12, abs_tol=1e-12),
                     "exact averaged interaction differs from the published signed mean beyond floating-point rounding")
    return {"exact_view_and_tie_count_parity": True, "exact_joint_both_order_parity": True,
            "averaged_t_reproduces_published": True, "published_signed_mean_logits": original_t,
            "absolute_signed_mean_discrepancy": abs(exact_t - original_t)}


def diagnose(wire, raw, key, published, pins):
    original.require(published["study"] == original.STUDY and published["protocol_sha256"] == original.PROTOCOL_PIN
                     and published["model_receipt_sha256"] == original.MODEL_PIN
                     and published["source_pins"] == wire["pins"]
                     and all(published[name] == pins[name] for name in ("wire_sha256", "raw_sha256", "owner_key_sha256")),
                     "original grade does not bind the same wire, owner key, raw scores and frozen model")
    inputs = original.validate_wire(wire)
    observed = original.validate_raw(raw, inputs, wire["pins"], pins["wire_sha256"], original.MODEL_PIN)
    owner = original.validate_key(key, inputs, pins["wire_sha256"])
    families = [owner[handle] for handle in sorted(owner)]
    omission = original.omission_audit(inputs, observed, families)
    reports, parity = {}, {}
    for arm in original.ARMS:
        views = aligned_views(observed, families, arm)
        reports[arm], correct, coefficients = {}, {}, {}
        for order, scores in views.items():
            reports[arm][order], correct[order], coefficients[order] = order_analysis(scores)
        parity[arm] = check_original(arm, reports[arm], correct, coefficients, published)
        if arm in omission:
            original.require(omission[arm]["exact_score_repeats"] and all(fit.t == 0 for group in coefficients.values() for fit in group),
                             "an omitted-factor arm did not preserve exact repeated scores and zero interaction")

    return {"study": STUDY, "scope": "retrospective invented-family margin geometry", "provenance": pins,
            "protocol_commit": PROTOCOL_COMMIT, "diagnostic_protocol_sha256": PROTOCOL_SHA256,
            "original_protocol_sha256": original.PROTOCOL_PIN, "model_receipt_sha256": original.MODEL_PIN,
            "frozen_canary_decision": published["decision"], "frozen_canary_competence": published["full_competence"],
            "families": original.FAMILIES, "views_per_arm_order": original.QUERIES,
            "arithmetic": "Exact rational arithmetic of the represented binary32 raw margins, including aligned averaging.",
            "forensic_scope": "Subtractions use all four scores and factor indices in each known family. The frozen decision is retained.",
            "geometry": reports, "original_grade_parity": parity, "omission_zero_interaction_verified": sorted(omission)}


def analyze_paths(args):
    original.authenticate(args.diagnostic_protocol, PROTOCOL_SHA256, private=False)
    original.authenticate(args.protocol, original.PROTOCOL_PIN, private=False)
    names = ("wire", "raw", "owner_key", "original_grade")
    pins = {f"{name}_sha256": getattr(args, f"{name}_sha256") for name in names}
    sealed = [original.authenticate(getattr(args, name), pins[f"{name}_sha256"], private=name != "original_grade")
              for name in names]
    pins["diagnostic_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return diagnose(*(original.sealed_object(body) for body in sealed), pins)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("raw", "wire", "owner-key", "original-grade"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("PROSPECT.md"))
    parser.add_argument("--diagnostic-protocol", type=Path, default=Path(__file__).with_name("MARGIN_DIAGNOSTIC_PROSPECT.md"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    original.check_path(args.out.parent, directory=True)
    original.require(not args.out.exists() and not args.out.is_symlink(), "use a new owner-custody aggregate output")
    result = analyze_paths(args)
    with TemporaryDirectory(prefix=".pending-quartz-margin-", dir=args.out.parent) as directory:
        output = Path(directory) / args.out.name
        output.write_text(json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")
        os.link(output, args.out)


if __name__ == "__main__":
    main()
