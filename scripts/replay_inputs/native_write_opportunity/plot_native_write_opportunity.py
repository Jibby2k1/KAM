"""Plot the authenticated answer-closed 2Wiki opportunity census."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


SOURCE_PIN = "0ebe00824960bcfca2c97f97af2044af71034f0e0410d4f4ebaa1ef92241ea7b"
PROTOCOL_PIN = "f3c21ccd9c6b0a47253917f28826cc1237e50c1df326c4d5d004b14eff062a06"
STUDY = "kam-2wiki-native-write-opportunity-result-v1"
FAMILIES, GATE = 148, 39
FITS, SITES = ("731201", "731211", "731221"), ("7", "15", "23", "31")
KEYS = ("retained_both", "shared_background", "represented_full", "target_floor", "matched_norm", "matched_radial")
LABELS = ("Frozen families", "Both spans retained", "Shared background available",
          "Both full edits represented", "Minimum common dose met", "Realized norms match", "Radial cosines match")
ALL = (6, 4, 4, 1, 0, 0)
FIT_COUNTS = ((24, 20, 20, 15, 1, 1), (31, 28, 28, 9, 0, 0), (51, 47, 47, 42, 0, 0))
EMPTY = (0, 0, 0, 0, 0, 0)
SITE_COUNTS = (
    ((8, 8, 8, 8, 1, 1), (17, 13, 13, 7, 0, 0), EMPTY, EMPTY),
    ((16, 13, 13, 9, 0, 0), (7, 7, 7, 0, 0, 0), (1, 1, 1, 0, 0, 0), (10, 8, 8, 0, 0, 0)),
    ((47, 43, 43, 41, 0, 0), (7, 7, 7, 2, 0, 0), EMPTY, EMPTY),
)
NO_BACKGROUND_HEADS = ((0, 39, 0, 0), (16, 16, 0, 32), (53, 5, 2, 6))
GUARDS_TRUE = ("backbone_only", "checkpoints_unchanged", "counterfactuals_local_only", "native_stock_anchors_exact",
               "observer_detach_replayed_exactly", "vocabulary_guard_installed", "width_extreme_capture_repeated_exactly")
GUARDS_FALSE = ("answer_scores_computed", "answers_opened", "fresh_source_review_eligible")
DOSE_LIMITS = {"target_over_native": (.01, math.inf), "evidence_norm_over_target": (.95, 1.05),
               "null_norm_over_target": (.95, 1.05), "norm_gap_over_target": (0., .05),
               "radial_cosine_gap": (0., .10)}

INK, QUIET, BLUE, BASE = "#1a3543", "#455c66", "#0b6e83", "#9ab9c4"
GRID, SHADE, GOLD = "#dce6eb", "#eef5f7", "#8a4c06"


def require(check, message):
    if not check:
        raise ValueError(message)


def counts(record, expected):
    require(set(record) == set(KEYS), "unexpected funnel stages")
    values = tuple(record[key] for key in KEYS)
    require(all(type(value) is int and 0 <= value <= FAMILIES for value in values), "invalid family count")
    require(all(a >= b for a, b in zip(values, values[1:])) and values == expected, "funnel cells or nesting differ")
    return values


def validate_dose(payload, passed_sites):
    require(set(payload) == set(DOSE_LIMITS), "unexpected represented-dose summaries")
    for name, (low, high) in DOSE_LIMITS.items():
        fields = payload[name]
        require(set(fields) == {"count", "sum", "min", "max"} and type(fields["count"]) is int
                and fields["count"] == 8 * passed_sites, "dose denominator does not match complete site cells")
        if fields["count"] == 0:
            require(fields["min"] is None and fields["max"] is None and fields["sum"] == 0., "empty rate has values")
        else:
            lo, hi, total = (fields[field] for field in ("min", "max", "sum"))
            require(all(type(value) in (float, int) and math.isfinite(value) for value in (lo, hi, total))
                    and low <= lo <= hi <= high
                    and fields["count"] * lo - 1e-12 <= total <= fields["count"] * hi + 1e-12,
                    "represented dose exceeds its registered bounds")


def read_receipt(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin == SOURCE_PIN, "wrong aggregate SHA-256")
    result = json.loads(raw)
    require(result["study"] == STUDY and result["protocol_sha256"] == PROTOCOL_PIN
            and type(result["required_families"]) is int and result["required_families"] == GATE
            and all(result[field] is True for field in GUARDS_TRUE)
            and all(result[field] is False for field in GUARDS_FALSE), "incorrect study, gate, or answer-closure claims")

    cross = result["cross_fit"]
    require(cross["families"] == FAMILIES and cross["eligible_families"] == ALL[-1], "joint family roster differs")
    common = counts(cross["all_fits_any_site"], ALL)
    sizes = [cross["fits_with_complete_site_histogram"][str(n)] for n in range(4)]
    require(sizes == [147, 1, 0, 0] and all(type(n) is int for n in sizes)
            and set(cross["fits_with_complete_site_histogram"]) == {"0", "1", "2", "3"},
            "cross-fit completion histogram changed")
    require(sum(sizes) == FAMILIES and common[-1] == sizes[-1] and common[-1] < GATE, "cross-fit decision differs")

    entries = result["fit_results"]
    require(set(entries) == set(FITS), "fixed fit roster differs")
    per_fit = []
    for i, seed in enumerate(FITS):
        entry = entries[seed]
        summary = entry["summary"]
        require(set(summary) == {"by_site", "any_site", "nominated", "eligible_families"}
                and set(summary["by_site"]) == set(summary["nominated"]) == set(SITES), "registered sites differ")
        site_counts = [counts(summary["by_site"][site], expected)
                       for site, expected in zip(SITES, SITE_COUNTS[i], strict=True)]
        any_site = counts(summary["any_site"], FIT_COUNTS[i])
        require(all(max(options) <= number <= min(FAMILIES, sum(options))
                    for number, options in zip(any_site, zip(*site_counts, strict=True), strict=True)),
                "a within-fit stage is inconsistent with its site union")
        nominated = tuple(summary["nominated"][site] for site in SITES)
        require(all(type(n) is int for n in nominated)
                and nominated == ((1, 0, 0, 0) if i == 0 else (0, 0, 0, 0))
                and nominated[0] == site_counts[0][-1] and sum(nominated) == summary["eligible_families"] == any_site[-1],
                "nominations do not reproduce the eligible count")
        require(all(0 <= number <= site[-1] for number, site in zip(nominated, site_counts, strict=True)),
                "a nominated site exceeded its final stage count")
        require(set(entry["heads_without_background"]) == set(SITES)
                and tuple(entry["heads_without_background"][s] for s in SITES) == NO_BACKGROUND_HEADS[i],
                "backgroundless head inventory differs")
        validate_dose(entry["dose"], sum(site[-1] for site in site_counts))
        per_fit.append(any_site)

    require(all(max(0, sum(column) - 2 * FAMILIES) <= joint <= min(column)
                for joint, column in zip(common, zip(*per_fit, strict=True), strict=True))
            and sum(n * count for n, count in enumerate(sizes)) == sum(row[-1] for row in per_fit),
            "cross-fit stages are inconsistent with the three component sets")
    return (FAMILIES, *common), tuple((FAMILIES, *values) for values in per_fit)


def draw(common, per_fit, output):
    title = "No family had a matched write in all three fits"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "svg.hashsalt": SOURCE_PIN}):
        figure, (joint, detail) = plt.subplots(1, 2, figsize=(8.45, 3.98), sharey=True, facecolor="white",
                                               gridspec_kw={"width_ratios": [1.36, 1]})
        figure.subplots_adjust(left=.285, right=.967, top=.745, bottom=.216, wspace=.18)
        figure.text(.039, .953, title, ha="left", va="top", fontsize=15, weight="bold")
        figure.text(.04, .862, "148 unlinked 2Wiki families, frozen top-four Llama adapters",
                    ha="left", va="top", fontsize=10, color=QUIET)

        rows = list(range(len(LABELS)))
        joint.set_ylim(len(LABELS) - .46, -.55)
        joint.text(0., 1.068, "A   All three fits", transform=joint.transAxes, va="bottom", fontsize=10.8, weight="bold")
        joint.set_xlim(0, 165)
        joint.set_yticks(rows, labels=LABELS)
        joint.set_xticks([0, 50, 100, 150])
        joint.tick_params(axis="both", colors=QUIET, labelsize=8.7, length=0, pad=7)
        joint.tick_params(axis="y", colors=INK, labelsize=9.6)
        joint.grid(axis="x", color=GRID, linewidth=.65, zorder=0)
        joint.spines[:].set_visible(False)
        joint.axhspan(rows[-1] - .43, rows[-1] + .43, color=SHADE, zorder=0)
        joint.barh(rows, common, height=.42, color=[BASE, *([BLUE] * (len(rows) - 1))], zorder=2)
        for y, number in enumerate(common):
            if number == 0:
                joint.scatter(0, y, s=12, color=BLUE, zorder=3, clip_on=False)
            joint.text(number + 4.3, y, str(number), va="center", ha="left", fontsize=10, weight="bold")
        joint.scatter([GATE], [rows[-1]], marker="D", s=29, edgecolors=GOLD, facecolors="white", linewidths=1.25,
                      zorder=4)
        joint.text(GATE + 6., rows[-1], f"{GATE}/{FAMILIES} required to advance", color=GOLD, va="center", fontsize=8.5)
        joint.set_xlabel("Families remaining", fontsize=9, labelpad=7)

        detail.text(0., 1.068, "B   Each fixed fit", transform=detail.transAxes, va="bottom", fontsize=10.8, weight="bold")
        detail.set_xlim(-.48, 2.48)
        detail.set_xticks(range(len(FITS)), labels=FITS)
        detail.xaxis.tick_top()
        detail.tick_params(axis="x", colors=QUIET, labelsize=8.25, pad=0, length=0)
        detail.tick_params(axis="y", left=False, labelleft=False)
        detail.spines[:].set_visible(False)
        for x, values in enumerate(per_fit):
            for y, value in enumerate(values):
                background = SHADE if y == rows[-1] else ("#f1f6f8" if y % 2 == 0 else "white")
                detail.add_patch(Rectangle((x - .455, y - .43), .91, .86, facecolor=background, linewidth=0))
                detail.text(x, y, str(value), va="center", ha="center", fontsize=10,
                            weight="bold" if y in (1, rows[-1]) else "normal", color=INK if value else QUIET)
        figure.text(.04, .071, "Counts are families remaining at each stage. Each fit requires both orders and all four variant-age states",
                    fontsize=8.35, color=QUIET)
        figure.text(.04, .032, "to pass at one site. Answer scoring was disabled.", fontsize=8.35, color=QUIET)
        figure.savefig(output.with_suffix(".png"), dpi=300, facecolor="white",
                       metadata={"Title": title, "Description": f"Aggregate SHA-256: {SOURCE_PIN}"})
        figure.savefig(output.with_suffix(".pdf"), facecolor="white",
                       metadata={"Title": title, "Subject": f"Aggregate SHA-256: {SOURCE_PIN}",
                                 "CreationDate": None, "ModDate": None})
        plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    draw(*read_receipt(args.receipt, args.sha256), args.output_prefix)
