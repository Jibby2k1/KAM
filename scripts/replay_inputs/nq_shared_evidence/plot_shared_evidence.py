"""Plot the sealed held-article, held-fit NQ shared-evidence result."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SOURCE_SHA256 = "edb6cea4190235de205fe790a0bd52ab50568674bca975702d20593b1975e143"
PROTOCOL_SHA256 = "99e2216048145f7ffb2c631f22f1132d9c1aa8052baa2e4aed58cc2cdf56a64d"
STUDY = "kam-nq-shared-evidence-direction-v1"
FITS = ("731201", "731211", "731221")
ARMS = ("top4-linear", "top4-silu")
ARTICLES, TARGET = 52, .05
INK, MUTED, GRID = "#1d3541", "#475c68", "#dce6eb"
EVIDENCE, EDITORIAL, HAAR, TARGET_COLOR = "#0b6c80", "#a4552c", "#62707a", "#894e10"


def require(check, message):
    if not check:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=3e-14, abs_tol=3e-15)


def read_receipt(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest == SOURCE_SHA256, "the shared-direction safe aggregate changed")
    value = json.loads(raw)
    require(value["study"] == STUDY and value["protocol_sha256"] == PROTOCOL_SHA256
            and value["articles"] == ARTICLES and value["development_only"] is True
            and value["answer_outcomes_used"] is False and value["all_cells_fixed"] is True,
            "the authenticated aggregate has a different study scope")
    require(value["bootstrap"] == {"draws": 20_000, "generator": "PCG64", "seed": 901253, "stratified_refit": True},
            "the registered held-fit interval changed")
    held = value["held_fit"]
    states = {(seed, arm, age) for seed in FITS for arm in ARMS for age in (64, 256)}
    keys = {f"{seed}/{arm}/{age}" for seed, arm, age in states}
    endpoint = [f"{fit}/{arm}/256" for fit in FITS for arm in ARMS]
    require(set(held["cells"]) == set(held["ranks"]) == keys and set(held["endpoint_fit_scores"]) == set(FITS),
            "the original three fits, two arms or four-arm-age roster differs")

    point = held["endpoint_mean"]
    interval = held["endpoint_ci95"]
    evidence = held["endpoint_mean_evidence_cosine"]
    editorial_abs = held["endpoint_mean_absolute_editorial_cosine"]
    haar = held["endpoint_haar_mean_score"]
    editorial_axis = held["endpoint_editorial_axis_score"]
    fits = [held["endpoint_fit_scores"][fit] for fit in FITS]
    require(len(interval) == 2 and interval[0] <= point <= interval[1]
            and all(math.isfinite(v) for v in [point, *interval, evidence, editorial_abs, haar, editorial_axis, *fits])
            and all(-2. <= v <= 1. for v in [point, *interval, haar, editorial_axis, *fits])
            and -1. <= evidence <= 1. and 0. <= editorial_abs <= 1.,
            "signed cosine endpoint summary is outside its registered bounds")
    require(close(evidence - editorial_abs, point) and close(fmean(fits), point),
            "the signed endpoint does not reproduce from its terms or fit means")
    for aggregate_key, cell_key in (
        ("endpoint_mean", "evidence_axis_score"),
        ("endpoint_mean_evidence_cosine", "evidence_axis_evidence_cosine"),
        ("endpoint_mean_absolute_editorial_cosine", "evidence_axis_absolute_editorial_cosine"),
        ("endpoint_haar_mean_score", "haar_mean_score"),
        ("endpoint_editorial_axis_score", "editorial_axis_score"),
    ):
        require(close(held[aggregate_key], fmean(held["cells"][cell][cell_key] for cell in endpoint)),
                "published endpoint control or term does not agree with its six state cells")
    for fit, score in zip(FITS, fits, strict=True):
        require(close(score, fmean(held["cells"][f"{fit}/{arm}/256"]["evidence_axis_score"] for arm in ARMS)),
                "a plotted fixed-fit mark does not agree with the two endpoint arms")
    flags = {"above_matched_haar_mean": point > haar, "above_trained_editorial_axis": point > editorial_axis,
             "all_three_fits_positive": all(score > 0. for score in fits),
             "paired_lower_bound_positive": interval[0] > 0., "point_at_least_0_05": point >= TARGET}
    require(flags == value["decision_components"] and all(flags.values()) is value["development_direction_gate"],
            "the registered signed development decision is inconsistent")

    energy = {}
    for rank in ("4", "8"):
        pairs = []
        for cell in endpoint:
            row = held["ranks"][cell][rank]
            e, n = row["mean_evidence_energy"], row["mean_editorial_energy"]
            require(row["test_articles"] == ARTICLES and 0. <= e <= 1. and 0. <= n <= 1.
                    and close(e - n, row["evidence_minus_editorial"]), "rank capture does not cover the complete paired endpoint")
            pairs.append((e, n))
        energy[rank] = tuple(fmean(series) for series in zip(*pairs, strict=True))
    return {"point": point, "interval": interval, "evidence": evidence, "editorial_abs": editorial_abs, "haar": haar,
            "editorial_axis": editorial_axis, "fits": fits, "energy": energy}


def signed(value):
    return f"{value:+.3f}".replace("-", "\N{MINUS SIGN}")


def draw(data, prefix):
    title = "Shared write subspaces captured both contrasts"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.6, "text.color": INK, "axes.labelcolor": INK,
                         "axes.linewidth": .65, "pdf.fonttype": 42, "figure.facecolor": "white", "axes.unicode_minus": True}):
        figure, (signed_axis, capture) = plt.subplots(1, 2, figsize=(8.65, 4.2), gridspec_kw={"width_ratios": (1.33, 1.)})
        figure.subplots_adjust(left=.193, right=.970, bottom=.248, top=.772, wspace=.36)
        figure.text(.047, .951, title, fontsize=15.8, weight="bold", va="top")
        figure.text(.047, .865, "Natural Questions, 52 development articles, checkpoint update 256",
                    color=MUTED, fontsize=10.2, va="top")

        signed_axis.set_title("A   Signed cross-fit score", loc="left", fontsize=11, weight="bold", pad=8)
        labels = ("Pooled", *(f"Fit {seed}" for seed in FITS), "Matched Haar mean", "Editorial axis")
        rows = (0, 1, 2, 3, 4.25, 5.25)
        signed_axis.set_yticks(rows, labels=labels)
        signed_axis.set_ylim(5.77, -.61)
        signed_axis.set_xlim(-.59, .158)
        signed_axis.set_xticks((-.5, -.4, -.3, -.2, -.1, 0., .1))
        signed_axis.grid(axis="x", linewidth=.7, color=GRID, zorder=0)
        signed_axis.axvline(0., color="#a9b6bc", linewidth=1., zorder=1)
        signed_axis.axvline(TARGET, color=TARGET_COLOR, linewidth=1.05, linestyle=(0, (3, 2)), zorder=1)
        signed_axis.text(TARGET + .008, -.43, "+0.05\ntarget", ha="left", va="top", fontsize=7.8, color=TARGET_COLOR)
        lo, hi = data["interval"]
        signed_axis.errorbar(data["point"], rows[0], xerr=[[data["point"] - lo], [hi - data["point"]]], fmt="o",
                             color=EVIDENCE, capsize=3.2, elinewidth=1.5, markeredgewidth=1., markersize=6.8, zorder=3)
        signed_axis.text(hi + .018, rows[0], signed(data["point"]), va="center", fontsize=9.2, weight="bold", color=EVIDENCE)
        for y, score in zip(rows[1:4], data["fits"], strict=True):
            signed_axis.scatter(score, y, marker="o", s=24, color=EVIDENCE, zorder=3)
            signed_axis.text(score + .015, y, signed(score), va="center", fontsize=8.6, color=INK)
        for y, key, color, marker in ((rows[4], "haar", HAAR, "s"), (rows[5], "editorial_axis", EDITORIAL, "D")):
            score = data[key]
            signed_axis.scatter(score, y, marker=marker, s=34, facecolors="white", edgecolors=color, linewidths=1.25, zorder=3)
            signed_axis.text(score + .016, y, signed(score), va="center", fontsize=8.6, color=color)
        signed_axis.set_xlabel("Signed score (cosine units)", labelpad=7)

        capture.set_title("B   Unsigned cross-fit capture", loc="left", fontsize=11, weight="bold", pad=8)
        offsets = (-.145, .145)
        for rank_i, (rank, pair) in enumerate(data["energy"].items()):
            for role, (score, offset, color) in enumerate(zip(pair, offsets, (EVIDENCE, EDITORIAL), strict=True)):
                y = rank_i + offset
                label = ("Evidence", "Editorial")[role] if rank_i == 0 else None
                capture.barh(y, score, height=.21, color=color, label=label, zorder=2)
                capture.text(score + .022, y, f"{score:.1%}", ha="left", va="center", color=color,
                             fontsize=9.1, weight="bold")
        capture.set_xlim(0., 1.10)
        capture.set_ylim(1.83, -.57)
        capture.set_yticks((0, 1), labels=("Rank 4", "Rank 8"))
        capture.set_xticks((0., .25, .50, .75, 1.))
        capture.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        capture.grid(axis="x", linewidth=.7, color=GRID, zorder=0)
        capture.set_xlabel("Squared energy captured", labelpad=7)
        capture.legend(loc="lower left", bbox_to_anchor=(0., .065), frameon=False, ncols=2,
                       handlelength=1.25, columnspacing=1.2, fontsize=8.7)

        for axis in (signed_axis, capture):
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color(GRID)
            axis.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=8.8, pad=6)

        figure.text(.047, .117,
                    f"Pooled 95% CI [{signed(lo)}, {signed(hi)}]. Evidence cosine {signed(data['evidence'])} and "
                    f"absolute editorial cosine {data['editorial_abs']:.3f}.",
                    fontsize=8.6, color=INK)
        figure.text(.047, .050, "Both panels hold out article families and recipient fits. The pooled interval uses a paired refit bootstrap.",
                    fontsize=8.1, color=MUTED)

        figure.savefig(prefix.with_suffix(".png"), dpi=300, metadata={
            "Title": title, "Description": f"Verified results SHA-256: {SOURCE_SHA256}"})
        figure.savefig(prefix.with_suffix(".pdf"), metadata={
            "Title": title, "Subject": f"Verified results SHA-256: {SOURCE_SHA256}", "CreationDate": None, "ModDate": None})
        plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    draw(read_receipt(args.receipt, args.sha256), args.output_prefix)
