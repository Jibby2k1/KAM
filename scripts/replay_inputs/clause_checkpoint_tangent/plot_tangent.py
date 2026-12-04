"""Plot the verified generated covariance checkpoint tangent diagnostic."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SHA = "dd839f2fa27e0b8928d87e11d84a2d09bb923e742d3e0fa4908b4e669a25cebe"
AGES = ("0", "128", "512", "2048", "8192")
SEEDS = tuple(map(str, range(731531, 731543)))
SERIES = (
    ("full", "readout", "Learned readout basis only", "#287070", "o", "--"),
    ("full", "total", "Trainable factors, full tangent", "#192941", "o", "-"),
    ("frozen_factors", "total", "Frozen factors", "#a65b20", "s", "-"),
    ("direct_matrix", "total", "Direct matrix", "#596675", "D", ":"),
)


def check(condition, problem):
    if not condition:
        raise ValueError(problem)


def read_result(path):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == SHA, "safe input digest differs")
    result = json.loads(raw)
    check(tuple(map(str, result["fixed_seeds"])) == SEEDS
          and result["held_roles_opened"] is False and result["archived_checkpoints_checked"] == 288
          and result["represented_matrix_dimension"] == 16, "checkpoint readout scope differs")
    cells = result["fixed_fit_geometry"]["0.045"]
    curves = {}
    for arm, term, *_ in SERIES:
        family = np.array([[cells[seed][age][arm][term]["enrichment"] for age in AGES] for seed in SEEDS])
        reduced = result["curves"]["0.045"]
        check(np.isfinite(family).all()
              and np.allclose(family.mean(0), [reduced[age][arm][term]["enrichment"]["mean"] for age in AGES]),
              "checkpoint curve did not reaggregate from independent fit entries")
        curves[arm, term] = family
    full = curves["full", "total"][:, 2]
    readout = curves["full", "readout"][:, 2]
    frozen = curves["frozen_factors", "total"][:, 2]
    gains = [readout - frozen, full - readout, full - frozen]
    primary = result["primary"]
    check(np.allclose(gains[0] + gains[1], gains[2])
          and np.allclose(gains[2], [primary["by_fixed_fit"][seed] for seed in SEEDS])
          and len(gains[2]) == 12 and sum(gains[2] > 0) == 12 and primary["screen_positive"],
          "512-label paired screen or decomposition differs")
    return curves, gains, primary


def plot(curves, gains, primary):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#758297", "text.color": "#182333", "axes.labelcolor": "#243145",
        "xtick.color": "#3e4960", "ytick.color": "#3e4960",
        "pdf.fonttype": 42,
    })
    fig, (curve, change) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.18, 1.]})
    fig.subplots_adjust(left=.083, right=.98, top=.748, bottom=.239, wspace=.39)
    fig.text(.076, .944, "Learning the covariance direction", fontsize=20, fontweight="bold", va="top")
    fig.text(.076, .875, "Generated clause task · 12 fixed fits · selected learning rate 0.045",
             color="#47576c", fontsize=10.5, va="top")

    x = np.arange(len(AGES))
    for arm, term, legend, hue, marker, style in SERIES:
        values = curves[arm, term]
        curve.fill_between(x, values.min(0), values.max(0), color=hue, alpha=.10, linewidth=0)
        curve.plot(x, values.mean(0), label=legend, color=hue, marker=marker, linestyle=style,
                   linewidth=1.9, markersize=4.5)
    curve.set_title("A   Sensitivity along the known teacher", loc="left", fontweight="bold", pad=9)
    curve.set_ylabel("Teacher enrichment  (isotropic = 1)")
    curve.set_xticks(x, ("0", "128", "512", "2,048", "8,192"))
    curve.set_xlabel("Distinct training labels")
    curve.set_ylim(0., 16.5)
    curve.set_yticks((0, 4, 8, 12, 16))
    curve.grid(axis="y", color="#dce3eb", linewidth=.6)
    curve.set_axisbelow(True)
    curve.legend(loc="upper left", facecolor="white", edgecolor="white",
                 framealpha=.94, borderpad=.33, handlelength=2.0, fontsize=8.2)

    ys = np.array([2., 1., 0.])
    ylabels = ("Changed\nreadout basis", "Adding\nfactor updates", "Net full−frozen")
    colors = ("#287070", "#874f30", "#192941")
    for pos, label, values, color in zip(ys, ylabels, gains, colors, strict=True):
        estimate = float(values.mean())
        low, high = float(min(values)), float(max(values))
        change.hlines(pos, low, high, color=color, lw=2)
        change.plot([low, high], [pos, pos], "|", ms=8, color=color)
        change.plot(estimate, pos, "o", color=color, ms=7, zorder=4)
        change.text(estimate, pos + .19, f"{estimate:+.2f}", va="bottom", ha="center", fontweight="bold")
    change.axvline(0., color="#596675", linewidth=1.)
    change.set_title("B   Paired difference at 512 labels", loc="left", fontweight="bold", pad=9)
    change.set_xlabel("Change in normalized teacher enrichment")
    change.set_yticks(ys, ylabels)
    change.set_ylim(-.45, 2.55)
    change.set_xlim(-3.65, 8.4)
    change.set_xticks((-3, 0, 3, 6, 8))
    change.grid(axis="x", color="#dce3eb", linewidth=.6)
    change.set_axisbelow(True)
    interval = primary["interval95_fixed_fit_resampling_descriptive"]
    fig.text(.076, .086, f"Shading and bars show fit ranges. Net paired 95% descriptive interval [{interval[0]:.2f}, {interval[1]:.2f}].",
             fontsize=9, color="#47576c", va="bottom")
    fig.text(.076, .048, "Scope: Euclidean parameter tangent in saved coordinates on a generated task.",
             fontsize=9, color="#47576c", va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--safe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for suffix in (".png", ".pdf"):
        check(not args.out.with_suffix(suffix).exists(), "figure output already exists")
    figure = plot(*read_result(args.safe))
    time = datetime(2026, 12, 4, tzinfo=timezone.utc)
    figure.savefig(args.out.with_suffix(".png"), dpi=180, facecolor="white",
                   metadata={"Software": "KAM reproducible checkpoint diagnostic"})
    figure.savefig(args.out.with_suffix(".pdf"), facecolor="white",
                   metadata={"Title": "Learning the covariance direction", "Creator": "KAM research",
                             "CreationDate": time, "ModDate": time})
    plt.close(figure)


if __name__ == "__main__":
    main()
