"""Plot the authenticated covariance AdamW training-trajectory replay."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RECEIPT = "ac04006e43ead4dd265e3b64604bf56d2afeb61813c5607745b69c4f421b1b72"
PROSPECT = "99700f0c75f7b125f11db0b755786608c84fdfb906689e91501ff4d4686723b3"
FITS = tuple(map(str, range(731531, 731543)))
WINDOWS = ("0_to_128", "128_to_512", "512_to_2048", "2048_to_8192")
STEPS = (4, 12, 48, 192)
LABELS = ("0–128", "128–512", "512–2,048", "2,048–8,192")
TEACHER_WINDOW = "128_to_512"
ARMS = {
    "full": ("Trained factors", "#192941", "o", "-"),
    "frozen_factors": ("Frozen factors", "#a65b20", "s", "-"),
    "direct_matrix": ("Direct matrix", "#287070", "D", "--"),
}


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def read_receipt(path):
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    check(sha256(data).hexdigest() == RECEIPT, "result bytes differ from the approved safe receipt")
    result = json.loads(data)
    check(result["study"] == "kam-generated-clause-covariance-adamw-trajectory-v1"
          and result["prospect_sha256"] == PROSPECT and tuple(map(str, result["fixed_seeds"])) == FITS
          and result["training_panels_digest_exact"] == 12 and result["checkpoint_serialization_byte_exact"] == 144
          and result["checkpoint_tensor_and_layout_exact"] == 144 and result["total_native_updates"] == 9216
          and result["runtime"]["rate"] == .045 and result["held_roles_opened"] is False,
          "the registered replay identity or scope differs")
    fits = result["fixed_fit_windows"]
    pooled = result["pooled_fixed_fit_windows"]
    check(set(fits) == set(FITS) and set(pooled) == set(ARMS), "the fixed-fit or model inventory changed")

    def summarize(arm, window, metric):
        count = STEPS[WINDOWS.index(window)]
        check(all(set(fits[seed][arm]["windows"]) == set(WINDOWS) for seed in FITS), "fixed exposure windows changed")
        values = [fits[seed][arm]["windows"][window]["metrics"][metric] for seed in FITS]
        check(all(x["defined_steps"] == count for x in values), "a plotted fit has missing cosine observations")
        values = np.array([x["mean"] for x in values])
        stored = pooled[arm][window]["metrics"][metric]
        check(np.isfinite(values).all() and np.max(np.abs(values)) <= 1.
              and stored["defined_fits"] == len(FITS) and stored["defined_steps"] == len(FITS) * count
              and np.allclose([values.mean(), values.min(), values.max()],
                              [stored["fixed_fit_mean"], stored["min_fit_mean"], stored["max_fit_mean"]],
                              rtol=1e-13, atol=1e-13), "the plotted cosine failed fixed-fit reaggregation")
        return [values.mean(), values.min(), values.max()]

    by_window = {arm: np.array([summarize(arm, window, "euclidean_cosine") for window in WINDOWS])
                 for arm in ARMS}
    differential = np.array([summarize("full", window, "actual_linearized_step_cosine") for window in WINDOWS])
    teacher = {arm: tuple(summarize(arm, TEACHER_WINDOW, metric)
                          for metric in ("euclidean_teacher_cosine", "actual_teacher_cosine"))
               for arm in ARMS}
    return by_window, differential, teacher


def plot(by_window, differential, teacher):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10., "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#758297", "text.color": "#182333", "axes.labelcolor": "#243145",
        "xtick.color": "#3e4960", "ytick.color": "#3e4960", "pdf.fonttype": 42,
    })
    fig, (curve, teacher_ax) = plt.subplots(1, 2, figsize=(11.5, 4.75),
                                           gridspec_kw={"width_ratios": [1.34, 1.]})
    fig.subplots_adjust(left=.083, right=.98, top=.751, bottom=.245, wspace=.43)
    fig.text(.076, .947, "How well does the gradient predict the update?", fontsize=19, fontweight="bold", va="top")
    fig.text(.076, .874, "Exact AdamW replay on the original generated training stream · 12 fixed fits",
             color="#47576c", fontsize=10.5, va="top")

    x = np.arange(len(WINDOWS))
    curve.axvspan(.52, 1.48, color="#d8e5ee", alpha=.46, zorder=0, linewidth=0)
    curve.set_title("A   Agreement with the realized move", loc="left", fontweight="bold", pad=8)
    curve.set_ylabel("Cosine to realized matrix update")
    curve.set_xticks(x, LABELS)
    curve.set_xlabel("Distinct training labels (window)")
    curve.set_xlim(-.14, 3.15)
    curve.set_ylim(.08, 1.045)
    curve.set_yticks((.2, .4, .6, .8, 1.))
    curve.grid(axis="y", color="#dde5ed", linewidth=.65)
    curve.set_axisbelow(True)

    for arm, (name, color, marker, style) in ARMS.items():
        mean, low, high = by_window[arm].T
        curve.fill_between(x, low, high, color=color, alpha=.12, linewidth=0)
        curve.plot(x, mean, color=color, linestyle=style, marker=marker, markersize=4.2, lw=1.95, label=name)
    mean, low, high = differential.T
    curve.fill_between(x, low, high, color="#6e537d", alpha=.12, linewidth=0)
    curve.plot(x, mean, color="#6e537d", linestyle=":", marker="^", markersize=4.5, lw=1.9,
               label="_nolegend_")
    curve.text(1.5, 1.013, "Trained factors · differential of actual step", ha="center", va="bottom",
               color="#6e537d", fontsize=8.2)
    curve.legend(loc="lower left", facecolor="white", edgecolor="white", framealpha=.96,
                 title="Raw-gradient predictions", title_fontsize=7.9, fontsize=8.1,
                 borderpad=.38, handlelength=2.4, ncols=2, columnspacing=1.05, labelspacing=.48)

    teacher_ax.set_title("B   Alignment with the teacher", loc="left", fontweight="bold", pad=8)
    teacher_ax.set_xlabel("Cosine to the known teacher direction")
    teacher_ax.set_yticks((2., 1., 0.), tuple(item[0] for item in ARMS.values()))
    teacher_ax.set_xticks((0., .25, .50, .75, 1.))
    teacher_ax.set_xlim(-.02, 1.02)
    teacher_ax.set_ylim(-.49, 2.70)
    teacher_ax.grid(axis="x", color="#dde5ed", linewidth=.65)
    teacher_ax.set_axisbelow(True)

    for ypos, arm in zip((2., 1., 0.), ARMS, strict=True):
        color = ARMS[arm][1]
        prediction, actual = teacher[arm]
        teacher_ax.plot([prediction[0], actual[0]], [ypos - .10, ypos + .10], color=color, lw=1., alpha=.63)
        for rows, pos, solid in ((prediction, ypos - .10, False), (actual, ypos + .10, True)):
            avg, low, high = rows
            teacher_ax.hlines(pos, low, high, color=color, lw=1.5, alpha=.78)
            teacher_ax.plot([low, high], [pos, pos], "|", color=color, ms=6)
            teacher_ax.plot(avg, pos, "o" if solid else "s", mfc=color if solid else "white",
                            mec=color, ms=6., zorder=4)
            ytext = pos + (.11 if solid else -.12)
            teacher_ax.text(avg, ytext, f"{avg:.2f}", color=color, size=8., ha="center",
                            va="bottom" if solid else "top")

    handles = [plt.Line2D([], [], marker="o", color="#46536b", linestyle="none", label="Actual AdamW move"),
               plt.Line2D([], [], marker="s", color="#46536b", linestyle="none", markerfacecolor="white",
                          label="Raw-gradient prediction")]
    teacher_ax.legend(handles=handles, loc="upper left", title="128–512 training labels", title_fontsize=8,
                      fontsize=8, frameon=False, borderpad=.35, labelspacing=.5, ncols=1)
    fig.text(.076, .085, "Lines and markers show equally weighted fit means. Shading and bars show the range across 12 fits.",
             fontsize=9, color="#47576c", va="bottom")
    fig.text(.076, .048, "Raw gradient and actual-step differential use the same saved parameter coordinates.",
             fontsize=9, color="#47576c", va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--safe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for suffix in (".png", ".pdf"):
        check(not args.out.with_suffix(suffix).exists(), "output already exists")
    fig = plot(*read_receipt(args.safe))
    timestamp = datetime(2026, 12, 4, tzinfo=timezone.utc)
    fig.savefig(args.out.with_suffix(".png"), dpi=180, facecolor="white",
                metadata={"Software": "KAM reproducible AdamW trajectory analysis"})
    fig.savefig(args.out.with_suffix(".pdf"), facecolor="white",
                metadata={"Title": "How well does the gradient predict the update?",
                          "Creator": "KAM research", "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(fig)


if __name__ == "__main__":
    main()
