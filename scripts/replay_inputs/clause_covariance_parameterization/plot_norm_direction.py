"""Figure for the pinned generated clause covariance norm-exchange receipt."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


PIN = "e11ce55bc78cb264785f7df9f7d68613bd14ee2ec6a4c9bd1e6750b21eb52a77"
PROTOCOL = "78652cacb0ae42274f7ae8619f407c4d9d22be0c799f596de56a12b2c4ebb9e8"
AGES = (128, 512, 2048, 8192)
MODES = (("selected", "Development-selected rate 0.045"), ("common_0p015", "Fixed rate 0.015"))
FITS = tuple(range(731531, 731543))
ARMS = ("full", "frozen_factors", "direct_matrix")
ARM_STYLE = {
    "full": ("Full", "#243e58", "o"),
    "frozen_factors": ("Frozen factors", "#a44e27", "s"),
    "direct_matrix": ("Direct matrix", "#087c84", "D"),
}
NORM, RESIDUAL = "#db9a4b", "#087f81"
INK, MUTED, GRID = "#172a35", "#4a6574", "#dce6e9"
STAMP = datetime(2026, 12, 4, tzinfo=timezone.utc)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(path):
    contents = path.read_bytes()
    require(sha256(contents).hexdigest() == PIN, "wrong sealed norm-direction result")
    data = json.loads(contents)
    require(data["study"] == "kam-clause-parameterization-gain-direction-v1"
            and data["phase"] == "diagnostic-aggregate" and data["protocol_sha256"] == PROTOCOL
            and tuple(data["ages"]) == AGES and tuple(data["fits"]) == FITS
            and data["families_per_fit_and_length"] == 1024
            and data["selected_rates"] == dict.fromkeys(ARMS, .045) and data["common_rate"] == .015,
            "frozen fits, learning rates or generated layout changed")
    result = {}
    families = len(FITS) * 3 * 1024
    for mode, _ in MODES:
        bundle = data["aggregates"][mode]
        target = bundle["roles"]["unseen"]
        early = target["early_equal_age_mean_accuracy_differences"]["pooled"]
        contrasts = {}
        for arm in ARMS[1:]:
            # Independently reconstruct the three steps of the frozen norm exchange
            # from integer paired accuracies at each registered early checkpoint.
            gap, gain, residual = [], [], []
            for age in AGES[:3]:
                row = target["checkpoints"][str(age)]["pooled"]
                records = row["arm_readouts"]
                require(row["fixed_fits"] == len(FITS) and row["families"] == families
                        and row["contrasts"][arm]["exchange_defined_fits"] == len(FITS)
                        and all(records[key]["native_fp64_disagreements"]["exact_strict_parity"] for key in (arm, "full")),
                        "some fixed-pair checkpoint lacks integer strict parity or scope")
                native_full = records["full"]["native_full_readout"]["strict_correct"]
                native_alt = records[arm]["native_full_readout"]["strict_correct"]
                borrowed = records[arm]["borrowed_norm_with_stock"]["full"]
                require(borrowed["defined_fits"] == len(FITS)
                        and type(borrowed["strict_correct"]) is int, "borrowed full norm is incomplete")
                k = borrowed["strict_correct"]
                gap.append((native_full - native_alt) / families)
                gain.append((k - native_alt) / families)
                residual.append((native_full - k) / families)
            expected = tuple(early[arm][key] for key in (
                "native_full_minus_alternative_strict",
                "alternative_borrows_full_norm_delta",
                "remaining_full_direction_advantage_at_full_norm",
            ))
            actual = tuple(math.fsum(samples) / len(samples) for samples in (gap, gain, residual))
            require(all(math.isclose(a, b, abs_tol=1e-14) for a, b in zip(actual, expected, strict=True))
                    and math.isclose(actual[0], actual[1] + actual[2], abs_tol=1e-14)
                    and all(x > 0 for x in actual), "unsupported directional decomposition")
            contrasts[arm] = tuple(100 * v for v in actual)

        geometry = {arm: [] for arm in ARMS}
        for age in AGES:
            for arm in ARMS:
                row = bundle["geometry_by_age"][str(age)][arm]["signed_teacher_cosine"]
                require(row["finite_fits"] == len(FITS) and -1 <= row["min"] <= row["mean"] <= row["max"] <= 1,
                        "invalid represented-matrix teacher cosine")
                geometry[arm].append(row["mean"])
        result[mode] = contrasts, geometry
    return result


def axis_style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, pad=7, colors=MUTED, labelsize=9.5)
    axis.set_axisbelow(True)


def decomposition(axis, contrasts, rate, show_roles):
    axis_style(axis)
    axis.grid(axis="x", color=GRID, linewidth=.85)
    axis.set(xlim=(0, 11.8), ylim=(-.59, 1.42), xticks=range(0, 11, 2),
             xlabel="Full arm’s early accuracy lead (percentage points)")
    axis.xaxis.label.set_color(MUTED)
    axis.xaxis.label.set_size(9.6)
    axis.set_yticks([1, 0], [ARM_STYLE[arm][0] if show_roles else "" for arm in ARMS[1:]])
    axis.set_title(rate, loc="left", color=INK, fontsize=12.2, fontweight="bold", pad=14)
    for y, arm in zip((1, 0), ARMS[1:], strict=True):
        total, mag, score = contrasts[arm]
        axis.barh(y, mag, height=.34, color=NORM, zorder=3)
        axis.barh(y, score, left=mag, height=.34, color=RESIDUAL, zorder=3)
        axis.text(total + .17, y, f"+{total:.2f}", va="center", color=INK,
                  fontsize=10.0, fontweight="bold", clip_on=False)
        axis.text(0, y - .34, f"+{mag:.2f} borrowed norm  ·  +{score:.2f} at equal norm",
                  va="center", color=MUTED, fontsize=9.5, clip_on=False)


def trajectory(axis, geometry, show_axis):
    axis_style(axis)
    axis.grid(axis="y", color=GRID, linewidth=.85)
    axis.set(xlim=(-.08, 3.08), ylim=(.59, 1.025), xticks=range(len(AGES)),
             xticklabels=[f"{age:,}" for age in AGES], yticks=[.6, .7, .8, .9, 1.],
             xlabel="Training families seen")
    if show_axis:
        axis.set_ylabel("Cosine with teacher", color=MUTED, labelpad=12, fontsize=9.8)
    else:
        axis.tick_params(labelleft=False)
    axis.xaxis.label.set_color(MUTED)
    axis.xaxis.label.set_size(9.6)
    for arm in ARMS:
        _, color, marker = ARM_STYLE[arm]
        axis.plot(range(len(AGES)), geometry[arm], color=color, linewidth=2.1, marker=marker,
                  markerfacecolor="white", markeredgewidth=1.45, markersize=5.4, clip_on=False)


def build(figure_path, data):
    with plt.rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": True, "pdf.fonttype": 42,
                         "savefig.facecolor": "white", "savefig.dpi": 220}):
        fig = plt.figure(figsize=(12, 7.1), facecolor="white")
        fig.text(.075, .943, "Most of the frozen-factor gap remains at equal norm", fontsize=23, fontweight="bold", color=INK)
        fig.text(.075, .902, "Generated covariance task · strict accuracy on unseen lengths · 12 matched fits", fontsize=11.3, color=MUTED)
        keys = [Patch(facecolor=NORM, label="Alternative borrows the full arm’s norm"),
                Patch(facecolor=RESIDUAL, label="Full arm’s remaining lead at equal norm")]
        fig.legend(handles=keys, loc="center left", bbox_to_anchor=(.066, .851), ncol=2,
                   frameon=False, labelcolor=MUTED, fontsize=10.2, handlelength=1.23, columnspacing=2.2)
        upper = fig.add_gridspec(1, 2, left=.17, right=.941, bottom=.53, top=.775, wspace=.21)
        lower = fig.add_gridspec(1, 2, left=.17, right=.941, bottom=.145, top=.37, wspace=.21)

        fig.text(.075, .433, "Direction of the learned score matrix", fontsize=15, fontweight="bold", color=INK)
        linekeys = [Line2D([], [], color=color, marker=marker, markerfacecolor="white", markeredgewidth=1.4,
                           linewidth=2.0, label=label, markersize=5.2)
                    for label, color, marker in ARM_STYLE.values()]
        fig.legend(handles=linekeys, loc="center left", bbox_to_anchor=(.561, .439), ncol=3,
                   frameon=False, labelcolor=MUTED, fontsize=9.4, handlelength=1.5, columnspacing=1.35)
        for column, (mode, rate) in enumerate(MODES):
            bars, angle = data[mode]
            decomposition(fig.add_subplot(upper[0, column]), bars, rate, column == 0)
            trajectory(fig.add_subplot(lower[0, column]), angle, column == 0)
        fig.text(.075, .057, "Early lead averages checkpoints at 128, 512 and 2,048 training families. Strict accuracy requires both layouts.",
                 fontsize=9.2, color=MUTED)
        fig.text(.075, .033, "The exchange holds the stock score fixed. Values round independently. Trajectories are means over the same fixed fits.",
                 fontsize=9.2, color=MUTED)
        fig.savefig(figure_path.with_suffix(".png"), metadata={"Software": "Matplotlib"})
        fig.savefig(figure_path.with_suffix(".pdf"), metadata={"Creator": "KAM research", "Title": "Clause norm and score direction",
                                                               "CreationDate": STAMP, "ModDate": STAMP})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--receipt", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    build(args.output, decode(args.receipt))


if __name__ == "__main__":
    main()
