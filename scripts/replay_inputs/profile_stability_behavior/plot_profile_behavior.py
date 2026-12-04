"""Plot the three preregistered endpoints from the released temporal prediction aggregate."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


RECEIPT_SHA256 = "e5dc55b91c01937c3e2c36137adb52cd18fd44259e2941fdc50907550fc1bf50"
PROTOCOL_SHA256 = "47178925125d7128fe29da303469ec3634e1fa4090ab91cdd4228c913206decc"
SCREEN_PERCENT = 2.0
TITLE = "Does connectivity settling improve prediction?"
INK = "#132f3e"
MUTED = "#46606b"
LINES = "#dce6ec"
RULE = "#274756"
SCREEN_COLOR = "#8c542b"
DISPLAY = (
    ("worst_margin_change_192_256", "Strict mirrored margin", "Primary", "#087460", "o"),
    ("gold_minus_null_top4_hit_change_192_256", "Gold-minus-null top-four hits", "Proximal", "#176489", "s"),
    ("abs_letter_bias_change_192_256", "Absolute letter preference", "Negative control", "#596572", "D"),
)
DESCRIPTIVE = "signed_letter_bias_change_192_256"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def read_release(path, expected):
    require(type(expected) is str and re.fullmatch(r"[0-9a-f]{64}", expected) is not None,
            "an independently specified SHA-256 is required")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "safe result bytes differ from their verified pin")
    result = json.loads(raw)
    require(result["protocol_sha256"] == PROTOCOL_SHA256
            and result["families"] == 148 and result["families_by_fold"] == [74, 74],
            "held source or frozen prediction protocol differs")
    endpoints = result["endpoints"]
    require(set(endpoints) == {name for name, *_ in DISPLAY} | {DESCRIPTIVE}, "endpoint inventory differs")
    decisions = ("primary_margin_increment", "proximal_incidence_increment",
                 "negative_control_letter_preference_increment")
    require(all(type(result[key]) is bool for key in decisions), "expected exact frozen decisions")
    rows = []
    for (name, label, role, color, shape), decision in zip(DISPLAY, decisions, strict=True):
        outcome = endpoints[name]
        point = outcome["relative_improvement"]
        bounds = outcome["pointwise_95_interval"]
        base, enhanced = outcome["base_mse"], outcome["augmented_mse"]
        require(outcome["status"] == "estimated" and finite(point) and type(bounds) is list and len(bounds) == 2
                and all(finite(value) for value in bounds) and bounds[0] <= point <= bounds[1]
                and finite(base) and finite(enhanced) and base > 0 and enhanced >= 0
                and math.isclose(point, (base - enhanced) / base, rel_tol=1e-12, abs_tol=1e-14)
                and outcome["material_positive_increment"] is result[decision],
                "estimated effect, paired interval, or frozen decision differs")
        rows.append((label, role, color, shape, 100 * point, 100 * bounds[0], 100 * bounds[1]))
    return rows


def signed(value, precision=2):
    return f"{value:+.{precision}f}".replace("-", "−")


def axis_value(value, _position):
    if value == 0:
        return "0"
    return f"{value:+g}".replace("-", "−")


def draw(rows):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "pdf.fonttype": 42,
        "pdf.compression": 6,
    })
    figure = plt.figure(figsize=(9.4, 3.65), facecolor="white")
    axes = figure.add_axes((.327, .234, .447, .522))
    figure.text(.035, .932, TITLE, fontsize=18, fontweight="bold", va="center")
    figure.text(.035, .854, "Fit on 138 HotpotQA families  •  Assessed on 148 independent unlinked 2Wiki families",
                fontsize=10.25, color=MUTED, va="center")

    axes.axvspan(SCREEN_PERCENT, 2.25, color="#f8efe6", zorder=0)
    axes.set_xlim(-1.30, 2.25)
    axes.set_ylim(-.57, 2.61)
    axes.xaxis.set_major_locator(FixedLocator([-1, -.5, 0, .5, 1, 1.5, 2]))
    axes.xaxis.set_major_formatter(FuncFormatter(axis_value))
    axes.grid(axis="x", color=LINES, linewidth=.65, zorder=0)
    axes.tick_params(axis="x", colors=MUTED, length=0, pad=5, labelsize=9.25)
    axes.set_yticks([])
    axes.axvline(0, color=RULE, linewidth=1.0, zorder=2)
    axes.axvline(SCREEN_PERCENT, color=SCREEN_COLOR, linewidth=1.45, linestyle=(0, (4, 3)), zorder=3)
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.spines["bottom"].set_visible(True)
    axes.spines["bottom"].set_color(LINES)
    axes.annotate("+2% screen", xy=(SCREEN_PERCENT, 1), xycoords=("data", "axes fraction"),
                  xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                  color=SCREEN_COLOR, fontsize=9, fontweight="bold")

    figure.text(.806, .777, "Estimate [95% interval]", color=MUTED, fontsize=9, va="bottom")
    for j, (label, role, color, marker, value, lower, upper) in enumerate(rows):
        y = 2 - j
        relative_y = axes.get_position().y0 + (y - axes.get_ylim()[0]) / (axes.get_ylim()[1] - axes.get_ylim()[0]) * axes.get_position().height
        figure.text(.035, relative_y + .021, label, fontsize=11.5, fontweight="bold", va="center")
        figure.text(.035, relative_y - .028, role, fontsize=9, color=MUTED, va="center")
        axes.errorbar(value, y, xerr=[[value - lower], [upper - value]], fmt=marker, color=color,
                      ecolor=color, markersize=6, elinewidth=2.1, capsize=4, capthick=1.45,
                      markeredgewidth=.8, markeredgecolor="white", zorder=5)
        figure.text(.806, relative_y, f"{signed(value)} [{signed(lower)}, {signed(upper)}]",
                    fontsize=10.25, color=INK, va="center")

    axes.set_xlabel("Relative reduction in held mean squared error (%)", fontsize=11, labelpad=7)
    figure.text(.035, .076, "Targets are changes from update 192 to 256. Paired intervals resample whole families within folds.",
                color=MUTED, fontsize=8.3, va="center")
    figure.text(.035, .041, "The feature graph and fitted predictions stay fixed during resampling.",
                color=MUTED, fontsize=8.3, va="center")
    return figure


def save(figure, prefix):
    constant_date = datetime(2026, 12, 4, tzinfo=timezone.utc)
    figure.savefig(prefix.with_suffix(".png"), dpi=240,
                   metadata={"Title": TITLE, "Software": "Matplotlib publication figure"})
    figure.savefig(prefix.with_suffix(".pdf"), metadata={
        "Title": TITLE, "Subject": "Cross-source forecast of model changes from update 192 to 256",
        "Creator": "KAM research", "CreationDate": constant_date, "ModDate": constant_date,
    })
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", default=RECEIPT_SHA256)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    save(draw(read_release(args.receipt, args.receipt_sha256)), args.output)


if __name__ == "__main__":
    main()
