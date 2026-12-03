"""Plot the archived matched WikiSQL donor-order contrasts and agreements."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SOURCE_SHA256 = "99b535ab1815e6da3e75fcd147c9944f866021e3aeac5e38e0ae3d81ea9d8d2c"
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"
TEAL = "#217357"
PURPLE = "#8556a0"
BLUE = "#4574a3"
OCHRE = "#aa751d"
CONTRASTS = (
    ("same_order_recipient_signed", "Same answer order", TEAL),
    ("opposite_order_recipient_signed", "Opposite answer order", PURPLE),
)
AGREEMENTS = (
    ("follows_donor_flash_choice", "Actual Flash donor choice", PURPLE),
    ("follows_donor_letter", "Expected donor letter", BLUE),
    ("follows_remapped_value", "Donor value in recipient’s order", OCHRE),
)


def read(source):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The supplied donor-order aggregate differs from the frozen receipt")
    result = json.loads(raw)
    if (result["protocol"] != "kam-wikisql-strict-donor-order-v1" or result["paired_components"] != 48
            or len(result["seeds"]) != 3 or result["bootstrap"]["draws"] != 10_000
            or result["exact_stock_and_same_world_patch_replay"] is not True):
        raise ValueError("Unexpected donor-order protocol or sample roster")
    return result


def style_axis(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=9.5, pad=7)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def show_contrasts(ax, result):
    for y, (key, _, color) in zip((1, 0), CONTRASTS, strict=True):
        row = result["estimands"][key]
        mean = row["mean"]
        low, high = row["paired_95_interval"]
        if not all(map(math.isfinite, (low, mean, high))) or not low <= mean <= high:
            raise ValueError("Invalid paired contrast interval")
        ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=color,
                    fmt="o", markersize=7, linewidth=1.9, capsize=4, zorder=3)
        label = f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]".replace("-", "−")
        ax.text(1.055, y, label, transform=ax.get_yaxis_transform(), color=INK, va="center",
                fontsize=9, fontfamily="DejaVu Sans Mono")
    ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
    ax.set(xlim=(-5, 5), ylim=(-0.55, 1.55), xticks=(-4, -2, 0, 2, 4))
    ax.set_yticks((1, 0), [label for _, label, _ in CONTRASTS])
    ax.set_xlabel("Change in recipient-signed logit margin", fontsize=9.5, color=INK, labelpad=7)


def show_agreements(ax, result):
    estimates = result["opposite_order_agreements"]["metrics"]
    expected = result["paired_components"] * len(result["seeds"]) * 2 * 2 * 2
    for y, (key, _, color) in zip((2, 1, 0), AGREEMENTS, strict=True):
        row = estimates[key]
        count, denom, value = row["correct"], row["presentations"], row["fraction"]
        if denom != expected or not 0 <= count <= denom or not math.isclose(value, count / denom):
            raise ValueError("Invalid recorded agreement denominator or fraction")
        ax.barh(y, value, color=color, height=0.48, zorder=3)
        ax.text(1.055, y, f"{value:5.1%}  {count:,}/{denom:,}", transform=ax.get_yaxis_transform(),
                fontsize=9, fontfamily="DejaVu Sans Mono", color=INK, va="center")
    ax.set(xlim=(0, 1), ylim=(-0.62, 2.62), xticks=(0, .25, .50, .75, 1))
    ax.set_yticks((2, 1, 0), [label for _, label, _ in AGREEMENTS])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Share of opposite-order presentations", fontsize=9.5, color=INK, labelpad=7)


def plot(result, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.6, 5.2), facecolor="white",
                                          gridspec_kw={"height_ratios": [1, 1.23]})
        fig.subplots_adjust(left=0.303, right=0.753, bottom=0.19, top=0.739, hspace=0.97)
        fig.text(0.066, 0.955, "Swapping the donor’s answer order reverses the effect", color=INK,
                 fontsize=16, fontweight="bold", va="top")
        fig.text(0.066, 0.878, "WikiSQL answer-state transplant · 48 paired questions · 3 fixed fits",
                 color=MUTED, fontsize=10, va="top")
        fig.text(0.066, 0.783, "Effect of changing the donor’s fact", color=INK, fontsize=11,
                 fontweight="bold", va="center")
        fig.text(0.777, 0.783, "95% paired interval", color=MUTED, fontsize=9, va="center")
        fig.text(0.066, 0.447, "Patched choice agreement by reference", color=INK,
                 fontsize=11, fontweight="bold", va="center")
        show_contrasts(top, result)
        show_agreements(bottom, result)
        for ax in (top, bottom):
            style_axis(ax)
        fig.text(0.066, 0.067, "Intervals resample the 48 questions. The agreement rates are descriptive.",
                 fontsize=8.8, color=MUTED)
        fig.text(0.066, 0.032, "The 1,152 presentations share repeated questions across worlds, mirrors and fits.",
                 fontsize=8.8, color=MUTED)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("donor-order.safe.json"))
    parser.add_argument("--output", type=Path,
                        default=script.parents[4] / "docs/demo/media/wikisql-donor-order")
    args = parser.parse_args()
    plot(read(args.source), args.output)


if __name__ == "__main__":
    main()
