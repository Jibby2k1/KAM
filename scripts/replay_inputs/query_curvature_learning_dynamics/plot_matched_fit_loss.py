"""Plot equal-update and exact fit-loss comparisons for the colocated amplitude runs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_gain import GRID, INK, MUTED, QUADRATIC, SILU, style_axis


SOURCE_SHA256 = "8ca459d0d1fbbbdde972cf2a2bbdc9643d8909cd1d111a27a2c5387089d03818"
TARGETS = ("0.50", "0.25", "0.125", "0.0625")
CONTRASTS = (("amplified_minus_original_silu", "SiLU 2× vs 1×", SILU),
             ("original_minus_attenuated_quadratic", "Quadratic 1× vs ½×", QUADRATIC))
SCOPES = (("equal_update", "Same update count", "o", -.14),
          ("matched_fit_nll", "Same fit loss", "D", .14))


def read(source):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Matched amplitude result differs from the replayed receipt")
    result = json.loads(raw)
    if (tuple(result["fit_nll_targets"]) != TARGETS or result["bootstrap_draws"] != 20_000
            or result["matched_states"] != 378 or result["largest_realized_fit_nll_error"] > 2e-9
            or result["held_selection_used"]):
        raise ValueError("Matching or interval details differ from this figure's design")
    for index, (contrast, _, _) in enumerate(CONTRASTS):
        expected = [12, 12, 12, 12] if index else [12, 12, 12, 6]
        actual = [result["summary"][target]["colocated"][contrast]["paired_seeds"] for target in TARGETS]
        if actual != expected:
            raise ValueError("Colocated eligibility differs from the reported seed counts")
    return result


def add_interval(ax, x, row, scale, color, marker, fill):
    estimate = row["treated_minus_control"]
    m, lo, hi = (scale * n for n in (estimate["mean"], *estimate["paired_pointwise_95_interval"]))
    if not all(map(math.isfinite, (m, lo, hi))) or not lo <= m <= hi:
        raise ValueError("Malformed paired interval in matched amplitude report")
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt=marker, color=color,
                markerfacecolor=color if fill else "white", markersize=5.7,
                markeredgewidth=1.35, elinewidth=1.35, capsize=3, zorder=3)


def configure(ax, title, ticks=TARGETS):
    style_axis(ax, "y")
    ax.axhline(0, color=MUTED, linewidth=.95, zorder=1)
    ax.set_xlim(-.43, 3.43)
    ax.set_xticks(range(len(TARGETS)), ticks)
    ax.set_title(title, loc="left", color=INK, fontsize=11.4, fontweight="bold", pad=11)
    ax.set_xlabel("Fit NLL target", color=INK, fontsize=9.6, labelpad=10)
    ax.xaxis.set_label_coords(.5, -.19)


def strict_panel(ax, result, contrast, title, color, short_roster):
    configure(ax, title, (*TARGETS[:-1], "0.0625\n6 pairs") if short_roster else TARGETS)
    ax.set_ylim(-10, 39)
    ax.set_yticks((-10, 0, 10, 20, 30))
    for index, target in enumerate(TARGETS):
        cell = result["summary"][target]["colocated"][contrast]
        for scope, _, marker, offset in SCOPES:
            add_interval(ax, index + offset, cell[scope]["held"]["strict_quartet_accuracy"],
                         100, color, marker, fill=scope == "matched_fit_nll")


def noise_panel(ax, result):
    configure(ax, "Double nuisance scale")
    ax.set(ylim=(-.005, .056), yticks=(0, .01, .02, .03, .04, .05))
    ax.set_ylabel("Change in held NLL", color=INK, fontsize=9.6, labelpad=9)
    for offset, (contrast, _, color) in zip((-.12, .12), CONTRASTS, strict=True):
        for index, target in enumerate(TARGETS):
            outcome = result["summary"][target]["colocated"][contrast]["matched_fit_nll"]["held_double_nuisance"]
            add_interval(ax, index + offset, outcome["nll"], 1, color, "D", fill=True)


def render(result, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(12.15, 5.6), facecolor="white",
                                 gridspec_kw={"width_ratios": [1, 1, 1.02]})
        fig.subplots_adjust(left=.085, right=.974, bottom=.27, top=.73, wspace=.42)
        fig.text(.063, .941, "How much of the amplitude gain survives matched fit loss?",
                 color=INK, fontsize=17.2, fontweight="bold", va="top")
        fig.text(.063, .875, "Generated retrieval with both factors in one query · held composition cells",
                 color=MUTED, fontsize=10.4, va="top")
        for ax, (contrast, title, color) in zip(axes[:2], CONTRASTS, strict=True):
            strict_panel(ax, result, contrast, title, color, short_roster=contrast == CONTRASTS[0][0])
        axes[0].set_ylabel("Change in held strict accuracy (pp)", color=INK, fontsize=9.7, labelpad=9)
        noise_panel(axes[2], result)
        handles = [Line2D([], [], marker=mark, markersize=5.5, linestyle="none", color=INK,
                          markerfacecolor=INK if scope == "matched_fit_nll" else "white", label=label)
                   for scope, label, mark, _ in SCOPES]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.37, .131), ncols=2, frameon=False,
                   handletextpad=.45, labelcolor=MUTED, fontsize=9)
        noise_handles = [Line2D([], [], marker="D", markersize=5.5, linestyle="none",
                                color=color, label=title)
                         for _, title, color in CONTRASTS]
        fig.legend(handles=noise_handles, loc="center", bbox_to_anchor=(.836, .131), ncols=2, frameon=False,
                   columnspacing=1.15, handletextpad=.35, labelcolor=MUTED, fontsize=8.5)
        fig.text(.063, .052, "Bars show paired pointwise 95% bootstrap intervals. Each point uses 12 pairs except SiLU at 0.0625, which uses 6.",
                 color=MUTED, fontsize=8.7)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("matched-fit-loss.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/query-amplitude-fit-loss")
    args = parser.parse_args()
    render(read(args.source), args.output)


if __name__ == "__main__":
    main()
