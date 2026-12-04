"""Plot the sealed WikiSQL margins and two-order subthreshold movements."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


RECEIPT_SHA256 = "b65eb32fe006680aeb8557ef14cecdda4332afcb356041563d1f1ba4e423bd40"
PROTOCOL_SHA256 = "fb5348921f2a255ba5eddc3eff0d4e4a127fa3be4b344ec51dbd2035af2bb790"
STUDY = "kam-wikisql-development-fixed-route-calibrated-crossing-v1"
SEEDS = (731201, 731211, 731221)
DIRECTIONS = (("factual_to_changed", "Factual → changed"), ("changed_to_factual", "Changed → factual"))
ARMS = ("stock", "true", "sham")
ARM_LABELS = {"stock": "Stock", "true": "True donor", "sham": "Calibrated sham"}
COLORS = {"stock": "#a2b1ba", "true": "#006660", "sham": "#43618c"}
INK, MUTED, GRID = "#1b2933", "#526573", "#e2e9ed"


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def avg(row):
    fits = row["mean_by_seed"]
    value = row["mean"]
    demand(set(fits) == set(map(str, SEEDS)) and all(isfinite(x) for x in (value, *fits.values()))
           and isclose(value, sum(fits.values()) / len(SEEDS), abs_tol=1e-13), "invalid fixed-fit mean")
    return value


def read(path):
    payload = path.read_bytes()
    demand(sha256(payload).hexdigest() == RECEIPT_SHA256, "the crossing receipt differs from its published commitment")
    result = json.loads(payload)
    demand((result["study"], result["crossing_protocol_sha256"], result["scope"]) ==
           (STUDY, PROTOCOL_SHA256, "stock-competent original development families only")
           and result["held_input_opened"] is False and result["diagnostic_only"] is True
           and result["original_effect_replayed_exactly_except_owner_grader_sha256"] is True
           and result["families"] == 31 and tuple(result["fixed_seeds"]) == SEEDS
           and set(result["directions"]) == {key for key, _ in DIRECTIONS}, "wrong diagnostic and cohort")
    n = result["families"] * len(SEEDS)
    counts = {arm: [] for arm in ARMS[1:]}
    deficits = {arm: [] for arm in ARMS}
    for key, _ in DIRECTIONS:
        direction = result["directions"][key]
        deficits["stock"].append(avg(direction["stock_both_mirror_crossing_margin_logits"]))
        for arm in ARMS[1:]:
            row = direction[arm]
            movement = row["both_toward_and_both_below_target"]
            crossed = row["movement_by_count_of_strictly_crossed_mirrors"]
            demand(movement["fit_family_presentations"] == n and movement["families"] == result["families"]
                   and sum(movement["count_by_seed"].values()) == movement["count"] == crossed["both_toward"]["0"]
                   and sum(table["0"] for table in crossed.values()) == n
                   and all(table["1"] == table["2"] == 0 for table in crossed.values())
                   and row["strict_switch"]["count"] == row["worst_mirror_exactly_tied"]["count"] == 0,
                   "movement counts or the zero-crossing conclusion changed")
            deficit = avg(row["nonnegative_output_logit_deficit"])
            demand(deficit > 0 and deficit == -avg(row["worst_mirror_donor_margin_logits"]),
                   "the logit deficit and worst-order margin differ")
            counts[arm].append(movement["count"])
            deficits[arm].append(deficit)
    return counts, deficits, n


def style(axis, grid_axis):
    axis.spines[["top", "right", "bottom", "left"]].set_visible(False)
    axis.grid(axis=grid_axis, color=GRID, linewidth=.75)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=5, labelsize=9, colors=MUTED)


def render(counts, deficits, n, output):
    paths = [output.with_suffix(suffix) for suffix in (".png", ".pdf")]
    demand(not any(path.exists() or path.is_symlink() for path in paths), "figure outputs must be new paths")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.88), facecolor="white")
        fig.subplots_adjust(left=.091, right=.966, bottom=.234, top=.711, wspace=.53)
        fig.text(.064, .936, "Donor movement fell short of an answer switch",
                 color=INK, fontsize=18.1, fontweight="bold", va="top")
        fig.text(.064, .872, "WikiSQL development · calibrated value exchange under fixed query/key routing",
                 color=MUTED, fontsize=9.8, va="top")
        legend = [Patch(facecolor=COLORS[arm], label=ARM_LABELS[arm]) for arm in ARMS]
        fig.legend(handles=legend, ncols=3, loc="upper right", bbox_to_anchor=(.972, .844), frameon=False,
                   labelcolor=MUTED, fontsize=9, handlelength=1.15, columnspacing=1.3)

        style(a, "y")
        a.set_title("A  Both orders moved toward the donor", loc="left", color=INK, fontweight="bold", fontsize=11.9, pad=16)
        a.text(0, 1.018, "Both orders remained below the switch point", color=MUTED, fontsize=9, transform=a.transAxes)
        labels = [label for _, label in DIRECTIONS]
        for offset, arm in zip((-.17, .17), ARMS[1:], strict=True):
            positions = [i + offset for i in range(len(DIRECTIONS))]
            bars = a.bar(positions, counts[arm], width=.30, color=COLORS[arm], zorder=2)
            for bar, count in zip(bars, counts[arm], strict=True):
                a.text(bar.get_x() + bar.get_width() / 2, count + 2.0, str(count), color=COLORS[arm],
                       va="bottom", ha="center", fontsize=11, fontweight="bold")
        a.set(ylim=(0, n), xlim=(-.57, 1.57), xticks=range(len(labels)), xticklabels=labels, yticks=range(0, 81, 20))
        a.set_ylabel(f"Family–fit pairs (out of {n})", color=MUTED, fontsize=9.2, labelpad=7)

        style(b, "x")
        b.set_title("B  Mean worst-order deficit", loc="left", color=INK, fontweight="bold", fontsize=11.9, pad=16)
        b.text(0, 1.018, "Zero is the boundary for a switch", color=MUTED, fontsize=9, transform=b.transAxes)
        for offset, arm in zip((-.25, 0, .25), ARMS, strict=True):
            rows = [i + offset for i in range(len(DIRECTIONS))]
            b.barh(rows, deficits[arm], height=.20, color=COLORS[arm], zorder=2)
            for row, amount in zip(rows, deficits[arm], strict=True):
                b.text(amount + .068, row, f"{amount:.3f}", color=INK, va="center",
                       fontsize=9.0, fontweight="bold" if arm == "true" else "normal")
        b.set(xlim=(0, 3.78), ylim=(1.54, -.53), yticks=range(len(labels)), yticklabels=labels, xticks=(0, 1, 2, 3))
        b.set_xlabel("Distance to the boundary (output logits)", color=MUTED, fontsize=9.2, labelpad=7)

        fig.text(.064, .110, "31 families passed stock in both worlds and both answer orders across all three fits.",
                 color=MUTED, fontsize=9)
        fig.text(.064, .065, "Zero pairs crossed in even one answer order in either edited arm. Deficits are descriptive means over the same pairs.",
                 color=MUTED, fontsize=9)
        provenance = f"WikiSQL calibrated donor crossing receipt SHA-256 {RECEIPT_SHA256}"
        fig.savefig(paths[0], dpi=250, metadata={"Software": "KAM scientific figures", "Description": provenance})
        fig.savefig(paths[1], metadata={"Creator": "KAM scientific figures", "Subject": provenance,
                                       "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="file stem for the PNG and PDF")
    args = parser.parse_args()
    render(*read(args.receipt), args.output)


if __name__ == "__main__":
    main()
