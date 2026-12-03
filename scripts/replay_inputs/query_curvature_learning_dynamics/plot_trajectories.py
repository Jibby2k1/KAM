"""Plot the sealed synthetic learning trajectories on a shared update scale."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter


SOURCE_SHA256 = "650218f6baf7185bdab1d44de72e790ddf5a7b949cd36cf5aa66bd18a2eb0f0c"
LANES = {"colocated": "Both factors in the query", "split": "One factor in the query, one in the key"}
STYLES = {"affine": ("#646d78", "D", "Affine"), "silu": ("#8556a0", "o", "SiLU"),
          "quadratic": ("#217357", "s", "Quadratic product")}
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The generated result differs from the frozen receipt")
    data = json.loads(raw)
    if (data["study"] != "kam-query-curvature-acquisition-v1" or len(data["seeds"]) != 6
            or data["groups_per_seed_and_role"]["held"] != 192 or data["parameters_per_head"] != 104
            or data["ages"][0] != 0 or data["ages"][-1] != 256
            or data["analytic_product_and_split_dot_controls_passed"] is not True):
        raise ValueError("The fixed work, checkpoint or source roster differs")
    return data


def traces(data, lane, mode):
    by_age = [[data["by_seed"][str(seed)][lane][mode][str(age)]["held"]["strict_quartet_accuracy"]
               for seed in data["seeds"]] for age in data["ages"][1:]]
    if not all(0 <= value <= 1 for group in by_age for value in group):
        raise ValueError("Strict accuracy is outside its defined range")
    return [mean(group) for group in by_age], [min(group) for group in by_age], [max(group) for group in by_age]


def pp(value):
    return f"{100 * value:+.2f}".replace("-", "−")


def render(data, output):
    ages = data["ages"][1:]
    primary = data["primary_silu_minus_quadratic_colocated_held_strict_log_update_auc"]
    low, high = primary["paired_seed_percentile_95"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 5.5), sharey=True, facecolor="white")
        fig.subplots_adjust(left=.111, right=.96, bottom=.275, top=.762, wspace=.155)
        fig.text(.071, .944, "Where the factors sit changes what the query must learn", color=INK,
                 fontsize=17.2, fontweight="bold", va="top")
        fig.text(.071, .877, "Unseen magnitude combinations · 192 held quartets per fit · 6 paired fits",
                 color=MUTED, fontsize=10.2, va="top")
        for ax, (lane, label) in zip((left, right), LANES.items(), strict=True):
            ax.set_title(label, color=INK, fontsize=11.0, fontweight="bold", loc="left", pad=11)
            for mode, (color, marker, key) in STYLES.items():
                middle, bottom, top = traces(data, lane, mode)
                ax.fill_between(ages, bottom, top, color=color, alpha=.11, linewidth=0, zorder=1)
                ax.plot(ages, middle, color=color, marker=marker, markersize=3.65, linewidth=1.5,
                        label=key, zorder=2)
            ax.set_xscale("log", base=2)
            ax.set(xlim=(.89, 287), ylim=(-.025, 1.025), yticks=(0, .25, .5, .75, 1))
            ax.set_xticks((1, 2, 4, 8, 16, 32, 64, 128, 256), ("1", "2", "4", "8", "16", "32", "64", "128", "256"))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(axis="y", color=GRID, linewidth=.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=5, labelsize=9)
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
        left.set_ylabel("Complete-quartet accuracy", color=INK, fontsize=10.4, labelpad=10)
        fig.supxlabel("Training updates (log₂ scale)", x=.53, y=.212, color=INK, fontsize=10.4)
        handles, labels = left.get_legend_handles_labels()
        fig.legend(handles, labels, ncols=3, loc="lower center", bbox_to_anchor=(.53, .143), frameon=False,
                   labelcolor=MUTED, fontsize=9.2)
        fig.text(.071, .095, "Dots mark scored checkpoints. Shading spans the six fits. All heads started with zero strict accuracy.",
                 color=MUTED, fontsize=8.9)
        fig.text(.071, .049,
                 f"Colocated learning-curve area, SiLU minus quadratic  {pp(primary['mean'])} pp "
                 f"[{pp(low)}, {pp(high)}], paired-seed 95% interval.", color=MUTED, fontsize=8.9)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("results.safe.json"))
    parser.add_argument("--output", type=Path,
                        default=script.parents[3] / "docs/demo/media/query-curvature-learning-trajectories")
    args = parser.parse_args()
    render(read(args.source), args.output)


if __name__ == "__main__":
    main()
