"""Plot paired fixed-inventory gains after enforcing the probability floor."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(result, output):
    fig, (ax, coverage) = plt.subplots(1, 2, figsize=(10.8, 3.55), layout="constrained",
                                      gridspec_kw={"width_ratios": (2, 1)})
    cases = ("wiki-0", "wiki-1", "crec-0", "crec-1")
    labels = ("WikiText · native", "WikiText · shifted", "Senate · native", "Senate · shifted")
    series = (("guarded_bounded", "Bounded weight change", "#195e77", "o"),
              ("guarded_full", "All distant weight on target", "#a34b3b", "D"))
    for y, case in enumerate(cases):
        row = result["panels"][case]["metrics"]
        for j, (key, label, color, marker) in enumerate(series):
            mean = row[key]["mean"]
            lo, hi = row[key]["ci"]
            ax.errorbar(mean, y + .115 * (2 * j - 1), xerr=[[mean - lo], [hi - mean]],
                        color=color, capsize=3, marker=marker, linestyle="none",
                        label=label if y == 0 else None)
        coverage.barh(y, row["hit_count"]["mean"], color="#4d8296", height=.48)
        coverage.text(row["hit_count"]["mean"] + .018, y, f'{row["hit_count"]["mean"]:.0%}',
                      va="center", fontsize=9)
    ax.set(yticks=range(4), yticklabels=labels, xlabel="Next-byte loss saved (nats per byte)",
           title="Headroom with a 0.15-nat cap on added loss", xlim=(0, .225))
    coverage.set(yticks=range(4), yticklabels=[""] * 4, xlim=(0, 1),
                 xlabel="Targets with the right distant byte", title="Frozen candidate inventory")
    coverage.xaxis.set_major_formatter(PercentFormatter(1.0))
    coverage.set_xticks((0, .25, .5, .75, 1))
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    for axis in (ax, coverage):
        axis.set_ylim(3.55, -.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=.2)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.result.read_text()), args.output)
