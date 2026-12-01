"""Plot archive capacity and the exact solver's paired runtime crossover."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
CAPS = (4, 8, 16, 32, 40)
WIDTHS = (128, 512, 2048)


def published_plot(output):
    archive = json.loads((HERE / "receipts/width40.json").read_text())["archive"]["per_series"]
    timings = json.loads((HERE / "receipts/width64-and-timing.json").read_text())["timing"]["cells"]
    by_cap = [[data["recorded"][str(cap)] for data in archive.values()] for cap in CAPS]

    def archive_accuracy(metric):
        return [sum(row[metric] for row in rows) / sum(row["cutoffs"] for row in rows) for rows in by_cap]

    fg = "#20293c"
    muted = "#526276"
    colors = ("#00685b", "#3c5eaa", "#a34524")
    paper = "#fffdfa"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": fg,
                         "axes.labelcolor": fg, "xtick.color": muted, "ytick.color": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.3, 4.25), facecolor=paper)
    fig.subplots_adjust(left=0.082, right=0.974, bottom=0.233, top=0.735, wspace=0.41)
    fig.text(0.082, 0.913, "What can one shared shortlist preserve?", fontsize=22, weight="bold")
    fig.text(0.082, 0.832, "Exact historical reads at all recorded cutoffs", fontsize=12, color=muted)

    for ax in (left, right):
        ax.set_facecolor(paper)
        ax.grid(axis="y", color="#dce4eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)

    left.set_title("Philadelphia Fed archive", loc="left", pad=10, weight="bold")
    left.plot(CAPS, archive_accuracy("payload_optimal_numeric"), color=colors[0], marker="o", linewidth=2.2,
              label="Best numeric accuracy")
    left.plot(CAPS, archive_accuracy("support_optimal_support"), color=colors[1], marker="s", linewidth=2.0,
              label="Best support accuracy")
    left.plot(CAPS, archive_accuracy("payload_optimal_support"), color=colors[2], marker="^", linewidth=2.0,
              label="Support when optimizing value")
    left.set_xlabel("Maximum rows retained per history")
    left.set_xticks(CAPS)
    left.set_ylim(-0.025, 1.08)
    left.set_yticks((0, .25, .5, .75, 1))
    left.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    left.legend(loc="upper left", bbox_to_anchor=(0.008, 0.83), frameon=False, fontsize=8.3)

    right.set_title("One CPU worker on generated inputs", loc="left", pad=10, weight="bold")
    for count, color, marker in ((8, colors[0], "o"), (64, colors[1], "s")):
        ratio = [timings[f"{width}x{count}"]["median_ratio"] for width in WIDTHS]
        right.plot(WIDTHS, ratio, marker=marker, color=color, linewidth=2.1, label=f"{count} payload values")
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_xticks(WIDTHS, [f"{width:,}" for width in WIDTHS])
    right.set_yticks((.025, .05, .1, .25, .5, 1), ["0.025×", "0.05×", "0.10×", "0.25×", "0.50×", "1.00×"])
    right.set_ylim(.022, 1.17)
    right.set_xlabel("Rows in generated history")
    right.set_ylabel("Optimized / quadratic elapsed time")
    right.legend(loc="upper right", frameon=False, fontsize=8.3)

    fig.text(0.082, 0.07, "Archive: 192 histories and 7,680 cutoffs. Runtime: exact selected rows agree across both solvers.",
             fontsize=9, color=muted)
    fig.savefig(output, dpi=172, facecolor=paper, metadata={"Title": "Exact shortlist capacity and runtime"})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    published_plot(parser.parse_args().output)
