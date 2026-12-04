"""Plot exact observed shortlist membership changes after the native query edit."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


AGES = ("64", "256")
AGE_STYLES = (("#677686", "o", -0.15), ("#8556a0", "s", 0.15))
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"


def panel(ax, data, groups, labels, title, mode, ceiling):
    for age, (color, marker, offset) in zip(AGES, AGE_STYLES, strict=True):
        for index, (cohort, head) in enumerate(groups):
            row = data["results"][age][cohort][head][mode]
            rates = row["change_by_seed"]
            ax.vlines(index + offset, min(rates), max(rates), color=color, linewidth=1.5, alpha=.72)
            ax.scatter(index + offset, row["changed_fraction"], color=color, marker=marker, s=38, zorder=3)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=11)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlim=(-.45, len(labels) - .55), ylim=(0, ceiling))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED, pad=5, labelsize=9)


def render(data, output):
    cohorts = data["question_counts"]
    if (data["study"] != "kam-live-token-even-route-v1-pooled"
            or cohorts != {"all": 192, "linked": 96, "unlinked": 96} or len(data["seeds"]) != 3):
        raise ValueError("unexpected native route study or denominator")
    groups = ([("all", head) for head in ("0", "1", "2", "3")],
              [(cohort, "all") for cohort in ("all", "linked", "unlinked")])
    maximum = max(rate for age in AGES for group in groups for cohort, head in group
                  for rate in data["results"][age][cohort][head]["odd"]["change_by_seed"])
    ceiling = min(1.02, max(.04, maximum * 1.14))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True, facecolor="white")
        figure.subplots_adjust(left=.114, right=.96, bottom=.286, top=.735, wspace=.14)
        figure.text(.071, .946, "Which top-four shortlists changed after removing curvature?", color=INK,
                    fontsize=16.8, fontweight="bold", va="top")
        figure.text(.071, .869, "Final query at one trained adapter site · 192 HotpotQA questions · both option orders",
                    fontsize=10.2, color=MUTED, va="top")
        panel(left, data, groups[0], ("Head 0", "Head 1", "Head 2", "Head 3"), "Each of the four heads", "odd", ceiling)
        panel(right, data, groups[1], ("All", "Linked", "Unlinked"), "Pooled heads by distractor type", "odd", ceiling)
        left.set_ylabel("Shortlists with changed membership", color=INK, labelpad=9)
        legend = [Line2D([], [], marker=marker, linestyle="None", markersize=5.5, color=color, label=f"Update {age}")
                  for age, (color, marker, _) in zip(AGES, AGE_STYLES, strict=True)]
        figure.legend(handles=legend, ncols=2, loc="lower center", bbox_to_anchor=(.51, .135), frameon=False,
                      labelcolor=MUTED, fontsize=9.2)
        figure.text(.071, .095, "Markers pool the observed rows. Vertical bars show the range across three fixed fits.",
                    color=MUTED, fontsize=8.9)
        figure.text(.071, .049, "A membership change requires a replaced key. A retained key can still change weight.",
                    color=MUTED, fontsize=8.9)
        figure.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        figure.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("even-route-pooled.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[3] / "docs/demo/media/live-token-even-route")
    args = parser.parse_args()
    render(json.loads(args.source.read_text()), args.output)


if __name__ == "__main__":
    main()
