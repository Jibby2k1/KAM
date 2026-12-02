"""Plot the measured layer-entry interactions and threshold prevalence."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def draw(aggregate_path, output):
    data = json.loads(aggregate_path.read_bytes())
    assert data["historical_scalar_parity"]["passed"]
    model = data["models"]["0-untouched-pretrained"]
    boundaries = (
        ("layer_01.ingress", 1), ("layer_03.ingress", 3),
        ("layer_07.ingress", 7), ("layer_14.ingress", 14),
        ("layer_15.ingress", 15), ("layer_21.ingress", 21),
        ("layer_23.ingress", 23), ("layer_27.ingress", 27),
        ("layer_31.ingress", 31), ("final_norm_input", 32),
        ("final_norm_output", 35),
    )
    layer_positions = [pos for _, pos in boundaries]
    paper, ink, subtle = "#fffdfa", "#20293c", "#526276"
    grid, teal, purple = "#dbe3e9", "#00685b", "#71459a"
    fig, (magnitude, prevalence) = plt.subplots(2, 1, figsize=(11, 5.9), sharex=True, facecolor=paper)
    fig.subplots_adjust(left=.100, right=.943, top=.765, bottom=.195, hspace=.22)
    fig.text(.065, .917, "Cue interaction appears before the first adapter site",
             color=ink, weight="bold", fontsize=20)
    fig.text(.065, .860, "Untouched Llama · 256 reused LAMBADA passages · Content × placement",
             color=subtle, fontsize=11)

    for key, name, color in (("true_center", "Earlier word present", teal),
                             ("sham_center", "Earlier word replaced", purple)):
        points = [model[key]["stages"][stage] for stage, _ in boundaries]
        magnitude.plot(layer_positions, [p["interaction_rms"] for p in points],
                       marker="o", ms=4.6, lw=1.7, color=color, label=name)
        prevalence.plot(layer_positions, [p["fraction_above_word_rms_threshold"] for p in points],
                        marker="o", ms=4.6, lw=1.7, color=color)
    magnitude.set_yscale("log")
    magnitude.set_yticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"])
    magnitude.set_ylim(.00034, 1.2)
    magnitude.set_ylabel("Mean interaction RMS", fontsize=9, color=ink)
    magnitude.legend(frameon=False, loc="upper center", ncols=2, fontsize=9, labelcolor=ink)
    prevalence.axhline(.25, color=subtle, lw=1, linestyle=(0, (2, 3)), alpha=.8)
    prevalence.set_ylim(-.035, 1.045)
    prevalence.set_yticks([0, .25, .5, .75, 1])
    prevalence.yaxis.set_major_formatter(PercentFormatter(1))
    prevalence.set_ylabel("Words above RMS 0.01", fontsize=9, color=ink)
    prevalence.set_xticks([1, 3, 7, 14, 15, 21, 23, 27, 31, 35],
                          ["1", "3", "7", "14", "15", "21", "23", "27", "31", "Final norm"])
    prevalence.set_xlim(.25, 36.2)
    for axis in (magnitude, prevalence):
        axis.set_facecolor(paper)
        axis.axvline(7, lw=1.1, color=subtle, linestyle=(0, (3, 3)), zorder=1)
        axis.axvspan(32, 35, color=grid, alpha=.40, zorder=0)
        axis.grid(axis="y", color=grid, linewidth=.65)
        axis.set_axisbelow(True)
        axis.tick_params(axis="both", which="both", length=0, labelsize=8.5, labelcolor=subtle)
        for spine in axis.spines.values():
            spine.set_visible(False)
    prevalence.text(7.35, .261, "25% crossing rule", fontsize=8.3, color=subtle, va="bottom")
    fig.text(.100, .102, "Dots mark measured boundaries. The vertical line marks entry to layer 7, before its adapter.",
             color=subtle, fontsize=8.6)
    fig.text(.100, .063, "The shaded interval covers the final RMSNorm input and output. Exact zero at the embedding is off the log scale.",
             color=subtle, fontsize=8.6)
    fig.savefig(output, dpi=170, facecolor=paper,
                metadata={"Title": "LAMBADA content and position interaction by depth"})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.aggregate, args.output)
