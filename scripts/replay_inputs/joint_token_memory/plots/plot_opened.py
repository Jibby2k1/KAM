"""Show candidate recovery and loss decomposition on opened text roles."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROLES = (("test", "FineWeb-Edu"), ("book", "Books"), ("fr", "Federal Register"))


def draw(report, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    pos = np.arange(len(ROLES))
    panels = [report["panels"][key] for key, _ in ROLES]
    for i, (arm, name, color) in enumerate((("wider_lexical", "Wider lexical", "#7e8d9f"),
                                            ("dot", "Dot", "#136f74"))):
        height = [p["arms"][arm]["coverage"] for p in panels]
        new = [p["arms"][arm]["novel"] for p in panels]
        x = pos + .27*(i-.5)
        left.bar(x, height, width=.25, color=color, alpha=.3, edgecolor=color, linewidth=1.1)
        left.bar(x, new, width=.25, color=color, label=name)
    left.set(title="Correct values the shortlist contains", ylabel="Share of scored tokens",
             xticks=pos, xticklabels=[label for _, label in ROLES], ylim=(0,.58))
    left.text(.02,.93,"Solid portion marks hits that lexical missed",transform=left.transAxes,fontsize=9)
    left.legend(frameon=False, loc="upper left", bbox_to_anchor=(0,.88))
    for i, (key, label, color) in enumerate((("dot_gain", "Total", "#172e43"),
                                             ("body_contribution", "Cropped decoder", "#a35262"),
                                             ("live_read_contribution", "Live memory", "#137177"))):
        v = [p[key] for p in panels]
        y = pos + .18*(i-1)
        right.hlines(y, [a["paired_group_and_seed"][0] for a in v],
                        [a["paired_group_and_seed"][1] for a in v], color=color, linewidth=1.5)
        right.scatter([a["mean"] for a in v], y, s=32, color=color, label=label, zorder=4)
    right.axvline(0, color="#64748b", linestyle="--", linewidth=1)
    right.set(title="Likelihood effect of dot versus wider lexical", xlabel="Dot's loss reduction (nats/token)",
              yticks=pos, yticklabels=[label for _, label in ROLES])
    right.invert_yaxis()
    right.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (left, right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("Jointly trained retrieval on previously scored text panels", fontsize=18, fontweight="bold")
    fig.savefig(out, dpi=165, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text()), args.out)
