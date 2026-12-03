"""Plot fixed E5 ranking under the three public header conditions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


def draw(output):
    data = json.loads((Path(__file__).parent / "receipts/held-grade.safe.json").read_text())["result"]
    assert data["project_held_pairs"] == 263 and not data["registered_decision"]["affirmative"]
    rows = data["full_denominator_outcomes"]
    modes = (("bare", "Bare values", "#9eaec3"), ("sham", "Reassigned headers", "#a35626"),
             ("true", "Correct headers", "#195eaa"))
    chart = (("atomic_strict_feasible", "Strict ordering possible"),
             ("strict", "Strict ordering achieved"), ("complete_at_5", "Both complete at 5"),
             ("complete_at_25", "Both complete at 25"))
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.9), sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.072, right=.985, top=.75, bottom=.25, wspace=.19)
    for index, (metric, label) in enumerate(chart):
        ax = axes[index]
        ax.set_facecolor("#f8fafd")
        for pos, (mode, _, color) in enumerate(modes):
            count = rows[f"E5:{mode}"][metric]
            pct = count * 100 / 263
            ax.bar(pos, pct, color=color, width=.65)
            text_y = pct + 2 if pct <= 92 else pct - 6
            ax.text(pos, text_y, str(count), ha="center", va="center", fontsize=10,
                    color="#203657" if pct <= 92 else "#ffffff", weight="bold")
        ax.set_ylim(0, 109)
        ax.set_xlim(-.58, 2.58)
        ax.set_title(label, fontsize=10, color="#203657", pad=8)
        ax.set_xticks([])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dce5f3")
        ax.set_axisbelow(True)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbd7e7")
        ax.tick_params(length=0, labelcolor="#344765")
    axes[0].set_ylabel("Held pairs (%)", color="#203657")
    handles = [mpl.patches.Patch(color=color, label=name) for _, name, color in modes]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .099), ncol=3,
               frameon=False, fontsize=9.5)
    fig.text(.065, .905, "A visible distinction rarely became a strict ranking win",
             fontsize=18, color="#182944", weight="bold")
    fig.text(.065, .04, "Frozen E5. Labels show counts out of the same 263 FEVEROUS pairs.",
             fontsize=9.5, color="#344765")
    fig.savefig(output, dpi=220)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
