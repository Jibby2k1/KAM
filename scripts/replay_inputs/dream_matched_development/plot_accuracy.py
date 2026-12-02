"""Render the aggregate DREAM comparison without question or answer data."""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
RED = "#a84426"
NAVY = "#244f68"
INK = "#172d3d"
SLATE = "#526474"
PAPER = "#fcfaf6"


def percent(value):
    return 100 * value


def render():
    metrics = json.loads((HERE / "ordinary-v1.safe.json").read_text())["metrics"]
    readers = metrics["per_reader_in_slot_order"]
    groups = (("Untouched Llama", readers[:1]), ("KAM", readers[1::2]), ("Dot", readers[2::2]))
    effect = metrics["primary_full_accuracy"]
    interval = effect["paired_primary_component_interval_95"]
    point = percent(effect["point"])
    target = percent(effect["minimum_practical_gain"])
    assert [len(group) for _, group in groups] == [1, 3, 3]
    assert all(row["reader"].endswith("-kam") for row in groups[1][1])
    assert all(row["reader"].endswith("-dot") for row in groups[2][1])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#d6dade",
                         "axes.facecolor": PAPER, "figure.facecolor": PAPER})
    fig, (accuracy, difference) = plt.subplots(
        1, 2, figsize=(11, 3.55), gridspec_kw={"width_ratios": [1.3, 1]},
    )
    fig.subplots_adjust(left=.155, right=.965, bottom=.20, top=.72, wspace=.30)
    fig.text(.055, .91, "DREAM dialogue comprehension", fontsize=22, weight="bold")
    fig.text(.055, .82, "2,040 author development questions · frozen Llama and matched adapters",
             color=SLATE)

    for index, (name, group) in enumerate(groups):
        withheld = percent(mean(row["metrics"]["hide-dialogue/accuracy"] for row in group))
        complete = percent(mean(row["metrics"]["full/accuracy"] for row in group))
        accuracy.plot((withheld, complete), (index, index), color="#b3bcc2", lw=2.2)
        accuracy.scatter(withheld, index, s=48, color=RED, zorder=3)
        accuracy.scatter(complete, index, s=48, color=NAVY, zorder=3)
    accuracy.set_yticks(range(3), [name for name, _ in groups])
    accuracy.set_ylim(2.5, -.75)
    accuracy.set_xlim(30, 84)
    accuracy.set_xticks((35, 45, 55, 65, 75))
    accuracy.set_xlabel("Choice accuracy (%)")
    accuracy.text(35.5, -.50, "Dialogue hidden", color=RED, va="center", ha="left", fontsize=9)
    accuracy.text(76.1, -.50, "Full dialogue", color=NAVY, va="center", ha="right", fontsize=9)
    accuracy.grid(axis="x", color="#e5e4e2")

    difference.axvline(0, color="#758491", lw=1)
    difference.axvline(target, color=RED, linestyle=(0, (4, 3)), lw=1.2)
    difference.errorbar(point, 0, xerr=[[point - percent(interval[0])],
                                       [percent(interval[1]) - point]],
                        color=NAVY, marker="o", markersize=7, lw=2.3, capsize=4)
    difference.text(point, .31, f"+{point:.2f} points", color=NAVY, ha="center", weight="bold")
    difference.text(target, -.28, "2-point target", color=RED, ha="center", fontsize=9,
                    bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2})
    difference.set_xlim(-.3, 2.42)
    difference.set_ylim(-.88, .83)
    difference.set_yticks([])
    difference.set_xticks((0, .5, 1, 1.5, 2))
    difference.set_xlabel("KAM − dot accuracy (points) with paired 95% interval", fontsize=9.5)
    for axis in (accuracy, difference):
        axis.spines[["left", "right", "top"]].set_visible(False)
        axis.tick_params(length=0, labelcolor=INK, pad=6)
    fig.savefig(HERE / "dream-accuracy.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    render()
