"""Plot archived timing blocks for the bounded-store lookup comparison."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(results, suffix):
    with (results / f"ld-bounded-key-lookup-{suffix}.json").open() as source:
        return json.load(source)


def plot(results, output):
    arb = {"reference": "#52616d", "padded": "#9d4e27", "short": "#11747b"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig.patch.set_facecolor("#fcfbf8")
    for ax in axes:
        ax.set_facecolor("#fcfbf8")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#7d8b90")
        ax.tick_params(axis="both", length=0, color="#52616d", labelsize=9)

    # Independent HPG run, same four seeds for all arms, full encode mode.
    a = axes[0]
    tables = {name: {row["seed"]: row for row in read(results, f"epyc-{name}")["rows"]
                     if row["capacity"] == 131 and row["mode"] == "encode_write_read"}
              for name in ("padded", "short")}
    seeds = sorted(tables["short"])
    for index, arm in enumerate(("padded", "short")):
        positions = (2.4 * index, 2.4 * index + .85)
        columns = [[tables[arm][seed][f"{measurement}_median_us_per_event"] for seed in seeds]
                   for measurement in ("reference", "candidate")]
        for values in zip(*columns, strict=True):
            a.plot(positions, values, color="#9cacac", alpha=.55, linewidth=1, zorder=2)
        for x, tint, points in zip(positions, (arb["reference"], arb[arm]), columns, strict=True):
            a.scatter([x] * len(points), points, color=tint, edgecolor="#fcfbf8", s=28, zorder=3)
            height = median(points)
            a.scatter([x], [height], marker="_", color=tint, s=420, linewidths=3, zorder=4)
            a.text(x, height + 5, f"{height:.1f}", ha="center", va="bottom", color=tint, weight="bold")
    a.set_xticks([0, .85, 2.4, 3.25], ["Row scan", "Padded key", "Row scan", "Short key"])
    a.set_ylim(0, 73)
    a.set_yticks([0, 20, 40, 60])
    a.grid(axis="y", alpha=.45, color="#b8c2c0")
    a.set_ylabel("Microseconds per generated event")
    a.set_title("HiPerGator EPYC timing", loc="left", fontweight="bold", fontsize=13)

    # Matched full-history replays on canonical Debian inputs, separate CPU.
    b = axes[1]
    natural = read(results, "fit-dev-timing")["rows"]
    modes = ("encode_write_read", "padded_write_read")
    names = ("Fit · encode", "Fit · preencoded", "Development · encode", "Development · preencoded")
    values = [100 * natural[role][mode]["median_savings"]["wall_ns"]
              for role in ("fit", "development") for mode in modes]
    b.barh(range(4), values, color=["#11747b", "#66a2a2"] * 2, height=.52, zorder=3)
    for i, value in enumerate(values):
        b.text(value + 1.2, i, f"{value:.1f}%", va="center", color="#154249", weight="bold")
    b.set_yticks(range(4), names)
    b.invert_yaxis()
    b.set_xlim(0, 58)
    b.set_xticks([0, 10, 20, 30, 40, 50], [f"{i}%" for i in [0, 10, 20, 30, 40, 50]])
    b.grid(axis="x", alpha=.45, color="#b8c2c0")
    b.set_xlabel("Lower wall time versus row scan")
    b.set_title("Signed histories on ARM64", loc="left", fontweight="bold", fontsize=13)

    fig.text(.088, .046, "131 slots in all arms. All checked writes and reads matched the reference exactly.",
             color="#52616d", fontsize=9)
    fig.subplots_adjust(left=.10, right=.955, bottom=.19, top=.85, wspace=.58)
    fig.savefig(output, dpi=170, facecolor=fig.get_facecolor(), metadata={"Title": "Exact bounded-store timing"})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    plot(options.results, options.output)
