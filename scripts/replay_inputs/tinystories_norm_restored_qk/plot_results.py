"""Render the scientific figures from the verified E229 aggregate and generated witness."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

from verify_aggregate import ROOT, SOURCE, read, replay

COLORS = {"identity": "#445368", "query": "#825487", "key": "#08788F", "both": "#224DA2"}
LABELS = {"identity": "Identity", "query": "Query only", "key": "Key only", "both": "Dual Q/K"}
MARKERS = {"identity": "o", "query": "^", "key": "s", "both": "D"}
INK, MUTED, GRID = "#142134", "#4A586C", "#DCE3EC"


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
        "axes.titlecolor": INK, "axes.titleweight": "bold", "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID,
        "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def style(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.tick_params(length=0, pad=5)


def panel(ax, label, title):
    ax.set_title(f"{label}   {title}", loc="left", pad=14, fontsize=11)


def header(fig, title, subtitle):
    fig.text(0.04, 0.952, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=9.4, color=MUTED, va="top")


def save(fig, directory, name):
    fig.savefig(directory / (name + ".png"), dpi=220, metadata={"Title": name})
    fig.savefig(directory / (name + ".pdf"), metadata={"Title": name, "CreationDate": None})
    plt.close(fig)


def plot_held(data, destination):
    fig, (effects, rates) = plt.subplots(1, 2, figsize=(11.0, 4.5),
                                       gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.subplots_adjust(left=.16, right=.99, top=.74, bottom=.24, wspace=.56)
    header(fig, "E229 · Held byte loss and training throughput",
           "Three fixed seed pairs · 256 held stories · 10,000,384 training labels per fit")

    panel(effects, "A", "Held byte-loss gain versus identity")
    style(effects, "x")
    effects.axvspan(-.004, 0, color="#F2F5F8", zorder=0)
    effects.axvline(0, color=MUTED, linewidth=1, zorder=2)
    effects.axvline(.01, color="#98601A", linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
    effects.text(.0098, 3.31, "0.010 primary floor", ha="right", va="top", fontsize=8, color="#875314")
    rows = ["both", "key", "query"]
    for y, cell in zip((3, 2, 1), rows):
        data_row = data["held_fixed_seed_effects"]["identity_minus_" + cell]
        point = data_row["fixed_seed_mean"]
        low, high = data_row["reported_shared_story_bootstrap95_conditional_on_fixed_seeds"]
        color = COLORS[cell]
        effects.errorbar(point, y + .04, xerr=[[point - low], [high - point]], fmt=MARKERS[cell],
                         color=color, linewidth=1.8, capsize=3.0, markersize=6.7, zorder=4)
        seeds = list(data_row["by_seed"].values())
        effects.scatter(seeds, [y - .23] * len(seeds), marker="|", s=74, color=color, alpha=.70,
                        linewidths=1.7, zorder=3)
    effects.set(xlim=(-.004, .011), ylim=(.5, 3.42), yticks=(3, 2, 1),
                yticklabels=[LABELS[cell] for cell in rows], xlabel="Identity − cell NLL (nats per byte)")
    effects.set_xticks([-.004, 0, .004, .008, .010], ["−.004", "0", ".004", ".008", ".010"])

    panel(rates, "B", "Optimizer-loop throughput")
    style(rates, "x")
    cells = data["cells"]
    for y, cell in zip((4, 3, 2, 1), cells):
        metric = data["training_by_cell"][cell]
        value = metric["pooled_labels_per_second"] / 1000
        rates.barh(y, value, color=COLORS[cell], height=.52, alpha=.92)
        rates.text(value + 4.0, y, f"{value:.0f}", va="center", fontsize=9, fontweight="bold")
    rates.set(xlim=(0, 236), ylim=(.5, 4.5), yticks=(4, 3, 2, 1),
              yticklabels=[LABELS[cell] for cell in cells], xlabel="Training labels per second (thousands)")
    rates.set_xticks((0, 50, 100, 150, 200))
    fig.text(.04, .072, "A   Marker and whisker show the fixed-seed mean and 95% story interval. Small ticks show individual seed effects.",
             fontsize=8.1, color=MUTED)
    fig.text(.04, .035, "B   Pooled across fits at equal exposure. Timing includes byte staging and excludes development and checkpoint I/O.",
             fontsize=8.1, color=MUTED)
    save(fig, destination, "e229-held-and-throughput")


def plot_development(data, destination):
    fig, (absolute, effect) = plt.subplots(1, 2, figsize=(11.0, 4.5),
                                         gridspec_kw={"width_ratios": [1.0, 1.3]})
    fig.subplots_adjust(left=.11, right=.975, top=.70, bottom=.25, wspace=.34)
    header(fig, "E229 · Development loss over training",
           "Seven frozen measurement ages · each point averages the same three seed pairs")
    panel(absolute, "A", "Development NLL")
    panel(effect, "B", "Development gain versus identity")
    fit = data["development_by_seed"]
    example = next(iter(fit.values()))["identity"]
    ages = [point["training_labels"] / 1_000_000 for point in example]
    age_labels = ["0", "0.25", "0.5", "1", "2", "5", "10"]
    means = {}
    for cell in data["cells"]:
        values = [mean(row[cell][i]["nll"] for row in fit.values()) for i in range(len(ages))]
        means[cell] = values
        absolute.plot(ages, values, color=COLORS[cell], marker=MARKERS[cell],
                      linewidth=1.6, markersize=4, alpha=.8)
        if cell != "identity":
            deltas = [reference - current for reference, current in zip(means["identity"], values)]
            effect.plot(ages, deltas, color=COLORS[cell], marker=MARKERS[cell], linewidth=2.1, markersize=5.6,
                        label=LABELS[cell])

    for ax in (absolute, effect):
        style(ax, "both")
        ax.set_xscale("symlog", linthresh=.23, linscale=.42)
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xticks(ages, age_labels)
        ax.set(xlim=(-.035, 12), xlabel="Training labels (millions)")
    absolute.set(ylabel="NLL (nats per byte)", ylim=(.6, 6.05))
    effect.set(ylabel="Identity − cell NLL (nats per byte)", ylim=(-.049, .023))
    effect.axhline(0, color=MUTED, linewidth=1, zorder=1)
    handles = [Line2D([0], [0], color=COLORS[cell], marker=MARKERS[cell], label=LABELS[cell])
               for cell in data["cells"]]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.51, .095),
               handlelength=1.6, columnspacing=2.0, fontsize=9)
    fig.text(.04, .043, "Exposure axis is linear near zero and logarithmic thereafter. The held panel was scored only at the fixed 4,883-update endpoint.",
             fontsize=8.1, color=MUTED)
    save(fig, destination, "e229-development")


def plot_generated_geometry(destination):
    witness = read(SOURCE / "generated-witness.json")["independent_e053_fixed_reflection_check"]
    samples = sorted((float(amount), row) for amount, row in witness["score_gaps"].items())
    mixture = [point for point, _ in samples]
    unreflected = [row["unreflected_k1_minus_k2"] for _, row in samples]
    reflected = [row["reflected_k1_minus_k2"] for _, row in samples]
    threshold = witness["rounded_threshold_15_over_19"]

    fig, ax = plt.subplots(figsize=(7.8, 4.45))
    fig.subplots_adjust(left=.12, right=.95, top=.72, bottom=.25)
    header(fig, "Generated fixture · Reflection can flip key order",
           "Matched vector norms · two fixed keys · no fitted model")
    style(ax, "both")
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
    ax.axvline(threshold, color="#98601A", linestyle=(0, (4, 3)), linewidth=1.2)
    ax.plot(mixture, unreflected, color=COLORS["key"], marker="o", linewidth=1.9, label="Original coordinates")
    ax.plot(mixture, reflected, color=COLORS["both"], marker="D", linewidth=1.9, label="Common reflection")
    ax.annotate("Exact tie at 15/19", (threshold, 0), xytext=(.51, -.40), color="#875314", fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#875314"})
    ax.set(xlim=(-.028, 1.05), ylim=(-.90, 1.34), xlabel="SiLU interpolation amount",
           ylabel="Score of first key − second key")
    ax.legend(loc="lower left", bbox_to_anchor=(.0, 1.01), ncol=2, frameon=False, fontsize=9)
    fig.text(.04, .07, "Points are the five generated evaluations. Lines connect the sampled values.",
             fontsize=8.1, color=MUTED)
    save(fig, destination, "e229-generated-reflection")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    options = parser.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    setup()
    data = replay()
    plot_held(data, options.output_dir)
    plot_development(data, options.output_dir)
    plot_generated_geometry(options.output_dir)


if __name__ == "__main__":
    main()
