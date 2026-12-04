"""Plot the sealed matched HotpotQA development trajectories without case-level inputs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


STUDY = "kam-hotpot-native-forward-geometry-development-result-v1"
PROTOCOL_SHA256 = "eff0aa484869c6f59974498b69b7c6fba3530508f8dc6d703ac401f07ca02eaf"
AGES, SEEDS, STRATA = (64, 128, 192, 256), ("731201", "731211", "731221"), ("linked", "unlinked")
ARMS = ("top4-linear", "top4-silu")
FIT_MEAN = "paired_fits_mean"
PANELS = (("geometry", "gold_vs_foil_auc", "Gold–foil rank", "Gold outranks foil, with half credit for ties"),
          ("geometry", "gold_shortlist_hit_fraction", "Actual shortlist hits", "Heads with a gold key in the top four"),
          ("behavior_on_span_families", "strict_both_order_accuracy", "Strict retrieval", "Families correct in both answer orders"))
ARM_STYLE = {ARMS[0]: {"color": "#215a87", "linestyle": "-", "label": "Top-four linear"},
             ARMS[1]: {"color": "#ad4b28", "linestyle": (0, (4, 2)), "label": "Top-four SiLU"}}
MARKS = ("o", "s", "^")
INK, MUTED, GRID = "#182833", "#52636c", "#dfe7ea"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def row_series(row, metric):
    require(set(row) == set(ARMS) and all(set(row[arm]) == set(map(str, AGES)) for arm in ARMS),
            "expected both arms at exactly the four saved ages")
    result = {arm: [row[arm][str(age)][metric] for age in AGES] for arm in ARMS}
    require(all(number(v) and 0 <= v <= 1 for curve in result.values() for v in curve), "invalid probability trajectory")
    return result


def open_receipt(path, pin):
    require(path.is_file() and not path.is_symlink() and re.fullmatch(r"[0-9a-f]{64}", pin), "expected a sealed safe receipt")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "safe receipt differs from its independent SHA-256")
    report = json.loads(raw)
    require(report["study"] == STUDY and report["protocol_sha256"] == PROTOCOL_SHA256
            and report["held_input_opened"] is report["case_records_exported"] is False
            and report["independent_span_replicas_exact"] is True and report["scope"] == "reused archived development inputs"
            and report["registered_families"] == 192 and set(report["fits"]) == set(SEEDS)
            and list(report["ages"]) == list(AGES) and list(report["arms"]) == list(ARMS)
            and report["bootstrap"]["draws"] == 20_000 and report["bootstrap"]["pcg64_seed"] == 901233,
            "wrong frozen scope, fit roster, ages or bootstrap precision")
    populations, curves, effects = {}, {}, []
    for quantity, metric, title, _ in PANELS:
        scopes = report[quantity]
        require(set(scopes) == {"all", *STRATA}, "incomplete linked/unlinked result strata")
        count = {key: value["families"] for key, value in scopes.items()}
        require(all(type(n) is int and n > 0 for n in count.values())
                and max(count[cohort] for cohort in STRATA) <= 96
                and count["all"] == sum(count[c] for c in STRATA) == report["admitted_span_families"],
                "wrong span-admitted family population")
        require(not populations or count == populations, "geometry and behavior use different source families")
        populations = count
        for cohort, row in scopes.items():
            traces = row["trajectories"]
            require(set(traces) == {*SEEDS, FIT_MEAN}, "the figure requires the same three individual fits and their mean")
            lines = {fit: row_series(traces[fit], metric) for fit in traces}
            for arm in ARMS:
                for point in range(len(AGES)):
                    mean = math.fsum(lines[fit][arm][point] for fit in SEEDS) / len(SEEDS)
                    require(math.isclose(mean, lines[FIT_MEAN][arm][point], rel_tol=0, abs_tol=1e-12),
                            "fixed-fit trajectory aggregate differs from its individual fits")
            if cohort in STRATA:
                curves[cohort, metric] = lines
        endpoint = scopes["all"]["contrasts"]["endpoint_interaction"][FIT_MEAN][metric]
        value, interval = endpoint["mean"], endpoint["paired_family_95_interval"]
        require(type(interval) is list and len(interval) == 2 and all(map(number, (value, *interval)))
                and -2 <= interval[0] <= interval[1] <= 2 and -2 <= value <= 2, "invalid endpoint effect or interval")
        pooled = row_series(scopes["all"]["trajectories"][FIT_MEAN], metric)
        interaction = (pooled[ARMS[1]][-1] - pooled[ARMS[1]][0]) - (pooled[ARMS[0]][-1] - pooled[ARMS[0]][0])
        require(math.isclose(value, interaction, rel_tol=0, abs_tol=1e-12), "endpoint interaction differs from its age means")
        effects.append((title, value, interval))
    return populations, curves, effects


def limits(curves, metric):
    points = [value for cohort in STRATA for fit in SEEDS for arm in ARMS for value in curves[cohort, metric][fit][arm]]
    low, high = min(points), max(points)
    pad = max(.015, .14 * (high - low))
    return max(0., math.floor((low - pad) / .025) * .025), min(1., math.ceil((high + pad) / .025) * .025)


def points(values):
    return ", ".join(f"{100 * v:+.2f}".replace("-", "−") for v in values)


def render(populations, curves, effects, output, receipt_pin):
    paths = tuple(output.with_suffix(suffix) for suffix in (".png", ".pdf"))
    require(not any(p.exists() or p.is_symlink() for p in paths), "figure outputs must be new files")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 3, figsize=(11.7, 6.8), facecolor="white")
        fig.subplots_adjust(left=.145, right=.963, top=.761, bottom=.234, hspace=.28, wspace=.34)
        fig.text(.062, .948, "How does retrieval geometry change during fitting?", color=INK, fontsize=19.8, fontweight="bold", va="top")
        fig.text(.062, .893, f"Reused HotpotQA development · {populations['all']} span-admitted families · three fixed paired fits",
                 color=MUTED, fontsize=10.1, va="top")
        arms = [Line2D([], [], linewidth=1.7, **ARM_STYLE[arm]) for arm in ARMS]
        seeds = [Line2D([], [], marker=mark, color=MUTED, linestyle="none", markersize=4.7, label=seed)
                 for seed, mark in zip(SEEDS, MARKS, strict=True)]
        fig.legend(handles=[*arms, *seeds], ncols=5, loc="upper left", bbox_to_anchor=(.053, .862), frameon=False,
                   fontsize=9.05, labelcolor=MUTED, handletextpad=.46, columnspacing=1.28)
        for col, (_, metric, name, note) in enumerate(PANELS):
            lower, upper = limits(curves, metric)
            for row, cohort in enumerate(STRATA):
                ax = axes[row, col]
                ax.set(xlim=(52, 268), ylim=(lower, upper), xticks=AGES)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                ax.grid(axis="y", color=GRID, linewidth=.73)
                ax.set_axisbelow(True)
                ax.tick_params(length=0, pad=5, labelsize=8.6, colors=MUTED, labelbottom=bool(row))
                if not row:
                    ax.set_title(name, loc="left", color=INK, fontsize=12.25, fontweight="bold", pad=17)
                    ax.text(0, 1.016, note, transform=ax.transAxes, color=MUTED, fontsize=8.4)
                else:
                    ax.set_xlabel("Training update", color=MUTED, fontsize=9.1, labelpad=5)
                for i, (seed, mark) in enumerate(zip(SEEDS, MARKS, strict=True)):
                    for j, arm in enumerate(ARMS):
                        style = ARM_STYLE[arm]
                        x = [age + (i - 1) * 2.5 + (j - .5) * 2 for age in AGES]
                        ax.plot(x, curves[cohort, metric][seed][arm], linewidth=1.34, markersize=4.15,
                                marker=mark, markerfacecolor=style["color"] if j == 0 else "white",
                                color=style["color"], linestyle=style["linestyle"], alpha=.91)
        for i, name in enumerate(STRATA):
            pos = axes[i, 0].get_position()
            fig.text(.046, .5 * (pos.y0 + pos.y1), f"{name.capitalize()}\n{populations[name]} families", va="center",
                     color=INK, fontweight="bold", fontsize=9.2, linespacing=1.3)
        fig.add_artist(Line2D((.062, .962), (.17, .17), transform=fig.transFigure, color=GRID, linewidth=1))
        fig.text(.062, .139, "Pooled change from 64 to 256 · SiLU minus linear · percentage points with paired 95% intervals",
                 color=INK, fontsize=9.3, fontweight="bold")
        for i, (label, value, bounds) in enumerate(effects):
            fig.text((.062, .372, .682)[i], .102, f"{label}  {points((value,))} [{points(bounds)}]",
                     color=MUTED, fontsize=8.8)
        fig.text(.062, .048, "Each column shares one percentage scale across strata. Markers are offset around the four saved updates.",
                 color=MUTED, fontsize=8.6)
        metadata = f"HotpotQA archived development geometry receipt SHA-256 {receipt_pin}"
        fig.savefig(paths[0], dpi=230, metadata={"Software": "KAM scientific figures", "Description": metadata})
        fig.savefig(paths[1], metadata={"Creator": "KAM scientific figures", "Subject": metadata,
                                       "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="file stem for PNG and PDF")
    args = parser.parse_args()
    render(*open_receipt(args.receipt, args.receipt_sha256), args.output, args.receipt_sha256)


if __name__ == "__main__":
    main()
