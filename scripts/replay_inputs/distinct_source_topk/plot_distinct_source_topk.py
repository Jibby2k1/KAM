"""Render the frozen aggregate for generated exact-source top-four retrieval."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

RECEIPT = "04c63690d88d1738eaefc5f0113e526ea304f69e811f6aa5d43e0140b6e41d06"
PROTOCOL = "4c1cb6006cbd15f41f0ebe18ad401b4092efd508d568fda11001e9a5dc908584"
FIT_LOCK = "3487cf2e470bcf7d9551f3c7eadb3576239eba238fe6b33a62e110d930d18b55"
AGES = (0, 16, 64, 256)
SEEDS = tuple(range(819201, 819213))
ARMS = ("slot", "group_sum", "group_mean")
STRICT = "strict_all_registered_views"
KL = "predictive_kl_foil_heavy_to_gold_heavy"
MSE = "twin_mean_squared_logit_change"
GROUPINGS = ("fine_observed_source_ids", "misused_coarse_document_tag")
INK, MUTED, GRID = "#192d37", "#455b68", "#dce5ea"
COLORS = ("#465469", "#a04c2e", "#007466")
MARKERS = ("o", "s", "D")
DASHES = ("--", ":", "-")
LABELS = ("Physical slots", "Distinct groups, sum", "Distinct groups, mean")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def number(value, limit=float("inf")):
    require(type(value) in (int, float) and isfinite(value) and 0. <= value <= limit,
            f"Invalid aggregate number within [0, {limit}]")
    return value


def extent(values):
    return mean(values), min(values), max(values)


def load(path):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == RECEIPT, "Input does not match the approved held aggregate SHA-256")
    receipt = json.loads(data)
    fits = receipt["fixed_fits"]
    require(receipt["study"] == "kam-distinct-source-topk-v1" and receipt["phase"] == "held_aggregate_v1"
            and receipt["protocol_sha256"] == PROTOCOL and receipt["fit_lock_sha256"] == FIT_LOCK
            and receipt["generated_only"] is True and receipt["parameters_per_arm"] == 144
            and tuple(fit["seed"] for fit in fits) == SEEDS,
            "Missing frozen study, fit or input authority")
    require(all(fit["source_families_per_held_panel"] == 1024 and set(fit["arms"]) == set(ARMS)
                and all(set(fit["arms"][arm]["trajectory"]) == set(map(str, AGES)) for arm in ARMS)
                for fit in fits), "Incomplete registered learning trajectories")

    trajectories = {}
    terminal_kl = {}
    for policy in ARMS:
        trajectories[policy] = []
        for age in AGES:
            strict = [number(fit["arms"][policy]["trajectory"][str(age)]["metrics"]["clone"][STRICT], 1.)
                      for fit in fits]
            require(all(int(1024 * value) == 1024 * value for value in strict), "Nonintegral family count")
            trajectories[policy].append(extent(strict))
        require(trajectories[policy][-1] == (1., 1., 1.), "Unexpected registered endpoint")
        values = []
        for fit in fits:
            for trained_arm in ARMS:
                row = fit["arms"][trained_arm]["trajectory"]["256"]
                replay = (row["metrics"]["clone"] if policy == trained_arm
                          else row["same_weights_rerouted_clone_shift"][policy])
                require(replay[STRICT] == 1., "Terminal rerouted strict accuracy changed")
                values.append(number(replay[KL]))
        require((all(value == 0. for value in values) if policy == "group_mean"
                 else all(value > 0. for value in values)), "Exact clone-count prediction check changed")
        terminal_kl[policy] = extent(values)

    grouping_mse = {}
    for grouping in GROUPINGS:
        values = []
        for fit in fits:
            row = fit["arms"]["group_mean"]["trajectory"]["256"]
            grouping_row = row["heterogeneous_coarse_tag"][grouping]
            require(grouping_row["strict_all_views"] == 1.
                    and row["corroborating"]["both_independent_equal_payload_sources_retained"] == 1.,
                    "Expected matched terminal classification or corroboration guard changed")
            values.append(number(grouping_row[MSE]))
        grouping_mse[grouping] = extent(values)
    require(grouping_mse[GROUPINGS[0]] == (0., 0., 0.) and grouping_mse[GROUPINGS[1]][1] > 0.,
            "Expected exact-source versus coarse-ID geometry changed")

    primary = receipt["primary"]
    require(primary["advance"] is False and primary["draws"] == 20000
            and primary["bootstrap_seed"] == 901259 and primary["whole_family_paired"] is True
            and primary["fixed_fit_blocks"] is True
            and set(primary["contrasts"]) == {"shift_group_mean_minus_slot", "shift_group_mean_minus_group_sum",
                                              "id_group_mean_minus_slot"}, "Wrong decision or bootstrap authority")
    require(all(contrast["gain"] == 0. and contrast["simultaneous_interval"] == [0., 0.]
                and contrast["positive_fixed_fits"] == 0 and contrast["by_fit"] == [0.] * len(SEEDS)
                for contrast in primary["contrasts"].values()), "Terminal decision card does not match contrasts")
    return trajectories, terminal_kl, grouping_mse


def axes_style(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.75)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#94a6af")
    axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=6)
    axis.minorticks_off()
    axis.yaxis.label.set_color(MUTED)
    axis.xaxis.label.set_color(MUTED)


def panel_title(axis, letter, title, subtitle):
    axis.text(0., 1.155, letter, transform=axis.transAxes, fontsize=10, weight="bold", color="#007466",
              va="bottom")
    axis.text(.069, 1.155, title, transform=axis.transAxes, fontsize=12.0, weight="bold", color=INK,
              va="bottom")
    axis.text(0., 1.052, subtitle, transform=axis.transAxes, fontsize=8.9, color=MUTED, va="bottom")


def label_area(axis, color, text, xy, offset):
    axis.annotate(text, xy, xytext=offset, textcoords="offset points", color=color, fontsize=9, weight="bold",
                  ha="center", va="center", annotation_clip=False)


def interval(axis, x, support, color, *, cap=3):
    avg, low, high = support
    return axis.errorbar(x, avg, yerr=[[avg-low], [high-avg]], fmt="none", ecolor=color, elinewidth=1.2,
                         capsize=cap, capthick=1.2, alpha=.8, clip_on=False, zorder=4)


def learning(axis, trajectory):
    axes_style(axis)
    panel_title(axis, "A", "An early lead, then a perfect tie", "Strict accuracy on both clone-count layouts and both orders")
    axis.set(xlim=(-.20, 3.22), ylim=(0, 1.09), xticks=range(len(AGES)), xticklabels=AGES,
             yticks=(0, .25, .50, .75, 1.), xlabel="Optimizer update")
    axis.yaxis.set_major_formatter(PercentFormatter(1.))
    for step in (1, 3):
        axis.axvline(step, color=GRID, linestyle=":", linewidth=1., zorder=0)
    for index, (name, color, mark, dash) in enumerate(zip(ARMS, COLORS, MARKERS, DASHES, strict=True)):
        stats = trajectory[name]
        shift = (index-1)*.052
        abscissae = [i+shift for i in range(len(AGES))]
        axis.plot(abscissae, [avg for avg, _, _ in stats], color=color, marker=mark, linestyle=dash,
                  linewidth=1.7, markersize=5.1, markeredgecolor=color, markerfacecolor="white", clip_on=False)
        for x, support in zip(abscissae, stats, strict=True):
            if support[1] != support[2]:
                interval(axis, x, support, color, cap=2)
    for i, (name, color) in enumerate(zip(ARMS, COLORS, strict=True)):
        value = trajectory[name][1][0]
        label_area(axis, color, f"{value:.1%}", (1+(i-1)*.052, value),
                   (19, 9 if value < .25 else -14))
    label_area(axis, INK, "100% each", (3, 1), (-14, 12))


def bars(axis, available, labels, colors, *, ylim, yticks, outputs):
    axes_style(axis)
    axis.set(xlim=(-.53, len(available)-.47), ylim=ylim, yticks=yticks, xticks=range(len(labels)), xticklabels=labels)
    for x, (support, color, output) in enumerate(zip(available, colors, outputs, strict=True)):
        avg, low, high = support
        axis.bar(x, avg, width=.46, color=color, alpha=.87, zorder=2)
        if low != high:
            interval(axis, x, support, color)
        if avg == 0.:
            axis.plot([x-.105, x+.105], [0., 0.], color=color, linewidth=2.4, solid_capstyle="round",
                      clip_on=False, zorder=5)
        label_area(axis, color, output, (x, high), (0, 11))


def render(data, outfile):
    curves, divergences, grouping = data
    style = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "pdf.use14corefonts": False,
             "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True}
    with matplotlib.rc_context(style):
        figure = plt.figure(figsize=(13.1, 4.9))
        grid = figure.add_gridspec(1, 3, left=.065, right=.977, bottom=.239, top=.700,
                                  width_ratios=(1.45, 1., 1.), wspace=.38)
        ax_a, ax_b, ax_c = [figure.add_subplot(grid[0, i]) for i in range(3)]
        learning(ax_a, curves)
        panel_title(ax_b, "B", "Counts alter predictions", "Same scores at update 256 · predictive KL (nats)")
        bars(ax_b, [divergences[arm] for arm in ARMS], ("Physical\nslots", "Distinct\nsum", "Distinct\nmean"),
             COLORS, ylim=(0, .51), yticks=(0, .15, .30, .45),
             outputs=[f"{divergences[arm][0]:.3f}" if divergences[arm][0] else "0 exact" for arm in ARMS])
        panel_title(ax_c, "C", "Group identity matters", "Distinct mean at update 256 · logit MSE")
        bars(ax_c, [grouping[name] for name in GROUPINGS], ("Exact\nsource IDs", "Coarse\ndocument tag"),
             (COLORS[2], COLORS[1]), ylim=(0, 1.46), yticks=(0, .4, .8, 1.2),
             outputs=["0 exact", f"{grouping[GROUPINGS[1]][0]:.2f}"])
        figure.text(.064, .950, "Normalizing clone count helps early retrieval", color=INK,
                    fontsize=21, weight="bold", va="top")
        figure.text(.065, .874, "Generated exact replicas with known source identity · 12 fixed paired fits · "
                    "1,024 held families per fit and panel", color=MUTED, fontsize=10.4, va="top")
        handles = [Line2D([], [], color=color, marker=mark, linestyle=dash, markersize=5,
                          markerfacecolor="white", linewidth=1.6, label=name)
                   for name, color, mark, dash in zip(LABELS, COLORS, MARKERS, DASHES, strict=True)]
        figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(.064, .116), ncol=3,
                      frameon=False, borderaxespad=0., columnspacing=1.2, handlelength=2.0,
                      labelcolor=MUTED, fontsize=9)
        figure.add_artist(Line2D([.065, .978], [.109, .109], color=GRID, linewidth=.85,
                                 transform=figure.transFigure))
        figure.text(.065, .077,
                    "Primary terminal gain versus either control  0.00 pp  [0.00, 0.00] simultaneous 95% interval  ·  "
                    "+5 pp required  ·  0/12 positive fits", color=INK, fontsize=9.2, weight="bold", va="center")
        figure.text(.065, .040,
                    "Early accuracy and diagnostics are secondary. Whiskers show the fixed-fit min–max "
                    "(36 checkpoints in B). KL compares foil-heavy to evidence-heavy layouts.",
                    color=MUTED, fontsize=8.5, va="center")
        provenance = f"Frozen aggregate SHA-256 {RECEIPT}"
        figure.savefig(outfile.with_suffix(".png"), dpi=300,
                       metadata={"Software": "KAM research figures", "Description": provenance})
        figure.savefig(outfile.with_suffix(".pdf"),
                       metadata={"Creator": "KAM research figures", "Title": "Distinct-source top-four retrieval",
                                 "Subject": provenance, "CreationDate": None, "ModDate": None})
        plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Approved held aggregate JSON")
    parser.add_argument("--output", type=Path, required=True, help="Output stem for PDF and PNG")
    args = parser.parse_args()
    render(load(args.input), args.output)


if __name__ == "__main__":
    main()
