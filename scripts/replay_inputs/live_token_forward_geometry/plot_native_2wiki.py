"""Plot the sealed independent 2Wiki native score and answer results."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


RESULT_PIN = "ae45847fd24f12c396390204a1c257378770b1afe4c8f3425d5dd1f064626229"
EXECUTION_PIN = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
PROTOCOL = "e8a27c0e42093d696dfeedd7d97d673d6115fa0ede1ce7db1e1413176cfbfa57"
HANDOFF = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
FITS = ("731201", "731211", "731221")
COUNTS = {"unlinked": 148, "linked": 19}
AGES = (64, 128, 192, 256)
ARMS = ("top4-linear", "top4-silu")
LINE_STYLE = {ARMS[0]: ("Top-four linear", "#244965", "o"), ARMS[1]: ("Top-four SiLU", "#b14929", "D")}
PRIMARY = "gold_vs_null_auc"
SHORTLIST = "gold_shortlist_hit_fraction"
ANSWER = "strict_both_order_accuracy"
INK, MUTED, GRID, TARGET = "#192e3b", "#466374", "#dce7eb", "#b96425"
STAMP = datetime(2026, 12, 4, tzinfo=timezone.utc)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(path, expected):
    contents = path.read_bytes()
    require(sha256(contents).hexdigest() == expected, "wrong sealed 2Wiki result or execution companion")
    return json.loads(contents)


def effect(value):
    mean = value["mean"]
    lo, hi = value["paired_component_95_interval"]
    require(all(type(x) in (int, float) and math.isfinite(x) for x in (mean, lo, hi)) and lo <= hi,
            "invalid sealed whole-component estimate")
    return tuple(100 * x for x in (mean, lo, hi))


def decode(receipt, execution):
    data = read_pinned(receipt, RESULT_PIN)
    jobs = read_pinned(execution, EXECUTION_PIN)
    require(data["study"] == "kam-2wiki-native-forward-result-v1" and data["native_protocol_sha256"] == PROTOCOL
            and data["handoff_sha256"] == HANDOFF and tuple(data["ages"]) == AGES and tuple(data["arms"]) == ARMS
            and data["primary_target_fraction"] == .0025 and data["independent_panel_words_exact"] is True
            and data["private_rows_exported"] is False
            and data["bootstrap"]["draws_per_nonempty_cohort"] == 20_000 and data["bootstrap"]["pcg64_seed"] == 901237
            and data["validated_view_snapshots"] == 2 * sum(COUNTS.values()) * len(AGES) * len(ARMS) * len(FITS),
            "sealed 2Wiki primary or measurement geometry changed")
    require(jobs["result_sha256"] == RESULT_PIN and jobs["panel_handoff_sha256"] == HANDOFF
            and jobs["native_protocol_sha256"] == PROTOCOL and jobs["owner_records_exported"] is False
            and set(jobs["fits"]) == set(data["fixed_fits"]) == set(FITS), "wrong sealed execution companion")
    for seed in FITS:
        claimed, graded = jobs["fits"][seed], data["fixed_fits"][seed]
        require(claimed["job_id_raw"] == graded["job_id"] and claimed["terminal_sha256"] == graded["terminal_sha256"]
                and claimed["reducer_accounting_row_sha256"] == graded["accounting_sha256"],
                "companion fails its independent fit and accounting join")

    output = {}
    for cohort, count in COUNTS.items():
        group = data["statistics"][cohort]
        require(group["families"] == count and set(group["trajectories"]) == {*FITS, "paired_fits_mean"},
                "a registered source component or fitted seed is missing")
        by_arm = group["trajectories"]["paired_fits_mean"]
        series = {metric: {} for metric in (PRIMARY, SHORTLIST, ANSWER)}
        for arm in ARMS:
            for metric in series:
                values = [by_arm[arm][str(age)][metric] for age in AGES]
                require(all(type(x) in (float, int) and 0 <= x <= 1 for x in values), "invalid sealed trajectory")
                series[metric][arm] = [100 * x for x in values]
        change = group["contrasts"]["endpoint_interaction"]
        estimates = {seed: effect(change[seed][PRIMARY]) for seed in (*FITS, "paired_fits_mean")}
        linear, silu = (series[PRIMARY][arm] for arm in ARMS)
        from_levels = (silu[-1] - silu[0]) - (linear[-1] - linear[0])
        require(math.isclose(estimates["paired_fits_mean"][0], from_levels, abs_tol=1e-12),
                "sealed age levels do not reproduce the endpoint interaction")
        require(math.isclose(estimates["paired_fits_mean"][0],
                             math.fsum(estimates[seed][0] for seed in FITS) / len(FITS), abs_tol=1e-12),
                "sealed pooled contrast does not average the fixed fits")
        output[cohort] = series, estimates

    m, lo, hi = effect(data["primary"])
    require((m, lo, hi) == output["unlinked"][1]["paired_fits_mean"] and lo < 0 < hi < .25
            and data["decisions"] == {"directional_positive": False, "excludes_positive_target": True,
                                      "positive_target_lower_bound": False},
            "wrong unlinked confirmatory decision or target crossing")
    return output


def format_pp(value, digits=2):
    result = f"{value:+.{digits}f}"
    return result.replace("-", "−")


def common_style(axis):
    axis.spines[["left", "right", "top"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)
    axis.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)


def format_percent(value, _):
    return f"{value:g}%"


def plot_trajectory(axis, values, title, ylim, yticks):
    common_style(axis)
    axis.grid(axis="y", color=GRID, linewidth=.85)
    axis.set(xlim=(49, 272), xticks=AGES, ylim=ylim, yticks=yticks, xlabel="Training updates")
    axis.set_title(title, color=INK, fontsize=12.2, fontweight="bold", loc="left", pad=12)
    axis.xaxis.label.set_color(MUTED)
    axis.xaxis.label.set_size(9.6)
    axis.yaxis.set_major_formatter(FuncFormatter(format_percent))
    for arm in ARMS:
        _, color, marker = LINE_STYLE[arm]
        axis.plot(AGES, values[arm], color=color, marker=marker, markerfacecolor="white",
                  markeredgewidth=1.35, markersize=4.9, linewidth=1.9)


def forest(axis, unlinked, linked):
    common_style(axis)
    axis.set(xlim=(-.303, .303), ylim=(0, 4.05), yticks=[], xticks=[-.25, -.125, 0, .125, .25],
             xticklabels=["−0.25", "−0.125", "0", "+0.125", "+0.25"],
             xlabel="SiLU change − linear change (percentage points)")
    axis.xaxis.label.set_color(MUTED)
    axis.xaxis.label.set_size(9.6)
    axis.set_title("64 → 256 interaction in direct evidence rank", color=INK, fontsize=12.2,
                   fontweight="bold", loc="left", pad=12)
    axis.axvline(0, color="#80949f", linewidth=1, zorder=1)
    axis.axvline(.25, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.1, zorder=1)
    clear = {"facecolor": "white", "edgecolor": "none", "pad": 1.4}
    axis.text(.25, 3.72, "+0.25 target", ha="center", color=TARGET, fontsize=8.8,
              fontweight="bold", bbox=clear, zorder=7)
    axis.axhline(1.62, color=GRID, linewidth=.85, zorder=1)

    for y, item, label, color in (
        (3.05, unlinked["paired_fits_mean"], "Unlinked primary  ·  148 families", "#244965"),
        (1.0, linked["paired_fits_mean"], "Linked descriptive  ·  19 families", "#647584"),
    ):
        mean, lo, hi = item
        axis.plot([lo, hi], [y, y], color=color, linewidth=2.1, solid_capstyle="round", zorder=4)
        axis.plot(mean, y, marker="o", color=color, markersize=6, zorder=5)
        axis.text(-.297, y + .36, label, color=color, fontsize=9.5, fontweight="bold", bbox=clear, zorder=7)
        axis.text(.292, y - .08, f"{format_pp(mean,3)} [{format_pp(lo,3)}, {format_pp(hi,3)}]",
                  color=color, ha="right", va="center", fontsize=9, bbox=clear, zorder=7)

    for seed, marker in zip(FITS, ("o", "s", "D"), strict=True):
        axis.plot(unlinked[seed][0], 2.05, marker=marker, linewidth=0, markerfacecolor="white",
                  markeredgecolor="#244965", markeredgewidth=1.25, markersize=4.7, zorder=5)
    axis.text(-.297, 2.25, "Three fixed-fit estimates", fontsize=8.8, color=MUTED)


def render(prefix, data):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "savefig.dpi": 220,
                         "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=(12, 7.7), facecolor="white")
        fig.text(.071, .951, "SiLU missed the prespecified evidence-ranking gain", fontsize=22, color=INK, fontweight="bold")
        fig.text(.071, .916, "Independent 2Wiki holdout · gold evidence ranked against a matched sentence in the same article",
                 fontsize=11.2, color=MUTED)
        leg = [Line2D([], [], color=color, marker=marker, markerfacecolor="white",
                      markeredgewidth=1.25, linewidth=1.9, label=label, markersize=4.8)
               for label, color, marker in LINE_STYLE.values()]
        fig.legend(handles=leg, loc="center left", bbox_to_anchor=(.062, .873), ncol=2,
                   fontsize=9.8, labelcolor=MUTED, frameon=False, handlelength=1.7, columnspacing=1.4)
        gs = fig.add_gridspec(2, 2, left=.113, right=.954, bottom=.133, top=.8, wspace=.29, hspace=.51)
        series, unlinked = data["unlinked"]
        _, linked = data["linked"]
        plot_trajectory(fig.add_subplot(gs[0, 0]), series[PRIMARY], "Unlinked primary · direct evidence rank",
                        (50.00, 51.10), [50, 50.25, 50.5, 50.75, 51])
        forest(fig.add_subplot(gs[0, 1]), unlinked, linked)
        fig.text(.071, .456, "Unlinked secondary measurements", fontsize=13.2, color=INK, fontweight="bold")
        plot_trajectory(fig.add_subplot(gs[1, 0]), series[SHORTLIST], "Evidence appears in the actual top four",
                        (10.2, 14.6), [10.5, 11.5, 12.5, 13.5, 14.5])
        answers = fig.add_subplot(gs[1, 1])
        plot_trajectory(answers, series[ANSWER], "Correct answer in both choice orders",
                        (74.9, 76.9), [75, 75.5, 76, 76.5])
        endpoint = series[ANSWER][ARMS[0]][-1]
        require(endpoint == series[ANSWER][ARMS[1]][-1], "sealed final answer tie changed")
        answers.annotate(f"Both {endpoint:.2f}%", (AGES[-1], endpoint), xytext=(-4, 13), textcoords="offset points",
                         ha="right", color=MUTED, fontsize=9.2,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
        fig.text(.071, .063, "Direct rank counts tied token pairs as half. Shortlist incidence uses native selected indices. Answer ties fail.",
                 color=MUTED, fontsize=9.4)
        fig.text(.071, .039, "Intervals use 20,000 paired whole-family draws with three fixed fits. Linked is descriptive. Trajectories show means.",
                 color=MUTED, fontsize=9.4)
        fig.savefig(prefix.with_suffix(".png"), metadata={"Software": "Matplotlib"})
        fig.savefig(prefix.with_suffix(".pdf"), metadata={"Creator": "KAM research", "Title": "Independent 2Wiki evidence ranking",
                                                         "CreationDate": STAMP, "ModDate": STAMP})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--receipt", type=Path, required=True)
    cli.add_argument("--execution", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    render(args.output, decode(args.receipt, args.execution))


if __name__ == "__main__":
    main()
