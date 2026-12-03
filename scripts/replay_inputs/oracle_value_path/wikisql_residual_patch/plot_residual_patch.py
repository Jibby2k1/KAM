"""Render an aggregate-only figure for the matched WikiSQL residual-patch study."""

from argparse import ArgumentParser
from html import escape
from itertools import accumulate
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


INK = "#222832"
MUTED = "#505a69"
LINE = "#d7dde6"
PANEL = "#f5f7fa"
BLUE = "#285c9e"
TEAL = "#1a6040"
AMBER = "#9a4b19"


def pp(value):
    if abs(value) < 0.00005:
        return "0.0"
    return f"{100 * value:+.1f}".replace("-", "−")


def paired_plot(ax, effects):
    rows = list(reversed(effects))
    limit = max(0.05,
                *(abs(value) for row in effects for value in (*row["interval"], row["estimate"])))
    ax.axvline(0, color=MUTED, linewidth=1.05, zorder=1)
    for index, result in enumerate(rows):
        estimate = result["estimate"]
        low, high = result["interval"]
        color = result["color"]
        ax.plot([100 * low, 100 * high], [index, index], color=color, linewidth=1.8,
                solid_capstyle="round", zorder=2)
        ax.scatter([100 * estimate], [index], edgecolors=color, facecolors=color, s=39,
                   linewidths=1.3, marker=result["marker"], zorder=3)
        ax.text(1.035, index, f"{pp(estimate)}  [{pp(low)}, {pp(high)}]",
                transform=ax.get_yaxis_transform(), color=INK, fontsize=9, va="center",
                fontfamily="DejaVu Sans Mono")
    ax.set_xlim(-114 * limit, 114 * limit)
    ax.set_ylim(-0.55, len(rows) - 0.25)
    ax.set_yticks(range(len(rows)), [result["label"] for result in rows])
    ax.tick_params(axis="y", left=False, pad=9, labelcolor=INK)
    ax.tick_params(axis="x", length=3, labelcolor=MUTED)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.grid(axis="y", color=PANEL, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.set_xlabel("Change in strict fact-following (percentage points)", labelpad=9)


def read(path):
    return json.loads(path.read_text())


def proportion_metric(entry, count):
    rate, low, high = map(float, (entry["follow_mean"], *entry["follow_95_interval"]))
    if not 0 <= low <= rate <= high <= 1 or not math.isclose(rate, entry["follow_count"] / count):
        raise ValueError("inconsistent follow counts or intervals in the aggregate receipt")
    return rate, low, high


def interval_point(axis, x, item, color, marker, face=None):
    value, low, high = (100 * component for component in item)
    axis.errorbar(x, value, yerr=[[value - low], [high - value]], fmt=marker,
                  color=color, markersize=6.8, markerfacecolor=face or color,
                  markeredgewidth=1.4, elinewidth=1.48, capsize=3.1,
                  capthick=1.2, zorder=4)


def interim_plot(competence, oracle, outputs):
    seeds = competence["seeds"]
    groups = competence["held_pairs"]
    if (competence["protocol"] != "kam-wikisql-gold-flash-v1"
            or oracle["protocol"] != "kam-wikisql-compact-oracle-value-v1"
            or oracle["seeds"] != seeds or oracle["common_pairs"] != groups
            or oracle["planned_pairs"] != groups):
        raise ValueError("the interim figure requires complete matched rosters and registered protocols")
    observations = groups * len(seeds)
    views, arms = competence["views"], oracle["arms"]
    left_panel = (
        ("Correct row supplied", BLUE, "o", tuple(proportion_metric(views[key], observations)
                                                  for key in ("gold_short", "gold_8k"))),
        ("Complete table", AMBER, "D", tuple(proportion_metric(views[key], observations)
                                              for key in ("native_short", "native_8k"))),
    )
    compact_names = ("flash", "protected", "sham", "oracle",
                     "dense_value_sham_same_route", "dense_value_oracle")
    compact = [proportion_metric(arms[key], observations) for key in compact_names]

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.2,
                         "text.color": INK, "axes.labelcolor": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "wikisql-oracle-fact-following",
                         "pdf.fonttype": 42}):
        figure, (layout, edits) = plt.subplots(1, 2, figsize=(10.6, 5.35), sharey=True,
                                               gridspec_kw={"width_ratios": [0.82, 1.45]},
                                               facecolor="white")
        figure.subplots_adjust(left=0.084, right=0.975, top=0.741, bottom=0.273, wspace=0.15)
        figure.text(0.082, 0.955, "How often did the reader follow a changed table fact?",
                    fontsize=20.2, fontweight="bold", va="top")
        figure.text(0.082, 0.896, f"{groups} held WikiSQL questions, {len(seeds)} fixed fits on each layout",
                    fontsize=11, color=MUTED, va="top")
        for axis, heading in ((layout, "Full Flash across layouts"),
                              (edits, "Matched interventions on compact prompts")):
            axis.set_title(heading, fontsize=12, fontweight="bold", loc="left", pad=14)
            axis.set_ylim(-5, 101)
            axis.set_yticks(range(0, 101, 20))
            axis.set_yticklabels([f"{tick}%" for tick in range(0, 101, 20)])
            axis.grid(axis="y", color=LINE, linewidth=0.78)
            axis.set_axisbelow(True)
            axis.spines[["top", "left", "right"]].set_visible(False)
            axis.spines["bottom"].set_color(LINE)
            axis.tick_params(axis="both", length=0, pad=8, labelcolor=MUTED)
        layout.set_ylabel("Strict fact-following", labelpad=12)
        legend = []
        for shift, style, (name, color, marker, items) in zip((-0.075, 0.075), ("-", "--"), left_panel,
                                                             strict=True):
            xs = (shift, 1 + shift)
            points = tuple(100 * item[0] for item in items)
            trace, = layout.plot(xs, points, color=color, linewidth=1.35, linestyle=style,
                                  marker=marker, markersize=4.7, label=name, zorder=3)
            legend.append(trace)
            for x, item in zip(xs, items, strict=True):
                interval_point(layout, x, item, color, marker)
            layout.annotate(f"{points[0]:.1f}%", (xs[0], points[0]), xytext=(-11 if shift < 0 else 11, 12),
                            textcoords="offset points", ha="right" if shift < 0 else "left",
                            color=color, fontsize=9.9)
        layout.annotate("0% for both", (1, 0), xytext=(0, 11), textcoords="offset points",
                        color=INK, ha="center", fontsize=9.8,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1})
        layout.set_xticks((0, 1), ("Original short\nprompts", "Newline-padded\n8,192 tokens"))
        layout.set_xlim(-0.43, 1.43)
        layout.legend(handles=legend, loc="upper right", bbox_to_anchor=(1.0, 1.015),
                      frameon=False, fontsize=9.5, handlelength=2.1)

        for x, item in enumerate(compact):
            color = BLUE if x == 0 else ("#687b86" if x == 1 else TEAL)
            marker = "D" if x in (2, 4) else "o"
            interval_point(edits, x, item, color, marker, "white" if marker == "D" else color)
            edits.annotate(f"{100 * item[0]:.1f}%", (x, 100 * item[2]),
                           xytext=(0, 7), textcoords="offset points",
                           ha="center", color=INK, fontsize=9.7)
        for boundary in (1.5, 3.5):
            edits.axvline(boundary, color=LINE, linewidth=1.0, zorder=1)
        edits.set_xlim(-0.45, 5.45)
        edits.set_xticks(range(6), ("Full\nFlash", "Stock\nprotected", "Background\naddress",
                                   "Answer-cell\naddress", "Background\nvalues", "Answer-cell\nvalues"))
        edits.tick_params(axis="x", labelsize=9.3)

        address = oracle["contrasts"]["address_over_address_sham"]["follow_change"]
        values = oracle["contrasts"]["bridge_value_over_address"]["follow_change"]
        value_sham = oracle["contrasts"]["bridge_value_over_value_sham"]["follow_change"]
        figure.text(0.082, 0.135,
                    f"Cell vs. background address  {pp(address)} pp"
                    f"   ·   Cell values vs. address alone  {pp(values)} pp"
                    f"   ·   Cell vs. background values  {pp(value_sham)} pp",
                    fontsize=10, fontweight="bold", color=INK)
        figure.text(0.082, 0.086,
                    "Strict success requires both answer orders before and after the cell edit. Vertical bars show 95% intervals resampled by question.",
                    fontsize=9.2, color=MUTED)
        figure.text(0.082, 0.044,
                    "The compact intervention uses a different layout. Both value transplants keep the same answer-cell route.",
                    fontsize=9.2, color=MUTED)
        save(figure, outputs, "WikiSQL fact-following across layouts and matched interventions")
        plt.close(figure)


def save(figure, outputs, title):
    for path in outputs:
        metadata = {"Title": title}
        if path.suffix == ".svg":
            metadata["Date"] = None
        elif path.suffix == ".pdf":
            metadata.update(CreationDate=None, ModDate=None)
        figure.savefig(path, metadata=metadata, dpi=180)


PATCH_PROTOCOL = "kam-wikisql-strict-short-residual-patch-v1"
SPECTRUM_SCHEMA = "kam-wikisql-residual-parameter-geometry-v1"
POSITIONS = {
    "cell": ("Answer-cell row", BLUE, "o"),
    "answer": ("Final query row", TEAL, "D"),
}
SITES = ("8", "16", "24")


def allowed_receipt(data, protocol, fixture):
    if data.get("protocol") != protocol:
        raise ValueError("unexpected residual-patch protocol")
    if bool(data.get("synthetic", False)) != fixture:
        raise ValueError("mark generated inputs explicitly and pass --synthetic")


def primary_effects(data):
    effects = []
    for site in SITES:
        for position, (name, color, marker) in POSITIONS.items():
            contrast = data["contrasts"][site][position + "_over_control"]
            estimate = float(contrast["follow_change"])
            bounds = tuple(map(float, contrast["follow_95_simultaneous_interval"]))
            if (not all(map(math.isfinite, (estimate, *bounds)))
                    or not -1 <= estimate <= 1 or not bounds[0] <= estimate <= bounds[1]):
                raise ValueError("invalid simultaneously covered effect")
            effects.append({"label": f"Block {int(site) + 1}  ·  {name}", "estimate": estimate,
                            "interval": bounds, "color": color, "marker": marker})
    return effects


def residual_geometry(ax, data, quantity, title, reference, legend=False):
    x = [int(site) + 1 for site in SITES]
    for key, (name, color, marker) in POSITIONS.items():
        y = [float(data[site][key][quantity]) for site in SITES]
        if not all(map(math.isfinite, y)):
            raise ValueError("nonfinite aggregate geometry")
        ax.plot(x, y, color=color, marker=marker, linewidth=1.6, markersize=5, label=name)
    ax.axhline(reference, color=MUTED, linewidth=0.9, linestyle="--", zorder=0)
    ax.set_title(title, loc="left", fontsize=10.8, color=INK, fontweight="bold", pad=7)
    ax.set_xticks(x)
    ax.set_xlabel("After decoder block")
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(LINE)
    ax.tick_params(axis="both", colors=MUTED, length=2.8)
    ax.grid(axis="y", color=PANEL, linewidth=0.85)
    if legend:
        ax.legend(loc="best", frameon=False, fontsize=8.5, handlelength=1.65)


def patch_plot(data, outputs, fixture):
    allowed_receipt(data, PATCH_PROTOCOL, fixture)
    effects = primary_effects(data)
    count = data["groups"] * len(data["seeds"])
    additions = {key: dict(data["baselines"][key], follow_mean=data["baselines"][key]["follow"])
                 for key in ("flash", "protected")}
    flash, protected = [proportion_metric(additions[key], count)[0] * 100 for key in ("flash", "protected")]
    geometry = data.get("fact_geometry")
    height = 7.8 if geometry else 5.25
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK,
                         "axes.labelcolor": INK, "svg.fonttype": "none",
                         "svg.hashsalt": "wikisql-residual-localization", "pdf.fonttype": 42}):
        figure = plt.figure(figsize=(10, height), facecolor="white")
        figure.text(0.066, 1 - 0.30 / height, "Where does a Flash residual patch help the reader?",
                    fontsize=20, fontweight="bold", va="top")
        context = (f'{data["groups"]} held WikiSQL pairs · {len(data["seeds"])} fixed fits · '
                   f'Full Flash {flash:.1f}% · Protected {protected:.1f}%')
        figure.text(0.066, 1 - 0.72 / height,
                    "SYNTHETIC FIXTURE · Illustrative numbers only" if fixture else context,
                    fontsize=10.2, color=AMBER if fixture else MUTED, va="top")
        figure.text(0.066, 1 - 1.15 / height, "Effect of copying the Flash state",
                    fontsize=13, fontweight="bold", va="top")
        axis = figure.add_axes((0.284, 1 - 4.12 / height, 0.48, 2.72 / height))
        paired_plot(axis, effects)
        figure.text(0.066, 1 - 4.79 / height,
                    "The control edits the same position at a matched target norm. Lines give simultaneous 95% intervals.",
                    fontsize=9.3, color=MUTED, va="top")
        if geometry:
            figure.text(0.066, 1 - 5.02 / height, "Where is the changed fact represented?",
                        fontsize=13, fontweight="bold", va="top")
            a = figure.add_axes((0.109, 0.133, 0.365, 0.157))
            b = figure.add_axes((0.575, 0.133, 0.365, 0.157))
            residual_geometry(a, geometry, "protected_to_flash_norm_ratio",
                              "Protected / Flash change size", 1, legend=True)
            residual_geometry(b, geometry, "flash_aligned_fraction",
                              "Projection onto the Flash fact direction", 1)
            figure.text(0.066, 0.046,
                        "Measures use the change from the factual to the edited prompt. A value of 1 matches the Flash reference.",
                        fontsize=9.2, color=MUTED)
        save(figure, outputs, "Matched WikiSQL residual patches and fact representation")
        plt.close(figure)


def pooled_spectrum(entries, width):
    curves = []
    for entry in entries:
        energy = [float(value) for value in entry["squared_singular_energy"]]
        if (len(energy) != width or not all(0 <= value <= 1 for value in energy)
                or not (math.isclose(sum(energy), 1, abs_tol=1e-9) or not any(energy))):
            raise ValueError("invalid normalized squared spectrum")
        curves.append([0., *accumulate(energy)])
    return [median(values) for values in zip(*curves, strict=True)]


def parameter_plot(snapshots, outputs, fixture):
    if (len(snapshots) != 3 or len({row["seed"] for row in snapshots}) != 3
            or any(row.get("schema") != SPECTRUM_SCHEMA
                   or bool(row.get("synthetic", False)) != fixture for row in snapshots)):
        raise ValueError("expect three distinct aggregate parameter receipts with consistent fixture tags")
    layers, width = (7, 15, 23, 31), 64
    if any(tuple(layer["layer"] for layer in row["layers"]) != layers
           or row["adapter_width"] != width for row in snapshots):
        raise ValueError("the frozen adapter layer or width roster changed")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.2,
                         "text.color": INK, "axes.labelcolor": INK,
                         "svg.fonttype": "none", "pdf.fonttype": 42}):
        figure, axes = plt.subplots(2, 2, figsize=(9.6, 6.5), sharex=True, sharey=True, facecolor="white")
        figure.subplots_adjust(left=0.12, right=0.97, bottom=0.233, top=0.79, wspace=0.14, hspace=0.32)
        figure.text(0.12, 0.961, "How does training change the adapter’s value output?",
                    fontsize=17.4, fontweight="bold", va="top")
        subtitle = ("SYNTHETIC FIXTURE · Illustrative spectra only" if fixture else
                    "Before and after endpoint training · Median of three matched fits")
        figure.text(0.12, 0.901, subtitle, fontsize=10.2, color=AMBER if fixture else MUTED, va="top")
        for index, (axis, layer) in enumerate(zip(axes.flat, layers, strict=True)):
            group = [snapshot["layers"][index] for snapshot in snapshots]
            before = pooled_spectrum([entry["prior_single_token_ov"] for entry in group], width)
            after = pooled_spectrum([entry["single_token_ov"] for entry in group], width)
            rank_before, rank_after = (median(entry[field]["rank_90_energy"] for entry in group)
                                        for field in ("prior_single_token_ov", "single_token_ov"))
            displacement = median(entry["single_token_ov_continuation_change"]["relative_to_prior_frobenius"]
                                  for entry in group)
            if not math.isfinite(displacement) or not 0 <= displacement:
                raise ValueError("invalid measured parameter displacement")
            axis.plot(range(width + 1), before, label="Before endpoint training", color=BLUE,
                      linewidth=1.5, linestyle="--")
            axis.plot(range(width + 1), after, label="After endpoint training", color=TEAL, linewidth=1.8)
            axis.axhline(0.9, color=MUTED, linewidth=0.9, linestyle=":", zorder=0)
            axis.set_title(f"Block {layer + 1}", loc="left", fontsize=11.5, fontweight="bold", pad=5)
            axis.text(0.965, 0.112, f"90% rank {rank_before:g} → {rank_after:g}"
                      f"\nMap displacement {100 * displacement:.1f}%",
                      transform=axis.transAxes, ha="right", va="bottom", fontsize=8.9, color=MUTED)
            axis.set_xlim(0, width)
            axis.set_ylim(0, 1.035)
            axis.set_xticks([0, 16, 32, 48, 64])
            axis.set_yticks([0, .25, .5, .75, 1])
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            axis.spines[["right", "top"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color(LINE)
            axis.grid(axis="y", color=PANEL, linewidth=0.85)
            axis.tick_params(axis="both", length=3, colors=MUTED)
        figure.supylabel("Cumulative squared operator strength", x=0.032, y=0.51, fontsize=10.5)
        figure.supxlabel("Singular directions kept (out of 64)", y=0.169, fontsize=10.4)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.084),
                      ncols=2, frameon=False, fontsize=9.5)
        figure.text(0.12, 0.063, "A steeper curve puts more of the map’s strength in fewer directions.",
                    fontsize=9.1, color=MUTED)
        figure.text(0.12, 0.035,
                    "Map displacement is the Frobenius norm of the update divided by the original map’s norm.",
                    fontsize=9.1, color=MUTED)
        save(figure, outputs, "Before-and-after value-output spectra of frozen WikiSQL adapters")
        plt.close(figure)


def course_details(data, output):
    rows = primary_effects(data)
    prefix = "<p><strong>Synthetic fixture.</strong> The values below are illustrative.</p>" if data.get("synthetic") else ""
    sections = []
    for site in SITES:
        block = int(site) + 1
        offset = SITES.index(site) * len(POSITIONS)
        entries = "".join(
            f'<tr><th scope="row">{escape(row["label"].split("·", 1)[1].strip())}</th>'
            f'<td>{pp(row["estimate"])}</td><td>{pp(row["interval"][0])} to {pp(row["interval"][1])}</td></tr>'
            for row in rows[offset:offset + len(POSITIONS)])
        sections.append(f'<details><summary>Show decoder block {block}</summary><table class="score-table">'
                        f'<caption>Changes in strict fact-following, in percentage points</caption><thead><tr>'
                        f'<th scope="col">Patch position</th><th scope="col">Change</th>'
                        f'<th scope="col">Simultaneous 95% interval</th></tr></thead><tbody>{entries}</tbody></table>'
                        f'</details>')
    output.write_text(prefix + "\n".join(sections) + "\n")


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    interim = commands.add_parser("interim", help="plot the published Flash and compact oracle results")
    interim.add_argument("--competence", type=Path, required=True)
    interim.add_argument("--oracle", type=Path, required=True)
    patch = commands.add_parser("patch", help="plot the paired residual-patch receipt")
    patch.add_argument("--receipt", type=Path, required=True)
    patch.add_argument("--course-details", type=Path, help="write an optional course HTML fragment with accessible tables")
    parameters = commands.add_parser("parameters", help="plot three frozen aggregate parameter receipts")
    parameters.add_argument("--receipt", type=Path, nargs=3, required=True)
    for command in (patch, parameters):
        command.add_argument("--synthetic", action="store_true", help="mark explicit generated fixtures throughout")
    for command in (interim, patch, parameters):
        command.add_argument("--out", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.phase == "interim":
        interim_plot(read(args.competence), read(args.oracle), args.out)
    elif args.phase == "patch":
        aggregate = read(args.receipt)
        patch_plot(aggregate, args.out, args.synthetic)
        if args.course_details is not None:
            course_details(aggregate, args.course_details)
    else:
        parameter_plot([read(path) for path in args.receipt], args.out, args.synthetic)


if __name__ == "__main__":
    main()
