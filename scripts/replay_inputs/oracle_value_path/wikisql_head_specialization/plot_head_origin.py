"""Render the sealed WikiSQL stock head-origin comparison as PNG and PDF."""

from argparse import ArgumentParser
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from reduce_head_origin import FAMILIES, LAYERS, PROTOCOL_PIN, SEEDS, STUDY, read_pinned, require, strict_json


INK, MUTED, GRID = "#1c2d39", "#4c6272", "#dce7ec"
PARENT, ENDPOINT, SHARED = "#076e82", "#a74820", "#364855"
METRICS = ("mean_energy_share", "mean_total_projected_energy")
ROLE_NAMES = ("parent", "endpoint")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def near(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=2e-14)


def state_pair(row, expected_blocks):
    share, energy = (row[k] for k in METRICS)
    require(finite(share) and 0 <= share <= 1 + 2 * math.ulp(1.)
            and finite(energy) and energy >= 0
            and type(row["family_fit_blocks"]) is int and row["family_fit_blocks"] == expected_blocks,
            "invalid stock share, total energy or family/block denominator")
    return share, energy


def select(receipt):
    require(type(receipt) is dict and receipt.get("study") == STUDY and receipt.get("protocol_sha256") == PROTOCOL_PIN
            and receipt.get("families") == FAMILIES and receipt.get("fixed_fits") == list(SEEDS)
            and receipt.get("blocks_one_based") == list(LAYERS) and receipt.get("untouched_full_panel_evaluations") == 1
            and receipt.get("held_worlds_accessed") is False and receipt.get("answer_interventions_run") is False
            and receipt.get("all_native_stock_logit_and_margin_checks_passed") is True,
            "expected the approved pooled stock-only head origin receipt")
    states = receipt["states"]
    require(set(states) == {"untouched", *ROLE_NAMES}, "missing or extra stock condition")
    families_blocks = FAMILIES * len(LAYERS)
    role_rows = []
    for role in ROLE_NAMES:
        by_fit = states[role]["by_fit"]
        require(set(by_fit) == set(map(str, SEEDS)), "the stock role lost the exact fixed fits")
        individual = tuple(state_pair(by_fit[str(seed)], families_blocks) for seed in SEEDS)
        pooled = state_pair(states[role]["pooled"], families_blocks * len(SEEDS))
        for value, numbers in zip(pooled, zip(*individual, strict=True), strict=True):
            require(near(value, math.fsum(numbers) / len(numbers)), "the pooled stock value disagrees with fixed fits")
        role_rows.append(individual)
    parent, endpoint = role_rows
    base = state_pair(states["untouched"], families_blocks)
    differences = tuple(end[0] - before[0] for before, end in zip(parent, endpoint, strict=True))

    primary = receipt.get("primary_endpoint_minus_parent")
    threshold = None
    if primary is not None:
        mean, interval, by_fit = (primary[key] for key in ("mean", "paired_95_interval", "mean_by_fit"))
        require(finite(mean) and -1 <= mean <= 1 and near(mean, math.fsum(differences) / len(differences))
                and type(interval) is list and len(interval) == 2 and all(finite(value) for value in interval)
                and -1 <= interval[0] <= interval[1] <= 1 and set(by_fit) == set(map(str, SEEDS))
                and all(finite(by_fit[str(seed)]) and near(by_fit[str(seed)], expected)
                        for seed, expected in zip(SEEDS, differences, strict=True)),
                "the paired concentration contrast disagrees with the reported stock views")
        primary = (mean, *interval)
        threshold = receipt.get("thresholds", {}).get("minimum_energy_share_gain")
        require(threshold is None or (finite(threshold) and 0 < threshold <= 1),
                "invalid registered minimum concentration gain")
    return parent, endpoint, base, differences, primary, threshold


def pp(value, *, signed=False):
    value *= 100
    decimals = 2 if abs(value) >= .01 or value == 0 else min(6, math.ceil(-math.log10(abs(value))) + 1)
    return formatted(value, decimals, signed=signed)


def formatted(value, decimals, *, signed=False):
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return format(value, spec).replace("-", "−")


def precision(view_span, *, min_places=0):
    return max(min_places, min(7, math.ceil(-math.log10(view_span / 4))))


def axis_limits(values, *, bound=None):
    low, high = min(values), max(values)
    span = max(high - low, 1e-8) if high > low else max(abs(high) * .015, .001)
    view = [low - .14 * span, high + .14 * span]
    if bound is not None:
        view = [max(view[0], bound[0]), min(view[1], bound[1])]
    return view


def prettify(axis):
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=6)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.8)


def draw_states(axis, parent, endpoint, base, *, share):
    ticks = tuple(range(len(SEEDS), 0, -1))
    base_bound = (0., 1.) if share else (0., math.inf)
    axis.set(xlim=axis_limits([*parent, *endpoint, base], bound=base_bound), ylim=(.52, 3.63))
    axis.set_yticks(ticks)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    low, high = axis.get_xlim()
    if share:
        decimals = precision(100 * (high - low), min_places=1)
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=decimals))
    else:
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
        places = precision(high - low)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.{places}f}"))
    prettify(axis)
    axis.axvline(base, color=SHARED, linewidth=1.7, linestyle=(0, (3, 2)), zorder=2)
    for row, (old, new) in zip(ticks, zip(parent, endpoint, strict=True), strict=True):
        axis.plot([old, new], [row, row], color="#71818c", linewidth=1.4, zorder=3)
        axis.scatter(old, row, s=105, marker="o", edgecolors=PARENT, facecolors="white", linewidths=1.75, zorder=4, clip_on=False)
        axis.scatter(new, row, s=43, marker="D", edgecolors=ENDPOINT, facecolors=ENDPOINT, linewidths=1.3, zorder=5, clip_on=False)


def draw_primary(axis, note, primary, threshold):
    mean, low, high = (100 * value for value in primary)
    view = axis_limits([0., mean, low, high])
    axis.set(xlim=view, ylim=(-.55, .55), yticks=[])
    prettify(axis)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    decimals = precision(view[1] - view[0], min_places=2)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: formatted(value, decimals)))
    axis.axvline(0., color=SHARED, linewidth=1.15, linestyle=(0, (3, 2)), zorder=2)
    axis.hlines(0., low, high, color=PARENT, linewidth=2, zorder=4)
    axis.vlines([low, high], -.125, .125, color=PARENT, linewidth=1.4, zorder=4)
    axis.scatter(mean, 0., s=50, marker="D", color=ENDPOINT, zorder=5)
    axis.set_xlabel("Endpoint − parent (percentage points)", color=INK, fontsize=9.25, labelpad=6)
    if threshold is not None and view[0] <= 100 * threshold <= view[1]:
        axis.axvline(100 * threshold, color=ENDPOINT, linewidth=1, linestyle=(0, (1, 3)), zorder=2)
    note.set_axis_off()
    estimates = tuple(formatted(value, decimals, signed=True) for value in (mean, low, high))
    note.text(0, .69, f"{estimates[0]} pp  [{estimates[1]}, {estimates[2]}]",
              ha="left", va="center", color=INK, fontweight="bold", fontsize=10.4)
    note.text(0, .37, "95% paired interval across families", ha="left", va="center", color=MUTED, fontsize=9.05)
    if threshold is not None:
        note.text(0, .04, f"Registered minimum gain {100 * threshold:+g} pp", ha="left",
                  va="center", color=MUTED, fontsize=9.05)


def draw(data, output, receipt_sha256):
    parent, endpoint, base, differences, primary, threshold = data
    style = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(9.35, 5.65 if primary is not None else 4.43), facecolor="white")
        fig.text(.065, .944, "Where does WikiSQL head concentration come from?",
                 color=INK, fontsize=17.1, fontweight="bold", va="top")
        fig.text(.065, .887, f"Stock development geometry · {FAMILIES} families · blocks {LAYERS[0]}–{LAYERS[-1]} · three fixed fits",
                 color=MUTED, fontsize=9.7, va="top")
        handles = [
            Line2D([], [], color=PARENT, marker="o", markerfacecolor="white", linestyle="none",
                   markersize=6.9, markeredgewidth=1.5, label="Parent · update 256"),
            Line2D([], [], color=ENDPOINT, marker="D", linestyle="none", markersize=5.8,
                   label="Endpoint · 128 more updates"),
            Line2D([], [], color=SHARED, linestyle=(0, (3, 2)), linewidth=1.65, label="Untouched Llama · shared"),
        ]
        legend = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.059, .844),
                            frameon=False, ncol=3, borderaxespad=0.2, fontsize=9.15,
                            columnspacing=1.45, handletextpad=.55)
        for words in legend.get_texts():
            words.set_color(INK)

        y, h = (.425, .300) if primary is not None else (.220, .485)
        normal = fig.add_axes((.153, y, .315, h))
        energy = fig.add_axes((.597, y, .343, h))
        draw_states(normal, [row[0] for row in parent], [row[0] for row in endpoint], base[0], share=True)
        draw_states(energy, [row[1] for row in parent], [row[1] for row in endpoint], base[1], share=False)
        normal.set_title("A   Concentration of head writes", loc="left", fontweight="bold", color=INK, fontsize=11.0, pad=9)
        energy.set_title("B   Total projected head energy", loc="left", fontweight="bold", color=INK, fontsize=11.0, pad=9)
        normal.set_yticklabels([f"{seed}\n{pp(delta, signed=True)} pp" for seed, delta in zip(SEEDS, differences, strict=True)])
        energy.set_yticklabels([str(seed) for seed in SEEDS])
        normal.set_xlabel("Share of energy from the strongest eligible pair", color=INK, fontsize=9.25, labelpad=7)
        energy.set_xlabel("Mean sum of squared projected writes", color=INK, fontsize=9.25, labelpad=7)

        if primary is not None:
            change = fig.add_axes((.153, .170, .454, .126))
            note = fig.add_axes((.65, .173, .289, .122))
            change.set_title("C   Paired concentration change", loc="left", fontweight="bold", color=INK, fontsize=11.0, pad=8)
            draw_primary(change, note, primary, threshold)
        fig.text(.065, .045,
                 "Shares use the strongest pair from distinct key/value groups within each family and block. Totals sum over all 32 heads.",
                 color=MUTED, fontsize=8.45, va="bottom")

        title = "WikiSQL stock head concentration and energy"
        provenance = f"Approved WikiSQL head origin receipt SHA-256 {receipt_sha256}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300,
                        metadata={"Software": "KAM scientific figures", "Description": provenance})
            fig.savefig(output.with_suffix(".pdf"),
                        metadata={"Creator": "KAM scientific figures", "CreationDate": None, "ModDate": None,
                                  "Title": title, "Subject": provenance})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(select(strict_json(read_pinned(args.receipt, args.receipt_sha256))), args.output, args.receipt_sha256)


if __name__ == "__main__":
    main()
