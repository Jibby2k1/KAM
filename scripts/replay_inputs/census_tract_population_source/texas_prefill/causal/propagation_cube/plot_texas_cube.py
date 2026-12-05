"""Render the frozen Texas cube summary as a deterministic PNG and vector PDF."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


SOURCE = "300583820cabe23e9ca6b38e05156aafd3fa8ff407f1777f0adbe3dcc82b6103"
PROTOCOL = "84cb06a86b8ba2afd07b76dee548a85d0478dd5484ebbf00d80bd4901235bd2e"
INK, MUTED, GRID = "#1e2a3a", "#536479", "#e4ebef"
STOCK, EDIT, CONTRAST = "#1a667d", "#a54e2c", "#3d567c"
BITS = ("000", "001", "010", "011", "100", "101", "110", "111")
FAMILY = ("j_ap_b0_target", "j_ab_p0_target", "j_pb_a0_target", "j_pb_a1_target", "k_target",
          "j_ap_b0_target_minus_generic", "j_ab_p0_target_minus_generic", "k_target_minus_generic")
DISPLAY = ("j_pb_a0_target", "j_pb_a1_target", "k_target", "k_target_minus_generic")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def effect(row):
    f = row["mean_corner_margins"]
    require(set(f) == set(BITS) and all(isfinite(value) for value in f.values()), "missing or invalid cube corner")
    low = f["011"]-f["010"]-f["001"]+f["000"]
    high = f["111"]-f["110"]-f["101"]+f["100"]
    return low, high, high-low


def load(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SOURCE, "expected the exact accepted cube safe aggregate")
    doc = json.loads(raw)
    require(doc["study"] == "kam-census-texas-cube-owner-grade-v1" and doc["protocol_sha256"] == PROTOCOL
            and doc["grade_job"] == "54279432" and doc["native_array_job"] == "54279163"
            and doc["all_current_and_prior_shards_authenticated_before_labels"] is True
            and doc["confirmation_opened"] is doc["individual_records_exported"] is False, "incompatible or unsealed cube study")
    data = doc["analysis"]
    require(data["counties"] == 24 and data["target_pairs"] == 864 and data["prior_full_early_established_pairs"] == 518
            and data["prior_colon_restored_exact_donor_pairs"] == 241 and data["row_subset_selected"] is False
            and data["region_order"] == ["colon", "prompt", "bridge"]
            and data["bootstrap"] == {"draws": 20000, "pcg64_seed": 914039, "family": list(FAMILY)}, "different enrolled cube or interval family")
    target, generic = (data["all_edges"][lane] for lane in ("target", "changed_nontarget"))
    source_effect = effect(target)
    control_effect = effect(generic)
    expected = (*source_effect, source_effect[-1]-control_effect[-1])
    intervals = []
    for term, arithmetic in zip(DISPLAY, expected, strict=True):
        row = data["primary"][term]
        point = row["mean_native_logits"]
        lo, hi = row["simultaneous_ci95"]
        require(all(isfinite(x) for x in (point, lo, hi)) and lo <= point <= hi
                and isclose(point, arithmetic, abs_tol=1e-12, rel_tol=0.), "inconsistent simultaneous interval or cube arithmetic")
        intervals.append((point, lo, hi))
    require(intervals[0][1] > 0 > intervals[1][2] and data["decision"]["k_target"] == "material_negative"
            and data["decision"]["k_target_minus_generic"] == "material_negative", "the signed reversal or adjusted decision changed")
    counts = []
    for corner in BITS:
        response = target["two_way_choice_counts"][corner]["exact_donor"]
        n, denom = response["numerator"], response["denominator"]
        require(type(n) is int and denom == data["target_pairs"] and 0 <= n <= denom
                and isclose(response["fraction"], n/denom, abs_tol=1e-12, rel_tol=0.), "inconsistent two-way donor count")
        counts.append(n)
    require(counts[3] == data["prior_colon_restored_exact_donor_pairs"] and counts[-1] == data["prior_full_early_established_pairs"],
            "known whole-complement or full-early anchor changed")
    doses = []
    for region, size in zip(data["region_order"], (1, 98, 6), strict=True):
        geometry = target["geometry"][region]
        rows = geometry["row_count"]
        require(rows["forward_count"] == 2*data["target_pairs"] and rows["minimum"] == rows["maximum"] == size,
                "registered native region width changed")
        point = geometry["frobenius"]["mean"]
        require(isfinite(point) and point > 0., "invalid mean native displacement norm")
        doses.append((size, point))
    return intervals, counts, data["target_pairs"], doses


def clean(axis):
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6, labelcolor=INK)
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot(values, output):
    intervals, counts, denominator, doses = values
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(12.7, 6.6), facecolor="white")
    figure.text(.042, .946, "The prompt–bridge interaction reverses with the edited colon", color=INK, fontsize=19.4, fontweight="bold")
    figure.text(.043, .899, "Frozen Llama 3 8B Instruct · repeated 24 Texas counties and 864 same-menu pairs · exact state copies after block 16",
                fontsize=10.05, color=MUTED)
    figure.add_artist(plt.Line2D([.043, .956], [.865, .865], transform=figure.transFigure, color=GRID, linewidth=.9))

    figure.text(.043, .809, "A  Prompt–bridge interaction", fontsize=13.5, fontweight="bold", color=INK)
    figure.text(.043, .767, "Simultaneous 95% intervals from the registered eight-effect family", fontsize=9.35, color=MUTED)
    left = figure.add_axes((.213, .251, .282, .476))
    clean(left)
    left.set_xlim(-5.35, 4.62)
    left.set_ylim(-.15, 4.75)
    left.set_xticks((-5, -4, -3, -2, -1, 0, 1, 2, 3, 4))
    left.set_yticks([])
    left.set_xlabel("Donor-margin interaction (native logits)", color=MUTED, labelpad=8)
    left.grid(axis="x", color=GRID, linewidth=.68)
    left.axvline(0., color="#879aac", linewidth=1.)
    positions = (4.05, 2.96, 1.52, .47)
    left.axhline(2.27, color=GRID, linewidth=.9)
    labels = ("Stock colon", "Edited colon", "Edited minus stock", "Change minus\nchanged-row control")
    for y, label, (point, lo, hi), color, marker in zip(positions, labels, intervals,
            (STOCK, EDIT, CONTRAST, CONTRAST), ("o", "D", "s", "s"), strict=True):
        left.text(-.595, y, label, transform=left.get_yaxis_transform(), va="center", fontsize=10, color=INK)
        left.errorbar(point, y, xerr=[[point-lo], [hi-point]], linestyle="none", color=color,
                      marker=marker, markersize=5., markerfacecolor="white" if "control" in label else color, capsize=3.4, linewidth=1.55)
        label_x, alignment = (lo-.15, "right") if label == "Edited colon" else (hi+.15, "left")
        left.text(label_x, y, f"{point:+.2f}", va="center", ha=alignment, fontsize=9.6, color=color, fontweight="bold")

    figure.text(.537, .809, "B  Exact donor choice in both directions", fontsize=13.5, fontweight="bold", color=INK)
    figure.text(.537, .767, "Native unrestricted token and strict menu choice agree", fontsize=9.35, color=MUTED)
    figure.text(.694, .700, "Stock colon", fontsize=10.15, color=STOCK, fontweight="bold")
    figure.text(.837, .700, "Edited colon", fontsize=10.15, color=EDIT, fontweight="bold")
    col_labels = ("Prompt and bridge at stock", "Bridge only", "Prompt only", "Prompt and bridge edited")
    y_rows = (3.06, 2.06, 1.06, .06)
    for column, (spot, color) in enumerate(((.693, STOCK), (.837, EDIT))):
        axis = figure.add_axes((spot, .328, .073, .333))
        clean(axis)
        axis.set_xlim(0, denominator)
        axis.set_ylim(-.42, 3.58)
        axis.set_xticks([])
        axis.set_yticks([])
        for label, y, n in zip(col_labels, y_rows, counts[4*column:4*column+4], strict=True):
            if column == 0:
                axis.text(-2.14, y, label, transform=axis.get_yaxis_transform(), fontsize=9.6, color=INK, va="center")
            axis.barh(y, denominator, height=.35, color=GRID)
            if n:
                axis.barh(y, n, height=.35, color=color)
            else:
                axis.plot((0., 0.), (y-.16, y+.16), color=color, linewidth=1.4, clip_on=False)
            axis.text(1.10, y, f"{n}/{denominator}", transform=axis.get_yaxis_transform(), ha="left", va="center",
                      fontsize=9.35, color=INK, fontweight="bold")

    figure.add_artist(plt.Line2D([.043, .956], [.155, .155], transform=figure.transFigure, color=GRID, linewidth=.9))
    widths = [size for size, _ in doses]
    norms = [point for _, point in doses]
    figure.text(.043, .109, f"The regions contain {widths[0]} colon token, {widths[1]} prompt tokens and {widths[2]} assistant bridge tokens.",
                fontsize=9.55, color=INK)
    figure.text(.043, .067, f"Mean target-edit displacement norms are {norms[0]:.2f}, {norms[1]:.2f} and {norms[2]:.2f}, respectively (Frobenius norm).",
                fontsize=9.25, color=MUTED)
    figure.savefig(output.with_suffix(".png"), dpi=300, metadata={"Software": "KAM figure replay"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None, "Title": "Texas answer-prefix residual cube"})
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_aggregate", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    plot(load(args.safe_aggregate), args.output_stem)


if __name__ == "__main__":
    main()
