"""Reproduce the Texas prompt/bridge figure from the exact safe grade."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


RECEIPT = "950d4b4e97b5a603d60b39d132e01d8a5f5381dd830a1303390a430b972f3110"
PROTOCOL = "65d75168000f241d4522f765315776dae3b14e72fe4f6caeb93477df7f759ca1"
INK, DIM, GRID = "#1e2a3a", "#536479", "#e4ebef"
PROMPT, BRIDGE, JOINT, STOCK = "#126d67", "#a44d30", "#3d567c", "#64778b"
CORNERS = ("00", "10", "01", "11")
PRIMARY = ("p_target", "b_target", "p_conditional_target", "b_conditional_target", "interaction_target",
           "p_target_minus_generic", "b_target_minus_generic", "interaction_target_minus_generic")
COLORS = (STOCK, PROMPT, BRIDGE, JOINT)


def require(test, note):
    if not test:
        raise ValueError(note)


def read_result(path):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == RECEIPT, "expected the exact accepted Texas partition safe aggregate")
    root = json.loads(content)
    require(root["study"] == "kam-census-texas-partition-owner-grade-v1" and root["protocol_sha256"] == PROTOCOL
            and root["grade_job"] == "54278346" and root["native_array_job"] == "54278042"
            and root["all_current_and_prior_shards_authenticated_before_labels"] is True
            and root["confirmation_opened"] is root["individual_records_exported"] is False,
            "wrong completed Texas partition study")
    data = root["analysis"]
    require(data["counties"] == 24 and data["target_pairs"] == 864 and data["row_subset_selected"] is False
            and data["bootstrap"] == {"draws": 20000, "pcg64_seed": 914039, "family": list(PRIMARY)},
            "registered paired denominator or interval family changed")
    target, generic = (data["all_edges"][name] for name in ("target", "changed_nontarget"))
    require(target["enrolled_pairs"] == generic["enrolled_pairs"] == data["target_pairs"], "dropped paired edge")
    a, b, c, d = margins = tuple(target["mean_corner_margins"][key] for key in CORNERS)
    require(all(isfinite(x) for x in margins), "non-finite corner mean")
    p, q, pc, qc = b-a, c-a, d-c, d-b
    interaction = pc-p
    comparator = generic["mean_effects"]
    paired_effects = (p, q, pc, qc, interaction, p-comparator["p"], q-comparator["b"], interaction-comparator["interaction"])
    intervals = []
    for key, expected in zip(PRIMARY, paired_effects, strict=True):
        row = data["primary"][key]
        point = row["mean_native_logits"]
        lo, hi = row["simultaneous_ci95"]
        require(all(isfinite(x) for x in (point, lo, hi)) and lo <= point <= hi
                and isclose(point, expected, rel_tol=0., abs_tol=1e-12), "registered mean or interval did not match corner arithmetic")
        intervals.append((point, lo, hi))
    counts = []
    for key in CORNERS:
        tally = target["two_way_choice_counts"][key]["exact_donor"]
        n, denom = tally["numerator"], tally["denominator"]
        require(type(n) is int and denom == data["target_pairs"] and 0 <= n <= denom
                and isclose(tally["fraction"], n/denom, rel_tol=0., abs_tol=1e-12), "invalid exact joint switch count")
        counts.append(n)
    require(counts[-1] == data["prior_colon_restored_exact_donor_pairs"], "whole-complement count failed its old anchor")
    sizes = []
    for name in ("prompt", "bridge"):
        rows = target["geometry"][name]["available_token_rows"]
        require(type(rows["minimum"]) is int and rows["forward_count"] == 2*data["target_pairs"]
                and rows["minimum"] == rows["maximum"] == rows["mean"], "expected fixed physical size for each region")
        sizes.append(rows["minimum"])
    require(sizes == [98, 6], "unexpected native prompt or bridge size")
    require(data["decision"] == {"prompt_stock_context_supported": True, "bridge_stock_context_supported": True,
                                "prompt_alone_equivalent_to_full_complement": False,
                                "bridge_alone_equivalent_to_full_complement": False, "interaction_target": "positive"},
            "figure interpretation disagrees with the registered decisions")
    return margins, counts, data["target_pairs"], sizes, intervals


def clean(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(data, output):
    margins, switch_counts, denominator, sizes, intervals = data
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.4, 6.85), facecolor="white")
    fig.text(.046, .951, "The prompt and assistant bridge both carry the earlier edit", fontsize=19.5, fontweight="bold", color=INK)
    fig.text(.047, .908, "Frozen Llama 3 8B Instruct · same 24 Texas counties and 864 pairs · post-block 16 Answer: colon fixed at stock",
             fontsize=10.3, color=DIM)
    fig.text(.047, .861, f"Prompt through menu C  ·  {sizes[0]} token positions", fontsize=10.2, color=PROMPT, fontweight="bold")
    fig.text(.379, .861, f"Assistant wrapper + Answer token  ·  {sizes[1]} positions", fontsize=10.2, color=BRIDGE, fontweight="bold")
    fig.add_artist(plt.Line2D([.047, .954], [.835, .835], transform=fig.transFigure, color=GRID, linewidth=1.0))

    fig.text(.047, .785, "A  Four target-edit states", fontsize=13, fontweight="bold", color=INK)
    fig.text(.047, .749, "Mean donor-minus-host margin across both directions", fontsize=9.5, color=DIM)
    left = fig.add_axes((.091, .300, .368, .402))
    clean(left)
    left.set_xlim(-.57, 3.57)
    left.set_ylim(-18.9, 4.7)
    left.set_yticks([-16, -12, -8, -4, 0, 4])
    left.set_ylabel("Native logits", color=DIM)
    left.set_xticks(range(4), ("Stock", "Prompt\nonly", "Bridge\nonly", "Both regions"))
    left.grid(axis="y", color=GRID, linewidth=.7)
    left.axhline(0., color=STOCK, linewidth=.9)
    for i, (point, color) in enumerate(zip(margins, COLORS, strict=True)):
        left.bar(i, point, width=.54, color=color)
        left.text(i, point+(.63 if point >= 0 else -.56), f"{point:+.2f}", ha="center",
                  va="bottom" if point >= 0 else "top", color=color, fontsize=10.2, fontweight="bold")
    fig.text(.047, .196, "Exact donor choice in both directions", fontsize=9.7, color=INK, fontweight="bold")
    below = fig.add_axes((.091, .113, .368, .057))
    below.set_xlim(left.get_xlim())
    below.set_axis_off()
    for i, (count, color) in enumerate(zip(switch_counts, COLORS, strict=True)):
        below.text(i, .41, f"{count}/{denominator}", ha="center", va="center", color=color, fontweight="bold", fontsize=10.5)

    fig.text(.513, .785, "B  Registered margin shifts", fontsize=13, fontweight="bold", color=INK)
    fig.text(.513, .749, "Simultaneous 95% intervals · paired whole-county resampling", fontsize=9.5, color=DIM)
    right = fig.add_axes((.682, .161, .262, .549))
    clean(right)
    right.set_xlim(-.46, 20.15)
    right.set_ylim(-.55, 9.54)
    right.set_xticks(range(0, 19, 3))
    right.set_yticks([])
    right.set_xlabel("Donor-margin shift (logits)", color=DIM, labelpad=9)
    right.grid(axis="x", color=GRID, linewidth=.7)
    right.axvline(0., color=STOCK, linewidth=.9)
    y_steps = (8.7, 7.80, 6.45, 5.55, 4.32, 2.50, 1.60, .70)
    names = ("Prompt alone", "Bridge alone", "Prompt added to bridge", "Bridge added to prompt", "Interaction",
             "Prompt alone", "Bridge alone", "Interaction")
    forest_colors = (PROMPT, BRIDGE, PROMPT, BRIDGE, JOINT, PROMPT, BRIDGE, JOINT)
    forest_markers = ("o", "D", "o", "D", "s", "o", "D", "s")
    right.axhline(3.84, color=GRID, linewidth=.9)
    right.text(-.628, 3.40, "Minus changed-row control", transform=right.get_yaxis_transform(),
               color=DIM, fontweight="bold", fontsize=9.0, va="center")
    for y, label, stats, color, marker in zip(y_steps, names, intervals, forest_colors, forest_markers, strict=True):
        point, lo, hi = stats
        right.text(-.628, y, label, transform=right.get_yaxis_transform(), fontsize=9.7, color=INK, va="center")
        right.errorbar(point, y, xerr=[[point-lo], [hi-point]], linewidth=1.45, capsize=3, color=color,
                       linestyle="none", marker=marker, markersize=4.4, markerfacecolor="white" if y < 3 else color)
        right.text(hi+.40, y, f"{point:+.2f}", fontsize=9.45, color=color, fontweight="bold", va="center")

    fig.text(.047, .047, "Neither region alone met the ±0.25-logit equivalence criterion for the full complement.",
             color=DIM, fontsize=9.55)
    fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Software": "KAM figure replay"})
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None,
                                                    "Title": "Texas prompt and assistant bridge partition"})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_aggregate", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    plot(read_result(args.safe_aggregate), args.output_stem)


if __name__ == "__main__":
    main()
