"""Draw the CUDA dispatch and BF16 mismatch comparison from their sealed aggregates."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator


def load(path):
    return json.loads(path.read_bytes())


def projection_call(capture, width, flag):
    layout = {40: "compact40_scatter", 64: "wide64_prefix"}[width]
    kernels = capture[f"e212/{int(flag)}/{layout}/k_proj"]["device_kernel_counts"]
    gemm, = (label for label in kernels if "cutlass::Kernel2" in label)
    reducer, = (label for label in kernels if "cublasLt::splitKreduce_kernel" in label)
    tile = re.search(r"_(\d+)x(\d+)_32x", gemm)
    return "×".join(tile.groups()), "FP32" if "int, float," in reducer else "BF16"


def render(dispatch_path, projection_path, output):
    dispatch = load(dispatch_path)
    assert dispatch["events_complete"] and dispatch["stable_repeat_counts"]
    first_capture = dispatch["by_view"]["keep_a"]["captures"][0]
    stats = load(projection_path)["matched_counts"]
    width_only = "width_only_same_flat_visible_index"
    values = {display: [stats[key][str(flag).lower()][width_only]["changed_raw_bits"] for flag in (False, True)]
              for display, key in (("Key", "k_proj"), ("Value", "v_proj"))}
    assert all(stats[key][str(flag).lower()][width_only]["coordinates"] == 3815424
               for key in ("k_proj", "v_proj") for flag in (True, False))
    paper, ink, subtle = "#fffdfa", "#20293c", "#526276"
    teal, rust, grid = "#00685b", "#a34524", "#dbe3e9"
    fig = plt.figure(figsize=(11, 4.8), facecolor=paper)
    fig.text(.053, .900, "Physical width changes the projection path", fontsize=23, weight="bold", color=ink)
    fig.text(.054, .836, "RTX PRO 6000 · Generated layer-0 Llama projections · Identical visible input rows",
             fontsize=11, color=subtle)
    diagram = fig.add_axes((.052, .17, .47, .60))
    graph = fig.add_axes((.59, .235, .354, .48), facecolor=paper)
    diagram.set_xlim(0, 1)
    diagram.set_ylim(0, 1)
    diagram.axis("off")
    diagram.text(0, .995, "Observed key-projection launches", color=ink, weight="bold", fontsize=12, va="top")
    diagram.text(.335, .83, "Matrix tile", color=subtle, fontsize=9, va="center")
    diagram.text(.69, .83, "Reduction input", color=subtle, fontsize=9, va="center")
    for index, (width, flag) in enumerate(((40, True), (64, True), (64, False))):
        y = .66 - .225 * index
        tile, dtype = projection_call(first_capture, width, flag)
        diagram.text(0, y + .025, f"Width {width}", fontsize=10.5, weight="bold", color=ink, va="center")
        diagram.text(0, y - .056, "Stock" if flag else "Restricted reduction", fontsize=8.3, color=subtle, va="center")
        for x, label, color in ((.30, tile, subtle), (.65, dtype, rust if dtype == "BF16" else teal)):
            diagram.add_patch(FancyBboxPatch((x, y - .062), .26, .133,
                                            boxstyle="round,pad=.008,rounding_size=.012",
                                            edgecolor=grid, facecolor=paper, linewidth=1.1))
            diagram.text(x + .13, y + .002, label, ha="center", va="center", weight="bold", fontsize=10, color=color)
        diagram.annotate("", (.625, y), (.573, y), arrowprops={"arrowstyle": "->", "color": subtle, "lw": 1})

    graph.set_title("Coordinates that changed across widths", loc="left", fontsize=11, color=ink, fontweight="bold", pad=14)
    graph.set_xscale("log")
    graph.set_xlim(8e2, 3.2e6)
    graph.set_ylim(-.45, 1.45)
    graph.set_yticks([0, 1], ["Value", "Key"])
    graph.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6]))
    graph.set_xticklabels(["1k", "10k", "100k", "1M"])
    graph.grid(axis="x", color=grid, linewidth=.65)
    graph.set_axisbelow(True)
    for spine in graph.spines.values():
        spine.set_visible(False)
    graph.tick_params(axis="both", length=0, labelcolor=subtle, labelsize=9)
    for y, label in ((1, "Key"), (0, "Value")):
        restricted, stock = values[label]
        graph.hlines(y, restricted, stock, linewidth=2, color=grid, zorder=2)
        graph.scatter([restricted, stock], [y, y], color=[teal, rust], s=52, zorder=3)
        graph.annotate(f"{restricted:,}", (restricted, y), (0, -15), textcoords="offset points",
                       ha="center", color=teal, fontsize=9)
        graph.annotate(f"{stock:,}", (stock, y), (0, 9), textcoords="offset points",
                       ha="center", color=rust, fontsize=9)
    fig.text(.59, .145, "● Restricted reduction", fontsize=9, color=teal)
    fig.text(.78, .145, "● Stock", fontsize=9, color=rust)
    fig.text(.053, .068, "Each key and value count covers 3,815,424 aligned coordinates. The profiling and count panels use separate registered GPU runs.",
             fontsize=8.5, color=subtle)
    fig.savefig(output, dpi=170, facecolor=paper, metadata={"Title": "BF16 projection dispatch and width sensitivity"})
    plt.close(fig)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("dispatch", type=Path)
    p.add_argument("numeric", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(args.dispatch, args.numeric, args.output)
