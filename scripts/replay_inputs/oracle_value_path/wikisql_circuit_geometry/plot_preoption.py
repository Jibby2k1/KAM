"""Plot the native WikiSQL pre-option patch effects and normalized fact planes."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


PROTOCOL = "kam-wikisql-strict-preoption-patch-v1"
SOURCE_SHA256 = "f265343e86ec28fc4fcff1a8cebd966948a63d0546d08141bd72c9ec8ec1b37b"
LAYERS = (8, 16, 24)
SEEDS = (731201, 731211, 731221)
LAYOUT_SHA256 = "61faa7d69092addeb73481746c4b0d3ff269a6eeeb1861a1b6f05d3c682d686b"
DECISION = 0.20
INK = "#202a36"
MUTED = "#505e6b"
GRID = "#e3e9ed"
TEAL = "#217357"
PURPLE = "#8556a0"
OCHRE = "#aa751d"
DEPTH_STYLE = (("#4574a3", "o"), (TEAL, "s"), (PURPLE, "D"))


@dataclass(frozen=True)
class Site:
    layer: int
    primary: float
    low: float
    high: float
    raw: float
    sham: float
    parallel: float
    perpendicular: float


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The supplied pre-option aggregate differs from the frozen receipt")
    result = json.loads(raw)
    audit = result["audit"]
    if (result["protocol"] != PROTOCOL or result["layout_manifest_sha256"] != LAYOUT_SHA256
            or tuple(result["layers"]) != LAYERS or tuple(result["seeds"]) != SEEDS
            or result["paired_components"] != 48 or result["mirrors_per_recipient"] != 2
            or result["recipient_world_count"] != 2 or result["fit_count"] != 3
            or len(result["jobs"]) != len(SEEDS) or not all(str(job).isdecimal() for job in result["jobs"])
            or audit["exact_native_mirror_and_stock_replay"] is not True
            or audit["exact_self_and_downstream_answer_control"] is not True):
        raise ValueError("The result does not contain the frozen, complete native pre-option panel")
    boot = result["bootstrap"]
    if (boot["draws"] != 20_000 or boot["primary_lane"] != "flash_to_protected"
            or boot["primary_contrast"] != "treatment_minus_geometric_sham"
            or not math.isfinite(boot["simultaneous_half_width"]) or boot["simultaneous_half_width"] < 0):
        raise ValueError("The simultaneous interval family has changed")

    sites = []
    for layer in LAYERS:
        key = str(layer)
        contrasts = result["outcomes_by_layer_and_lane"][key][boot["primary_lane"]]["contrasts"]
        primary = contrasts[boot["primary_contrast"]]
        mean, (low, high) = primary["mean"], primary["simultaneous_95_interval"]
        raw = contrasts["raw_donor_fact"]["mean"]
        sham = contrasts["geometric_sham_donor_fact"]["mean"]
        if (not all(map(math.isfinite, (mean, low, high, raw, sham)))
                or len(primary["mean_by_seed"]) != len(SEEDS)
                or not all(math.isclose(value, boot["simultaneous_half_width"], abs_tol=1e-12)
                           for value in (mean - low, high - mean))
                or not math.isclose(mean, raw - sham, abs_tol=1e-11)):
            raise ValueError(f"The matched margin and simultaneous interval differ at layer {layer}")
        plane = result["pooled_cross_policy_fact_plane_by_layer"][key]
        f_sq, p_sq, dot = (plane[term] for term in ("pooled_flash_fact_energy", "pooled_protected_fact_energy",
                                                  "pooled_fact_inner_product"))
        x, y = (plane[term] for term in ("parallel_component_in_flash_norms", "perpendicular_component_in_flash_norms"))
        if (not all(map(math.isfinite, (f_sq, p_sq, dot, x, y))) or f_sq <= 0 or p_sq < 0 or y < 0
                or not math.isclose(x, dot / f_sq, abs_tol=1e-12)
                or not math.isclose(x * x + y * y, p_sq / f_sq, abs_tol=1e-10)):
            raise ValueError(f"The normalized two-vector plane differs from its Gram statistics at layer {layer}")
        sites.append(Site(layer, mean, low, high, raw, sham, x, y))
    return sites


def style_axis(ax, grid_axis):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=6, labelcolor=MUTED, labelsize=9.4)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def margin_panel(ax, sites):
    points = [0, DECISION, *(value for site in sites for value in (site.low, site.high, site.raw, site.sham))]
    low, high = min(points), max(points)
    pad = (high - low) * .08
    ax.set(xlim=(low - pad, high + pad), ylim=(-.64, 2.63))
    ax.set_yticks((2, 1, 0), [f"Layer {item.layer}" for item in sites])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    ax.axvline(DECISION, color=OCHRE, linewidth=1, linestyle="--", zorder=1)
    for y, site in zip((2, 1, 0), sites, strict=True):
        ax.errorbar(site.primary, y + .19, xerr=[[site.primary - site.low], [site.high - site.primary]],
                    fmt="o", markersize=6.1, elinewidth=1.65, capsize=3.2, color=INK, zorder=3)
        ax.plot(site.raw, y - .08, "^", color=TEAL, markersize=6.4, zorder=3)
        ax.plot(site.sham, y - .28, "s", color=PURPLE, markersize=5.0, zorder=3)
    ax.set_xlabel("Recipient-signed margin change (logits)", color=INK, fontsize=9.5, labelpad=7)
    style_axis(ax, "x")


def fact_panel(ax, sites):
    relative_x = [site.parallel for site in sites]
    relative_y = [site.perpendicular for site in sites]
    low, high = min(0., *relative_x), max(1.12, *relative_x)
    top = max(.28, *relative_y)
    pad = max(high - low, top) * .13
    ax.set(xlim=(low - pad, high + pad), ylim=(-pad, top + pad))
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for site, (color, marker) in zip(sites, DEPTH_STYLE, strict=True):
        ax.plot((1, site.parallel), (0, site.perpendicular), color=color, linewidth=1.05, alpha=.75, zorder=2)
        ax.plot(site.parallel, site.perpendicular, marker=marker, color=color, linewidth=0, markersize=6.2, zorder=3)
    ax.plot(1, 0, "+", color=INK, markersize=8.0, markeredgewidth=1.5, zorder=4)
    ax.set_xlabel("Parallel component", color=INK, fontsize=9.5, labelpad=7)
    ax.set_ylabel("Perpendicular component", color=INK, fontsize=9.5, labelpad=7)
    style_axis(ax, "both")


def plot(sites, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, (effects, plane) = plt.subplots(1, 2, figsize=(10.0, 5.2), facecolor="white",
                                            gridspec_kw={"width_ratios": [1.15, 1.0]})
        fig.subplots_adjust(left=.142, right=.965, bottom=.285, top=.747, wspace=.42)
        fig.text(.065, .951, "Does a pre-option state transfer the fact?", fontsize=17.5, fontweight="bold",
                 color=INK, va="top")
        fig.text(.065, .877, "WikiSQL pre-option residual patch · 48 paired questions · 3 fixed fits",
                 fontsize=10.5, color=MUTED, va="top")
        effects.set_title("Flash → protected patch effects", loc="left", pad=10, color=INK,
                          fontsize=11.1, fontweight="bold")
        plane.set_title("Pooled fact-change planes", loc="left", pad=10, color=INK,
                        fontsize=11.1, fontweight="bold")
        margin_panel(effects, sites)
        fact_panel(plane, sites)
        patch_legend = [Line2D([], [], marker="o", linestyle="none", color=INK, label="Transplant − sham"),
                        Line2D([], [], marker="^", linestyle="none", color=TEAL, label="Transplant"),
                        Line2D([], [], marker="s", linestyle="none", color=PURPLE, label="Dose sham"),
                        Line2D([], [], linestyle="--", color=OCHRE, label="+0.20 target")]
        plane_legend = [Line2D([], [], marker="+", linestyle="none", color=INK, label="Flash (1, 0)")]
        plane_legend.extend(Line2D([], [], marker=marker, linestyle="none", color=color, label=f"L{depth}")
                            for depth, (color, marker) in zip(LAYERS, DEPTH_STYLE, strict=True))
        fig.legend(handles=patch_legend, loc="center", bbox_to_anchor=(.315, .165), ncols=2,
                   frameon=False, columnspacing=.85, handletextpad=.45, fontsize=8.4, labelcolor=MUTED)
        fig.legend(handles=plane_legend, loc="center", bbox_to_anchor=(.79, .165), ncols=4,
                   frameon=False, columnspacing=.82, handletextpad=.37, fontsize=8.4, labelcolor=MUTED)
        fig.text(.065, .083, "Primary bars give simultaneous 95% intervals across three depths. Layers are zero-indexed.",
                 color=MUTED, fontsize=8.9)
        fig.text(.065, .038, "Each depth uses its own exact Flash–protected plane and is normalized by its pooled Flash norm.",
                 color=MUTED, fontsize=8.9)
        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    script = Path(__file__).resolve()
    parser.add_argument("--source", type=Path, default=script.with_name("preoption-patch.safe.json"))
    parser.add_argument("--output", type=Path, default=script.parents[4] / "docs/demo/media/wikisql-preoption")
    args = parser.parse_args()
    plot(read(args.source), args.output)


if __name__ == "__main__":
    main()
