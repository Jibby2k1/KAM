"""Render the Frobenius change planes of the frozen WikiSQL adapter operators."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


SCHEMA = "kam-wikisql-residual-parameter-geometry-v1"
RECEIPT_SHA256 = {
    731201: "744f068680f57a3f0ae1d8e68c231752aad9dc6c50d7ca661144c64e5f60de8b",
    731211: "9195e66d013579ff2c80d470173b43b7e596da6b44d27df0d9fffd1326ecbd07",
    731221: "a272b10031dd9eb402f9a531eee34aaa72f669475f75933eb9424c8b06f0bf57",
}
LAYERS = {
    7: ("#35689d", "o"),
    15: ("#258164", "s"),
    23: ("#a66918", "^"),
    31: ("#865b9d", "D"),
}
HEADS = (0, 1, 2, 3)
OPERATORS = {
    "qk": ("Query–key score (QK)", "qk_score", "qk_continuation_change"),
    "ov": ("Value-to-residual map (OV)", "ov_value_to_residual", "ov_continuation_change"),
}
INK = "#202a36"
MUTED = "#505e6b"
AXIS = "#b8c3cc"
GRID = "#e5ebef"


@dataclass(frozen=True)
class Endpoint:
    parallel: float
    perpendicular: float
    displacement: float


def as_plane(prior, endpoint, change):
    before = prior["frobenius"]
    after = endpoint["frobenius"]
    cosine = change["frobenius_cosine"]
    actual = change["relative_to_prior_frobenius"]
    if (not all(map(math.isfinite, (before, after, cosine, actual)))
            or before <= 0 or after <= 0 or not -1 <= cosine <= 1 or actual < 0):
        raise ValueError("Invalid geometry for a frozen operator pair")
    ratio = after / before
    parallel = ratio * cosine
    perpendicular = ratio * math.sqrt((1 - cosine) * (1 + cosine))
    if not math.isclose(math.hypot(parallel - 1, perpendicular), actual, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError("Plane reconstruction disagrees with the recorded Frobenius displacement")
    return Endpoint(parallel, perpendicular, actual)


def retained_prior_energy(prior, endpoint, change, dimensions):
    """Lower-bound the prior's squared energy in the endpoint's leading range."""
    as_plane(prior, endpoint, change)
    cosine = change["frobenius_cosine"]
    spectrum = endpoint["squared_singular_energy"]
    if (not 1 <= dimensions <= len(spectrum) or any(not 0 <= gain <= 1 for gain in spectrum)
            or not math.isclose(math.fsum(spectrum), 1, abs_tol=1e-12)):
        raise ValueError("Invalid normalized squared singular spectrum")
    captured = min(1, math.fsum(spectrum[:dimensions]))
    # Cauchy-Schwarz in the operator space against the normalized projected endpoint.
    lower = cosine * math.sqrt(captured) - math.sqrt((1 - cosine * cosine) * (1 - captured))
    return max(0, lower) ** 2


def read_receipts(directory):
    points = {kind: {layer: [] for layer in LAYERS} for kind in OPERATORS}
    retained = {layer: [] for layer in LAYERS}
    for seed, expected_sha in RECEIPT_SHA256.items():
        path = directory / f"parameter-geometry-{seed}.safe.json"
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected_sha:
            raise ValueError(f"Geometry receipt differs from frozen source: {path}")
        data = json.loads(raw)
        layers = data["layers"]
        if (data["schema"] != SCHEMA or data["seed"] != seed or data["heads_per_layer"] != len(HEADS)
                or tuple(entry["layer"] for entry in layers) != tuple(LAYERS)):
            raise ValueError(f"Geometry receipt has an unexpected adapter roster: {path}")
        for entry in layers:
            layer = entry["layer"]
            if tuple(head["head"] for head in entry["heads"]) != HEADS:
                raise ValueError(f"Geometry receipt has an unexpected head roster: {path}")
            for kind, (_, key, change) in OPERATORS.items():
                points[kind][layer].extend(as_plane(head[f"prior_{key}"], head[key], head[change])
                                           for head in entry["heads"])
            retained[layer].append(retained_prior_energy(entry["prior_single_token_ov"], entry["single_token_ov"],
                                                         entry["single_token_ov_continuation_change"], 5))
    return points, retained


def descriptive_stats(values):
    return {"count": len(values), "minimum": min(values), "median": median(values), "maximum": max(values)}


def numeric_summary(points, retained):
    return {
        "schema": "kam-wikisql-operator-plane-v1",
        "source_sha256_by_seed": RECEIPT_SHA256,
        "seeds": len(RECEIPT_SHA256),
        "heads_per_layer": len(HEADS),
        "layer_indexing": "zero based",
        "head_operator_displacement_in_prior_norms": {
            kind: {"all": descriptive_stats([point.displacement for group in layers.values() for point in group]),
                   "by_layer": {layer: descriptive_stats([point.displacement for point in group])
                                for layer, group in layers.items()}}
            for kind, layers in points.items()
        },
        "whole_ov_prior_energy_in_endpoint_top_five_lower_bound": {
            "all": descriptive_stats([value for group in retained.values() for value in group]),
            "by_layer": {layer: descriptive_stats(group) for layer, group in retained.items()},
        },
        "coordinates": "Independent plane for each prior and endpoint pair, divided by that prior's Frobenius norm",
        "interpretation": "Within-pair norm and angle comparison in shared units. No global coordinate fit.",
    }


def plot(points, summary, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42}):
        fig, grid = plt.subplots(1, 2, figsize=(8.25, 6.15), sharex=True, sharey=True, facecolor="white")
        fig.subplots_adjust(left=0.11, right=0.95, bottom=0.26, top=0.765, wspace=0.21)
        fig.text(0.11, 0.947, "How endpoint training moved the learned operators",
                 color=INK, fontsize=17.3, fontweight="bold", va="top")
        fig.text(0.11, 0.873, "48 paired maps per panel · 3 seeds × 4 layers × 4 heads",
                 color=MUTED, fontsize=10.6, va="top")

        for ax, (kind, (title, _, _)) in zip(grid, OPERATORS.items(), strict=True):
            displacement = summary["head_operator_displacement_in_prior_norms"][kind]["all"]["median"]
            ax.set_title(f"{title}\nMedian displacement  {displacement:.3f}", loc="left", pad=10,
                         linespacing=1.5, fontsize=10.8, color=INK)
            for layer, (color, marker) in LAYERS.items():
                group = points[kind][layer]
                for point in group:
                    ax.plot([1, point.parallel], [0, point.perpendicular], linewidth=0.65,
                            color=color, alpha=0.17, zorder=2)
                ax.scatter([point.parallel for point in group], [point.perpendicular for point in group],
                           s=24, marker=marker, c=color, alpha=0.78, edgecolors="white", linewidths=0.43,
                           zorder=3)
            ax.scatter([1], [0], marker="+", c=INK, linewidths=1.45, s=66, zorder=5)
            ax.annotate("Prior", (1, 0), xytext=(8, 2), textcoords="offset points", color=INK,
                        fontsize=9, va="center")
            ax.set(xlim=(0.725, 1.275), ylim=(-0.044, 0.765))
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.set_major_locator(MultipleLocator(0.10))
            ax.yaxis.set_major_locator(MultipleLocator(0.15))
            ax.tick_params(axis="both", color=AXIS, labelcolor=MUTED, labelsize=9, length=3)
            ax.grid(color=GRID, linewidth=0.75, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(AXIS)
        grid[0].set_ylabel("Perpendicular component / prior norm", labelpad=10, fontsize=10.3, color=INK)
        fig.supxlabel("Parallel component / prior norm", x=0.53, y=0.189, fontsize=10.3, color=INK)
        handles = [Line2D([0], [0], linestyle="none", marker=marker, markersize=6, color=color,
                          label=f"Layer {layer}") for layer, (color, marker) in LAYERS.items()]
        fig.legend(handles=handles, ncols=4, loc="lower center", bbox_to_anchor=(0.53, 0.113),
                   frameon=False, columnspacing=1.9, handletextpad=0.35, labelcolor=MUTED, fontsize=9)
        fig.text(0.11, 0.077, "Each dot is an endpoint in its own exact two-operator plane.", color=MUTED, fontsize=9.2)
        fig.text(0.11, 0.046, "Distance from Prior is the norm of the update divided by the prior norm. Layers are zero-indexed.",
                 color=MUTED, fontsize=9.2)

        fig.savefig(output.with_suffix(".png"), dpi=220, metadata={"Software": "KAM scientific figures"})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--figure-prefix", type=Path)
    parser.add_argument("--summary-out", type=Path)
    args = parser.parse_args()
    geometry = args.repo_root / "scripts/replay_inputs/oracle_value_path/wikisql_residual_patch"
    points, retained = read_receipts(geometry)
    summary = numeric_summary(points, retained)
    plot(points, summary, args.figure_prefix or args.repo_root / "docs/demo/media/wikisql-operator-plane")
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
