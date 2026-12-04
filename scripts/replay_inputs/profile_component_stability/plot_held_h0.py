"""Draw the verified HotpotQA/2Wiki finite component geometry aggregate."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter


STUDY = "kam-held-evidence-profile-component-stability-v1"
PROTOCOL = "8b69030a5af2f64367fccea6e1c9757663a3536cfd475fcdb85296e64180405b"
SOURCES = {"hotpot": (138, "archived_hotpotqa_development_68_linked_70_unlinked"),
           "twowiki": (148, "fixed_independent_2wiki_unlinked")}
PROJECTIONS = {"hotpot": "3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31",
               "twowiki": "05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea"}
STRAIN = {"hotpot": "88f10e4c1e1446f29d4e8ccd5dac081020cfc53de68d2537dc5d23f5eeba5232",
          "twowiki": "c8e1ecd71b9d043992711e30e22c34d68a73b781c5edb11a2282f6f3b294d752"}
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
TRANSITIONS = ("64-128", "128-192", "192-256")
PARITY = ("kruskal_equals_floyd_labelled_thresholds", "ordered_radii_equal_floyd_least_label_minima",
          "ordered_death_l1_equals_exact_component_count_sweep")
INK, MUTED, GRID, LATE = "#132f3e", "#46606b", "#dce6ec", "#edf6f4"
COLORS = {"hotpot": "#087460", "twowiki": "#a04c2e"}
SOURCE_NAMES = {"hotpot": "HotpotQA", "twowiki": "2Wiki"}
ARM_NAMES = {"top4-linear": "linear", "top4-silu": "SiLU"}
TITLE = "Component and connection drift across checkpoints"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def exact(value, keys):
    return type(value) is dict and set(value) == set(keys)


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0.


def ratio(value):
    require(exact(value, ("numerator", "denominator")) and type(value["numerator"]) is int
            and type(value["denominator"]) is int and value["numerator"] >= 0 and value["denominator"] > 0,
            "invalid nonnegative rational certificate")
    return Fraction(value["numerator"], value["denominator"])


def cell_values(cell, fold, n):
    require(type(cell) is dict and cell["families"] == n and cell["held_fold"] == fold and cell["fit_fold"] == 1-fold
            and nonnegative(cell["fit_scale"]) and cell["fit_scale"] > 0.
            and nonnegative(cell["original_held_uniform_pair_error"]) and nonnegative(cell["original_held_strain"]),
            "paired fold roles, size, or archived distance conditions differ")
    geometry = cell["geometry"]
    pairs = n * (n-1) // 2
    require(geometry["study"] == "kam-held-profile-finite-h0-geometry-v1" and geometry["vertices"] == n
            and geometry["finite_mergers"] == n-1 and geometry["labelled_pairs"] == pairs
            and geometry["radius_convention"] == "edge_included_at_distance_at_most_radius"
            and geometry["certificate_scope"] == "represented_binary64_distances_after_scaling_early"
            and geometry["early_distance_scale"] == cell["fit_scale"]
            and exact(geometry["independent_parity"], PARITY)
            and all(geometry["independent_parity"][test] is True for test in PARITY), "incomplete or failed H0 independent parity checks")
    radius = geometry["merge_radii"]
    labelled = geometry["labelled_connections"]
    bound = geometry["uniform_edge_bound"]
    count_area = ratio(radius["integrated_absolute_component_count_difference_exact"])
    normalizer = ratio(radius["late_sum_normalizer_exact"])
    edge_exact = ratio(bound["bound_exact"])
    radius_drift = ratio(bound["max_ordered_drift_exact"])
    labelled_drift = ratio(bound["max_labelled_drift_exact"])
    require(bound["ordered_radii_within_bound"] is True and bound["labelled_thresholds_within_bound"] is True
            and max(radius_drift, labelled_drift) <= edge_exact
            and math.isclose(float(edge_exact), cell["original_held_uniform_pair_error"], rel_tol=0., abs_tol=1e-15)
            and float(edge_exact) == bound["max_absolute_distance_change"]
            and float(radius_drift) == radius["max_absolute_ordered_drift"]
            and float(labelled_drift) == labelled["max_absolute_drift"], "uniform edge-distance certificate differs")
    require(normalizer > 0 and radius["normalization_status"] == "defined"
            and radius["ordered_l1"] == float(count_area) and radius["late_sum_normalizer"] == float(normalizer)
            and ratio(radius["normalized_ordered_l1_exact"]) == count_area / normalizer
            and radius["normalized_ordered_l1"] == float(count_area / normalizer)
            and nonnegative(labelled["absolute_rms_drift"])
            and labelled["absolute_rms_drift"] <= float(labelled_drift) + 1e-15,
            "normalized component-count area or absolute labelled RMS is undefined or inconsistent")
    return float(count_area / normalizer), labelled["absolute_rms_drift"]


def read_receipt(path, expected):
    raw = path.read_bytes()
    require(type(expected) is str and re.fullmatch(r"[a-f0-9]{64}", expected) and sha256(raw).hexdigest() == expected,
            "H0 aggregate does not match the independently supplied SHA-256")
    result = json.loads(raw)
    require(result["study"] == STUDY and result["protocol_sha256"] == PROTOCOL and result["comparisons_reported"] == 72
            and result["fit_seeds"] == list(SEEDS) and result["arms"] == list(ARMS) and result["ages"] == list(AGES)
            and result["transitions"] == list(TRANSITIONS) and result["model_inference_run"] is False
            and result["profiles_or_unit_path_data_exported"] is False
            and result["separate_labelled_and_count_geometry"] is True and exact(result["sources"], SOURCES),
            "result does not match the fixed two-source 72-cell H0 protocol")
    series = {}
    cell_count = 0
    for source, (families, scope) in SOURCES.items():
        panel = result["sources"][source]
        authority = panel["frozen_scope"]
        n = families//2
        require(panel["families"] == families and panel["folds"] == 2 and panel["coordinate_count"] == 32
                and authority["scope"] == scope and authority["families"] == families
                and authority["coordinates_per_family"] == 32 and authority["fold_sizes"] == [n, n]
                and authority["fit_seeds"] == list(SEEDS) and authority["arms"] == list(ARMS) and authority["ages"] == list(AGES)
                and authority["owner_projection_safe_sha256"] == PROJECTIONS[source]
                and authority["prior_strain_safe_sha256"] == STRAIN[source] and authority["old_strain_aggregate_replayed"] is True,
                "actual frozen source or prior aggregate did not replay")
        fitted = panel["fit_transitions"]
        require(exact(fitted, map(str, SEEDS)) and all(exact(fitted[str(seed)], ARMS) for seed in SEEDS)
                and all(exact(fitted[str(seed)][arm], TRANSITIONS) for seed in SEEDS for arm in ARMS),
                "fit, arm or checkpoint transition inventory is incomplete")
        for arm in ARMS:
            for transition in TRANSITIONS:
                points = []
                for seed in SEEDS:
                    item = fitted[str(seed)][arm][transition]
                    require(type(item["folds"]) is list and len(item["folds"]) == 2
                            and nonnegative(item["original_whole_profile_motion_rms"])
                            and nonnegative(item["original_pooled_held_strain"]), "a fitted state lost a valid opposite-fold comparison")
                    points.extend(cell_values(cell, fold, n) for fold, cell in enumerate(item["folds"]))
                require(len(points) == 6, "each point must summarize three fits and two folds")
                cell_count += len(points)
                series[source, arm, transition] = tuple((fmean(measures), min(measures), max(measures))
                                                        for measures in zip(*points, strict=True))
    require(cell_count == 72, "not all 72 fold cells were independently validated")
    return series


def layout(axis, series, metric, ylabel):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.tick_params(axis="both", length=0, pad=6, labelsize=9)
    axis.set(xlim=(-.27, 2.27), xticks=range(3), xticklabels=[x.replace("-", " → ") for x in TRANSITIONS],
             xlabel="Adjacent optimizer updates", ylabel=ylabel)
    maximum = max(point[metric][2] for point in series.values())
    axis.set_ylim(0., max(maximum * 1.15, .0001))
    axis.axvspan(1.78, 2.27, color=LATE, zorder=0)
    axis.yaxis.set_major_locator(MaxNLocator(5))
    if metric == 0:
        axis.yaxis.set_major_formatter(PercentFormatter(1.))
    else:
        formatter = ScalarFormatter(useOffset=False)
        formatter.set_powerlimits((-4, 4))
        axis.yaxis.set_major_formatter(formatter)
    for source_index, source in enumerate(SOURCES):
        for arm_index, arm in enumerate(ARMS):
            color = COLORS[source]
            marker, linestyle = ("o", "-") if arm_index == 0 else ("D", "--")
            offset = ((2*source_index + arm_index) - 1.5) * .057
            ages = [step+offset for step in range(3)]
            stats = [series[source, arm, transition][metric] for transition in TRANSITIONS]
            for x, (_, low, high) in zip(ages, stats, strict=True):
                axis.vlines(x, low, high, color=color, alpha=.50, linewidth=.95, zorder=3)
                axis.hlines((low, high), x-.021, x+.021, color=color, alpha=.62, linewidth=.95, zorder=3)
            axis.plot(ages, [v[0] for v in stats], color=color, marker=marker, linestyle=linestyle, linewidth=1.65,
                      markerfacecolor=color if arm_index == 0 else "white", markeredgecolor=color,
                      markeredgewidth=1.1, markersize=5.0, zorder=4)


def figure_for(series):
    figure = plt.figure(figsize=(10.9, 4.62))
    a = figure.add_axes([.092, .254, .369, .466])
    b = figure.add_axes([.587, .254, .369, .466])
    layout(a, series, 0, "Normalized count-curve area")
    layout(b, series, 1, "Connection drift (RMS AUC units)")
    figure.text(.068, .949, TITLE, color=INK, fontsize=19.8, weight="bold", va="top")
    figure.text(.069, .878, "HotpotQA development (138 families) · 2Wiki unlinked (148 families)", color=MUTED, fontsize=10.2, va="top")
    for x, letter, title, sub in (
        (.068, "A", "Component-count drift", "Area divided by the sum of later merge radii"),
        (.561, "B", "Labelled connection drift", "Absolute change in pairwise connection thresholds"),
    ):
        figure.text(x, .815, letter, color=COLORS["hotpot"], fontsize=10., weight="bold", va="top")
        figure.text(x+.026, .815, title, color=INK, fontsize=11.6, weight="bold", va="top")
        figure.text(x, .774, sub, color=MUTED, fontsize=8.9, va="top")
    handles = [Line2D([], [], color=COLORS[source], marker="o" if arm_index == 0 else "D",
                      linestyle="-" if arm_index == 0 else "--", markersize=5,
                      markerfacecolor=COLORS[source] if arm_index == 0 else "white", linewidth=1.5,
                      label=f"{SOURCE_NAMES[source]} · {ARM_NAMES[arm]}")
               for source in SOURCES for arm_index, arm in enumerate(ARMS)]
    figure.legend(handles=handles, bbox_to_anchor=(.068, .113), loc="lower left", ncol=4, frameon=False,
                  borderaxespad=0., columnspacing=1.25, handlelength=2., labelcolor=MUTED, fontsize=9.)
    figure.add_artist(Line2D([.068, .958], [.093, .093], color=GRID, linewidth=.8, transform=figure.transFigure))
    figure.text(.069, .058, "Points average six fixed fit–fold cells. Thin ranges show their minima and maxima. "
                "Earlier distances are scaled on the opposite fold.", color=MUTED, fontsize=8.7, va="center")
    return figure


def render(series, out, aggregate_sha256):
    params = {"font.family": "DejaVu Sans", "font.size": 9., "figure.facecolor": "white", "savefig.facecolor": "white",
              "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "pdf.fonttype": 42}
    with matplotlib.rc_context(params):
        fig = figure_for(series)
        provenance = f"Verified aggregate SHA-256 {aggregate_sha256}"
        fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(out.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance, "CreationDate": None,
                                                       "ModDate": None, "Creator": "KAM research figures"})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path, help="Verified safe H0 aggregate")
    cli.add_argument("--sha256", required=True, help="Independently recorded safe aggregate SHA-256")
    cli.add_argument("--output", required=True, type=Path, help="Output stem for PNG and vector PDF")
    options = cli.parse_args()
    render(read_receipt(options.input, options.sha256), options.output, options.sha256)


if __name__ == "__main__":
    main()
