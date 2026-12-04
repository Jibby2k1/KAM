"""Render the released coordinate-alignment comparison from the verified safe aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


AGGREGATE = "3b26ad8dd104b6989779e3156ab8304e325d50c87879c467c830f8852a323493"
PROSPECT = "ad7bc944fbdbc18dd9af1daf2a77b8f0dd48f175774a957cdf2667f949e2dcdd"
CORE = "824c8de6973897820487673fb05c78dc530601ba71543c959c7210fcfb965023"
OWNER = "28085b151d6392e0e84c877830d7e8e535b255297abdb5d0a7f5a1e42ac7aa56"
TRANSITIONS = ("64-128", "128-192", "192-256")
ARMS = ("top4-linear", "top4-silu")
FITS = (731201, 731211, 731221)
FAMILIES = {"hotpot": (138, "HotpotQA", "#176088"), "twowiki": (148, "2Wiki", "#AD591C")}
ARM_LABELS = ("Linear", "SiLU")
RANK_CUTS = (1e-9, 1e-8, 1e-7)
INK, MID, GRID = "#183044", "#486073", "#DCE5EC"
TRANSFER = "#4A526A"
TITLE = "Orthogonal maps raise late held error"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validated(path, digest):
    raw = path.read_bytes()
    require(digest == AGGREGATE and sha256(raw).hexdigest() == digest, "safe aggregate digest differs")
    data = json.loads(raw)
    require(data["study"] == "kam-held-evidence-profile-coordinate-procrustes-v1"
            and data["protocol_sha256"] == PROSPECT and data["analysis_sha256"] == CORE
            and data["loader_sha256"] == OWNER and data["comparisons_reported"] == 72
            and data["model_outputs_or_labels_opened"] is False and data["model_inference_run"] is False
            and data["individual_profiles_or_rotations_exported"] is False
            and set(data["sources"]) == set(FAMILIES), "fixed source commitments differ")
    for name, report in data["sources"].items():
        n = FAMILIES[name][0]
        require(report["families"] == n and report["coordinates"] == 32 and tuple(report["fit_seeds"]) == FITS
                and tuple(report["transitions"]) == TRANSITIONS and tuple(report["arms"]) == ARMS
                and report["same_stratum_draws_per_held_fold"] == 256
                and report["practical_identity_sse_reduction_fraction"] == .10
                and tuple(report["rank_cuts"]) == RANK_CUTS
                and report["archive"]["old_strain_aggregate_replayed"] is True,
                "fixed source geometry differs")
        cells = report["cells"]
        seen = set()
        for cell in cells:
            identity = cell["identity"]["held_rms_auc"]
            seed, arm, transition, fold = (cell[k] for k in ("seed", "arm", "transition", "held_fold"))
            key = seed, arm, transition, fold
            require(seed in FITS and arm in ARMS and transition in TRANSITIONS and fold in (0, 1) and key not in seen
                    and cell["fitter_fold"] == 1 - fold and cell["held_families"] == cell["fit_families"] == n // 2
                    and isfinite(identity) and identity > 0, "invalid or duplicate fixed cell")
            seen.add(key)
            for lane in ("own_map", "opposite_arm_map"):
                models = cell[lane]
                require(len(models) == 3, "missing rank sensitivity audit")
                for cutoff, model in zip(RANK_CUTS, models, strict=True):
                    rms, gain = model["held_rms_auc"], model["identity_sse_reduction_fraction"]
                    require(model["relative_rank_cut"] == cutoff and model["rank"] == 32
                            and model["status"] == "identified" and rms == models[1]["held_rms_auc"]
                            and model["smallest_relative_singular_value"] > max(RANK_CUTS)
                            and model["null_minimum_overlap"] is None
                            and isclose(1 - (rms / identity) ** 2, gain, rel_tol=0, abs_tol=2e-15),
                            "orthogonal-map and squared error fields disagree")
            own, other = (cell[key][1]["identity_sse_reduction_fraction"] for key in ("own_map", "opposite_arm_map"))
            null = cell["correspondence_reference"]
            require(0 <= cell["projection"]["projection_motion_squared_fraction"] <= 1
                    and isclose(own - other, cell["own_minus_opposite_reduction_fraction"], abs_tol=2e-15)
                    and null["draws"] == null["valid_draws"] == null["strictly_below_observed"] == 256
                    and isfinite(null["median"]) and null["median"] <= null["p95"] < own
                    and cell["passes_alignment_screen"] is (own >= .10), "reference or alignment screen differs")
        late = [cell for cell in cells if cell["transition"] == TRANSITIONS[-1]]
        require(len(seen) == 36 and len(late) == 12
                and report["late_screen"] == {"all_fixed_cells_pass": False, "passed_cells": 0, "total_cells": 12,
                                              "transition": TRANSITIONS[-1]}
                and all(cell[lane][1]["identity_sse_reduction_fraction"] < 0 for cell in late
                        for lane in ("own_map", "opposite_arm_map")), "late scope or result differs")
    return data["sources"]


def _values(cells, lane, field):
    return [cell[lane][1][field] if lane != "identity" else cell[lane][field] for cell in cells]


def _base_axis(ax, *, grid_axis):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5, color=MID, labelsize=9.5)


def make_figure(sources):
    fig, (rms_ax, gain_ax) = plt.subplots(2, 1, figsize=(7.2, 7.35),
                                          gridspec_kw={"height_ratios": (1, 1.15)})
    fig.subplots_adjust(left=.24, right=.96, top=.839, bottom=.16, hspace=.61)
    fig.text(.08, .965, TITLE, color=INK, fontsize=19, weight="bold", va="top")
    fig.text(.08, .920, "Matched top-four adapters  ·  32 evidence-score coordinates",
             color=MID, fontsize=10.6, va="top")

    rms_ax.set_title("A   Held error falls across later transitions", loc="left", pad=15, color=INK,
                     fontsize=11.5, weight="bold")
    _base_axis(rms_ax, grid_axis="y")
    for name, (n, long_name, color) in FAMILIES.items():
        all_cells = sources[name]["cells"]
        for method, style, marker, open_marker in [("identity", ":", "o", True),
                                                    ("own_map", "-", "s", False)]:
            shown = [mean(_values([cell for cell in all_cells if cell["transition"] == transition],
                                  method, "held_rms_auc")) for transition in TRANSITIONS]
            jitter = -.025 if method == "identity" else .025
            rms_ax.plot([jitter + i for i in range(3)], shown, color=color, linestyle=style, linewidth=1.7,
                        marker=marker, markerfacecolor="white" if open_marker else color,
                        markeredgecolor=color, markersize=5.5, zorder=3)
    rms_ax.set_xlim(-.17, 2.17)
    rms_ax.set_ylim(0.005, 0.053)
    rms_ax.set_yticks([.01, .02, .03, .04, .05])
    rms_ax.set_ylabel("RMS per coordinate (AUC)", color=MID, fontsize=9.7, labelpad=8)
    rms_ax.set_xticks(range(3), [label.replace("-", " → ") for label in TRANSITIONS])
    source_handles = [Line2D([], [], color=color, linewidth=2.7, label=name)
                      for _, name, color in FAMILIES.values()]
    method_handles = [Line2D([], [], color=MID, linestyle=style, marker=marker, linewidth=1.6,
                             markerfacecolor="white" if marker == "o" else MID, label=name)
                      for name, style, marker in (("Identity", ":", "o"), ("Same arm", "-", "s"))]
    rms_ax.legend(handles=source_handles + method_handles, ncol=4, fontsize=8.7,
                  loc="upper right", borderaxespad=.4, handlelength=1.7, frameon=False,
                  columnspacing=1.1, labelcolor=MID)

    gain_ax.set_title("B   Neither map improves error at 192 → 256", loc="left", pad=15, color=INK,
                      fontsize=11.5, weight="bold")
    _base_axis(gain_ax, grid_axis="x")
    gain_ax.axvspan(0, 15, color="#EBF3F6", zorder=0)
    gain_ax.axvline(0, color="#718695", linewidth=1.05, zorder=1)
    gain_ax.axvline(10, color="#648596", linewidth=1., linestyle="--", zorder=1)
    gain_ax.text(10, -.64, "10% screen", color=MID, fontsize=8.9, ha="center", va="center")
    short_labels = []
    for s_idx, (name, (_, display, color)) in enumerate(FAMILIES.items()):
        for a_idx, (arm, label) in enumerate(zip(ARMS, ARM_LABELS, strict=True)):
            row = 2 * s_idx + a_idx
            short_labels.append(f"{display}  {label}")
            chosen = [cell for cell in sources[name]["cells"] if cell["transition"] == TRANSITIONS[-1]
                      and cell["arm"] == arm]
            for method, shift, marker, shade in (("own_map", -.115, "o", color),
                                                 ("opposite_arm_map", .115, "D", TRANSFER)):
                values = [100 * x for x in _values(chosen, method, "identity_sse_reduction_fraction")]
                gain_ax.hlines(row + shift, min(values), max(values), color=shade, linewidth=1.4, alpha=.72)
                gain_ax.plot(mean(values), row + shift, marker=marker, linestyle="none",
                             color=shade, markerfacecolor=shade if marker == "o" else "white",
                             markeredgewidth=1.15, markersize=6.6, zorder=4)
    gain_ax.set_ylim(3.55, -.89)
    gain_ax.set_xlim(-22.5, 15)
    gain_ax.set_xticks([-20, -10, 0, 10])
    gain_ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    gain_ax.set_yticks(range(4), short_labels, color=MID)
    gain_ax.set_xlabel("Held squared error removed vs. identity", color=MID, fontsize=9.7, labelpad=8)
    late_handles = [Line2D([], [], color=INK, marker="o", linestyle="none", markersize=6, label="Same arm"),
                    Line2D([], [], color=TRANSFER, marker="D", markerfacecolor="white",
                           linestyle="none", markersize=6, label="Opposite arm")]
    gain_ax.legend(handles=late_handles, fontsize=8.7, loc="center right", bbox_to_anchor=(.985, .52),
                   frameon=False, handlelength=1.15, borderaxespad=.2, labelcolor=MID)

    fig.add_artist(Line2D([.08, .96], [.088, .088], color=GRID, linewidth=.9, transform=fig.transFigure))
    fig.text(.08, .068, "138 HotpotQA and 148 unlinked 2Wiki families. Three fixed fits with two held folds each.",
             color=MID, fontsize=8.3, va="center")
    fig.text(.08, .044, "B shows six-cell means and descriptive ranges. Matched maps beat all 256",
             color=MID, fontsize=8.3, va="center")
    fig.text(.08, .022, "shuffles in all 72 cells. All 24 late cells missed the practical screen.",
             color=MID, fontsize=8.3, va="center")
    return fig


def render(sources, out):
    provenance = f"Verified aggregate SHA-256 {AGGREGATE}"
    params = {"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
              "figure.facecolor": "white", "savefig.facecolor": "white",
              "xtick.color": MID, "ytick.color": MID}
    with matplotlib.rc_context(params):
        fig = make_figure(sources)
        fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(out.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                                                       "CreationDate": None, "ModDate": None,
                                                       "Creator": "KAM research figures"})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", type=Path, required=True, help="PNG and PDF output stem")
    args = cli.parse_args()
    render(validated(args.input, args.sha256), args.output)


if __name__ == "__main__":
    main()
