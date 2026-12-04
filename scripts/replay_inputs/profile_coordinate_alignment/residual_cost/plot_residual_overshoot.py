"""Render measured late break-even fractions from the exact safe release."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


AGGREGATE = "6d09ad940ad5708e14fa78ae38501a3d81e15a3640d600b6ce9367181f216ff8"
PROSPECT = "a31d68a31b065983e98209389a3b837de18a14c1ae5245d818aad17e91a77e24"
PRIOR = "3b26ad8dd104b6989779e3156ab8304e325d50c87879c467c830f8852a323493"
CORE = "c5b075556da3e22599eb4ad6f4e94c112b90d893ac31aea9d5e76210b7027a0c"
SOURCE = {"hotpot": (69, "HotpotQA", "#176088"), "twowiki": (74, "2Wiki", "#AD591C")}
ARM = {"top4-linear": "Linear", "top4-silu": "SiLU"}
FITS = (731201, 731211, 731221)
CUTS = (1e-9, 1e-8, 1e-7)
MAPS = ("own_map", "opposite_arm_map")
DECOMPOSITION = "positive_alignment_overshoot"
COUNTS = {"nonnegative_full_gain": 0, "nonpositive_residual_alignment": 0,
          "positive_alignment_overshoot": 12, "unresolved_map": 0, "zero_move": 0}
TITLE = "All 48 late corrections overshot"
INK, MID, GRID, TRANSFER = "#183044", "#486073", "#DCE5EC", "#4A526A"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(raw):
    require(set(raw) == {"numerator", "denominator"} and type(raw["numerator"]) is int
            and type(raw["denominator"]) is int and raw["denominator"] > 0, "invalid exact rational")
    return Fraction(raw["numerator"], raw["denominator"])


def valid_result(result, cutoff, cohort):
    require(result["relative_rank_cut"] == cutoff and result["coordinates"] == 32
            and result["families"] == cohort and result["rank"] == 32 and result["status"] == "identified"
            and result["classification"] == DECOMPOSITION and result["rounded_gain_sign_certified"] is True,
            "incomplete fixed residual decomposition")
    aligned = exact(result["residual_move_inner_product"])
    movement = exact(result["move_energy"])
    old, new = exact(result["identity_sse"]), exact(result["mapped_sse"])
    sse_gain = exact(result["sse_gain"])
    energy_change = exact(result["represented_prediction_energy_change"])
    trace_change = exact(result["bilinear_trace_change"])
    require(0 < 2 * aligned < movement and new > old > 0
            and old - new == sse_gain == 2 * aligned - movement == 2 * trace_change - energy_change
            and sse_gain / old == exact(result["relative_gain"])
            and 0 < exact(result["original_mse_rounding_gain_envelope"]) < abs(sse_gain)
            and result["other_is_exact_break_even"] is False and result["other_is_strictly_helpful"] is False,
            "exact direction, cost and signed gain disagree")
    ratio = 2 * aligned / movement
    require(ratio == exact(result["two_alignment_over_move"]), "exact break-even fraction differs")
    return ratio


def read_safe(path, digest):
    raw = path.read_bytes()
    require(digest == AGGREGATE and sha256(raw).hexdigest() == digest, "safe residual aggregate digest differs")
    data = json.loads(raw)
    require(data["study"] == "kam-held-profile-procrustes-residual-cost-v1"
            and data["prospect_sha256"] == PROSPECT and data["predecessor_result_sha256"] == PRIOR
            and data["core_sha256"] == CORE and data["predecessor_full_receipt_byte_exact"] is True
            and data["nominal_relative_rank_cut"] == 1e-8 and data["late_cells"] == 24
            and data["model_inference_run"] is False and data["model_answer_arrays_opened"] is False
            and data["profiles_or_per_family_rows_exported"] is False
            and set(data["sources"]) == set(SOURCE), "fixed residual archive differs")
    values = {}
    for name, (cohort, _, _) in SOURCE.items():
        receipt = data["sources"][name]
        source_values = {(arm, lane): [] for arm in ARM for lane in MAPS}
        seen = set()
        for cell in receipt["cells"]:
            seed, arm, fold = (cell[key] for key in ("seed", "arm", "held_fold"))
            identity = seed, arm, fold
            require(seed in FITS and arm in ARM and fold in (0, 1) and identity not in seen
                    and cell["transition"] == "192-256" and cell["held_families"] == cohort,
                    "invalid or duplicate residual cell")
            seen.add(identity)
            for lane in MAPS:
                require(len(cell[lane]) == len(CUTS), "missing numerical rank sensitivity")
                checked = [valid_result(record, cutoff, cohort)
                           for record, cutoff in zip(cell[lane], CUTS, strict=True)]
                require(checked[0] == checked[1] == checked[2], "fraction differs across full-rank replay")
                source_values[arm, lane].append(checked[1])
        require(len(seen) == 12 and all(len(items) == 6 for items in source_values.values()),
                "incomplete late fit-fold roster")
        expected = [{"relative_rank_cut": cutoff, "cell_classification_counts": COUNTS} for cutoff in CUTS]
        require(all(receipt["classification_counts_by_map_and_cut"][lane] == expected for lane in MAPS),
                "classification summary does not reproduce")
        values[name] = source_values
    return values


def figure_for(values):
    fig, ax = plt.subplots(figsize=(7.2, 5.25))
    fig.subplots_adjust(left=.24, right=.94, top=.67, bottom=.24)
    fig.text(.075, .953, TITLE, color=INK, fontsize=21, fontweight="bold", va="top")
    fig.text(.075, .886, "Break-even scale along each frozen move  ·  Updates 192 → 256",
             color=MID, fontsize=10.8, va="top")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvspan(0, 1, color="#EDF5F5", zorder=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.axvline(0, color="#728797", linewidth=1.1, zorder=1)
    ax.axvline(1, color="#728797", linewidth=1.1, zorder=1)
    ax.axhline(1.5, color="#D4E0E5", linewidth=.85)
    ax.text(0, 1.035, "No positive direction", transform=ax.get_xaxis_transform(),
            color=MID, fontsize=8.7, ha="left", va="bottom")
    ax.text(1, 1.035, "Full correction", transform=ax.get_xaxis_transform(),
            color=MID, fontsize=8.7, ha="right", va="bottom")
    labels = []
    for index, (name, (_, display, color)) in enumerate(SOURCE.items()):
        for arm_idx, (arm, label) in enumerate(ARM.items()):
            y = 2 * index + arm_idx
            labels.append(f"{display}  {label}")
            for lane, marker, shift, shade in (("own_map", "o", -.125, color),
                                               ("opposite_arm_map", "D", .125, TRANSFER)):
                fractions = values[name][arm, lane]
                point = float(mean(fractions))
                ymin, ymax = float(min(fractions)), float(max(fractions))
                ax.hlines(y + shift, ymin, ymax, color=shade, linewidth=1.6, alpha=.8)
                ax.plot(point, y + shift, marker=marker, linestyle="none", color=shade,
                        markerfacecolor=shade if marker == "o" else "white",
                        markeredgewidth=1.2, markersize=6.8, zorder=3)
    ax.set_xlim(-.015, 1.015)
    ax.set_ylim(3.58, -.58)
    ax.set_xticks([0, .25, .50, .75, 1.])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    ax.set_yticks(range(4), labels)
    ax.tick_params(axis="both", length=0, pad=7, labelsize=9.5, colors=MID)
    ax.set_xlabel("Break-even fraction of the proposed move  $2R/D$", color=MID, fontsize=10., labelpad=8)

    handles = [Line2D([], [], color=INK, marker="o", linestyle="none", markersize=6.5, label="Same-arm map"),
               Line2D([], [], color=TRANSFER, marker="D", markerfacecolor="white",
                      linestyle="none", markersize=6.5, label="Opposite-arm map")]
    fig.legend(handles=handles, ncol=2, fontsize=9.2, frameon=False, labelcolor=MID,
               loc="lower left", bbox_to_anchor=(.24, .739), handlelength=1.1, columnspacing=1.6,
               borderaxespad=0)
    fig.add_artist(Line2D([.075, .94], [.119, .119], color=GRID, linewidth=.9, transform=fig.transFigure))
    fig.text(.075, .092, "Points average six fixed fit–fold cells. Lines show their descriptive ranges.",
             color=MID, fontsize=8.8, va="center")
    fig.text(.075, .059, "Every measured move pointed toward the residual, then lost at full size.",
             color=MID, fontsize=8.8, va="center")
    fig.text(.075, .026, "Fractions use archive residuals. No damping setting was evaluated.",
             color=MID, fontsize=8.8, va="center")
    return fig


def render(values, out):
    provenance = f"Verified aggregate SHA-256 {AGGREGATE}"
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                                "figure.facecolor": "white", "savefig.facecolor": "white"}):
        fig = figure_for(values)
        fig.savefig(out.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(out.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                                                       "CreationDate": None, "ModDate": None,
                                                       "Creator": "KAM research figures"})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(read_safe(args.input, args.sha256), args.output)


if __name__ == "__main__":
    main()
