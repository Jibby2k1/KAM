"""Render the fixed-family movement and held metric-strain aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

RECEIPT = "88f10e4c1e1446f29d4e8ccd5dac081020cfc53de68d2537dc5d23f5eeba5232"
PROTOCOL = "d9b0eef80d7f6b41d4beb950d92e76f91e05d02421054af59e0a7e184f1e95c3"
PRIOR = "a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7"
PROJECTION = "3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31"
ARMS = ("top4-linear", "top4-silu")
SEEDS = (731201, 731211, 731221)
AGES = (64, 128, 192, 256)
TRANSITIONS = ("64-128", "128-192", "192-256")
NEAR = "material-motion-compatible-with-common-similarity"
INK, MUTED, GRID, PANE, LIMIT = "#192d37", "#455b68", "#dce5ea", "#eef6f3", "#596d77"
COLORS, DASHES = ("#007466", "#a04c2e"), ("-", "--")
MARKERS = ("o", "D", "^")
LABELS = ("Linear query", "SiLU query")


def require(condition, error):
    if not condition:
        raise ValueError(error)


def close(first, second):
    return isclose(first, second, rel_tol=1e-13, abs_tol=1e-14)


def valid(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0.


def movement(row):
    total = row["rms"]
    shared = row["mean_displacement_rms"]
    centered = row["centered_displacement_rms"]
    share = row["fraction_squared_motion_in_mean_displacement"]
    require(all(valid(value) for value in (total, shared, centered, share)) and total > 0.
            and close(total**2, shared**2 + centered**2) and close(share, (shared/total)**2),
            "Motion decomposition failed")
    return total, share


def verify_folds(row, spread_floor):
    folds = row["folds"]
    require(len(folds) == 2 and row["strains_interpretable_at_registered_spread"] is True,
            "Missing usable cross-fits")
    for index, part in enumerate(folds):
        other = folds[1-index]
        require(part["held_fold"] == index and part["scale_fit_fold"] == 1-index
                and part["held_families"] == part["scale_fit_families"] == 69
                and part["held_pairs"] == part["scale_fit_pairs"] == 2346,
                "Invalid fit/held assignments or pair denominator")
        for stage in ("old", "late"):
            spread = part[f"held_{stage}_pair_rms"]
            require(valid(spread) and spread >= spread_floor and close(spread, other[f"scale_fit_{stage}_pair_rms"]),
                    "Opposite-fold pair spreads disagree")
        scale = part["scale_fitted_on_opposite_fold"]
        error = part["held_squared_residual_sum"]
        energy = part["held_late_distance_squared_sum"]
        require(all(valid(value) for value in (scale, error, energy, part["held_strain"])) and scale > 0.
                and energy > 0. and close(energy, 2346*part["held_late_pair_rms"]**2)
                and close(part["held_strain"], sqrt(error/energy)), "Held strain or scale is inconsistent")
        movement(part["held_movement"])
    pooled = sqrt(sum(part["held_squared_residual_sum"] for part in folds) /
                  sum(part["held_late_distance_squared_sum"] for part in folds))
    require(close(row["pooled_held_strain"], pooled), "Held strain failed energy pooling")
    return [part["held_strain"] for part in folds], [part["scale_fitted_on_opposite_fold"] for part in folds]


def load(path):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == RECEIPT, "Input does not match the approved metric-strain SHA-256")
    x = json.loads(payload)
    require(x["study"] == "kam-hotpot-archived-top4-held-family-metric-strain-v1"
            and x["scope"] == "archived_hotpotqa_development_secondary_post_recurrence"
            and x["protocol_sha256"] == PROTOCOL and x["prior_recurrence_safe_sha256"] == PRIOR
            and x["owner_projection_safe_sha256"] == PROJECTION and x["families"] == 138
            and x["families_per_fold"] == [{"linked": 34, "unlinked": 35}]*2 and x["fold_pcg64_seed"] == 901277
            and tuple(x["arms"]) == ARMS and tuple(x["fit_seeds"]) == SEEDS and tuple(x["ages"]) == AGES
            and x["coordinates_per_family"] == 32 and x["primary_transition"] == TRANSITIONS[-1]
            and tuple(x["descriptive_transitions"]) == TRANSITIONS[:-1] and x["no_new_architecture_gate"] is True
            and all(x[key] is False for key in ("raw_score_tapes_opened", "native_outcomes_opened", "new_inference_run",
                                                "independent_articles_established", "family_identifiers_exported",
                                                "family_profiles_exported", "pairwise_distances_exported")),
            "Wrong scope, fold design or archived data authority")
    motion_minimum = x["motion_rms_minimum"]
    strain_maximum = x["per_fold_held_strain_maximum"]
    spread_floor = x["pair_spread_rms_minimum"]
    require((motion_minimum, strain_maximum, spread_floor) == (.005, .10, .005), "Decision thresholds changed")
    fits = x["by_fit"]
    require(set(fits) == set(map(str, SEEDS)), "Incomplete evaluated fits")
    cells = {}
    for seed in SEEDS:
        fit = fits[str(seed)]
        require(set(fit["arms"]) == set(ARMS) and set(fit["matched_contrasts"]) == set(TRANSITIONS),
                "Missing matched cells")
        for arm in ARMS:
            arm_fits = fit["arms"][arm]
            require(set(arm_fits) == set(TRANSITIONS), "Missing registered transition")
            for step, transition in enumerate(TRANSITIONS):
                row = arm_fits[transition]
                rms, shared_fraction = movement(row["motion"])
                folds, scales = verify_folds(row, spread_floor)
                pooled = row["pooled_held_strain"]
                require(close(rms**2, mean(part["held_movement"]["rms"]**2 for part in row["folds"])),
                        "Two equally sized held movement halves do not give stated total RMS")
                require(row["classification"] == NEAR and rms >= motion_minimum and max(folds) <= strain_maximum,
                        "Material motion / small-strain classification disagrees with threshold")
                cells[seed, arm, step] = {"movement": rms, "strain": pooled, "folds": folds,
                                         "scales": scales, "shared_fraction": shared_fraction}
        for step, transition in enumerate(TRANSITIONS):
            expected = fit["matched_contrasts"][transition]
            linear, silu = (cells[seed, arm, step] for arm in ARMS)
            require(close(expected["held_strain_silu_minus_linear"], silu["strain"] - linear["strain"])
                    and close(expected["motion_rms_silu_minus_linear"], silu["movement"] - linear["movement"]),
                    "Matched contrast failed reaggregation")
    require(x["primary_shared_classification"] == NEAR
            and x["primary_fit_arm_cells_by_classification"][NEAR] == len(ARMS)*len(SEEDS)
            and sum(x["primary_fit_arm_cells_by_classification"].values()) == len(ARMS)*len(SEEDS),
            "Shared late description differs from six-cell decision")
    return cells, motion_minimum, strain_maximum


def axes_style(axis, maximum, ticks, ylabel):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#9babb3")
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=6)
    axis.minorticks_off()
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.set(xlim=(-.18, 2.36), ylim=(0., maximum), yticks=ticks, ylabel=ylabel,
             xticks=range(3), xticklabels=[f"{a} → {b}" for a, b in zip(AGES[:-1], AGES[1:], strict=True)],
             xlabel="Adjacent optimizer updates")
    axis.yaxis.label.set_color(MUTED)
    axis.xaxis.label.set_color(MUTED)
    axis.axvspan(1.69, 2.36, facecolor=PANE, edgecolor="none", zorder=0)


def panel(axis, cells, key, limit):
    steps = range(len(TRANSITIONS))
    for arm_index, (arm, color, dash) in enumerate(zip(ARMS, COLORS, DASHES, strict=True)):
        ys = [mean(cells[seed, arm, step][key] for seed in SEEDS) for step in steps]
        axis.plot(steps, ys, color=color, linestyle=dash, linewidth=2., alpha=.86, zorder=4)
        for fit_index, (seed, marker) in enumerate(zip(SEEDS, MARKERS, strict=True)):
            offset = (arm_index-.5)*.126 + (fit_index-1)*.030
            for step in steps:
                cell = cells[seed, arm, step]
                x = step+offset
                if key == "strain" and step == steps[-1]:
                    axis.vlines(x, min(cell["folds"]), max(cell["folds"]), color=color, linewidth=1.25, zorder=5)
                axis.scatter([x], [cell[key]], s=24, marker=marker, edgecolor=color, facecolor="white",
                             linewidth=1.2, zorder=6)
    axis.hlines(limit, 1.69, 2.36, color=LIMIT, linestyle=(0, (5, 3)), linewidth=1.15, zorder=3)
    caption = "0.005 motion floor" if key == "movement" else "10% per-fold ceiling"
    axis.annotate(caption, (1.98, limit), xytext=(0, -13 if key == "movement" else -14),
                  textcoords="offset points", ha="center", va="center", fontsize=8.3, color=LIMIT)


def render(data, output):
    cells, motion_min, strain_max = data
    late = [cells[seed, arm, len(TRANSITIONS)-1] for seed in SEEDS for arm in ARMS]
    late_motion = [row["movement"] for row in late]
    late_strain = [value for row in late for value in row["folds"]]
    scales = [value for row in late for value in row["scales"]]
    translation = [row["shared_fraction"] for row in late]
    style = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
             "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True}
    with matplotlib.rc_context(style):
        figure = plt.figure(figsize=(11.5, 5.15))
        a = figure.add_axes([.092, .248, .370, .467])
        b = figure.add_axes([.605, .248, .353, .467])
        axes_style(a, .055, (0., .01, .02, .03, .04, .05), "Profile movement (RMS AUC units)")
        a.set_yticklabels([f"{tick:.2f}" if tick else "0" for tick in a.get_yticks()])
        axes_style(b, .111, (0., .025, .05, .075, .1), "Relative held distance strain")
        b.yaxis.set_major_formatter(PercentFormatter(1.))
        panel(a, cells, "movement", motion_min)
        panel(b, cells, "strain", strain_max)
        a.text(2.04, .0150, f"{min(late_motion):.4f}–{max(late_motion):.4f}", ha="center", va="center",
               fontsize=9.0, weight="bold", color=INK)
        b.text(2.04, .0310, f"{min(late_strain):.2%}–{max(late_strain):.2%}\nacross held folds",
               ha="center", va="center", fontsize=8.7, weight="bold", color=INK, linespacing=1.3)
        figure.text(.074, .945, "Evidence-score profiles still move at late checkpoints", color=INK,
                    fontsize=20.3, weight="bold", va="top")
        figure.text(.075, .869, "Archived HotpotQA development · 138 question families · three paired fits · "
                    "32 fixed evidence-score coordinates", color=MUTED, fontsize=10, va="top")
        for x, tag, title, subtitle in (
            (.075, "A", "Movement on the original axes", "Absolute displacement on fixed per-family AUC coordinates"),
            (.573, "B", "Small deformation after a scale fit", "One distance scale fitted on the opposite family fold"),
        ):
            figure.text(x, .805, tag, color=COLORS[0], fontsize=10, weight="bold", va="top")
            figure.text(x+.026, .805, title, color=INK, fontsize=11.7, weight="bold", va="top")
            figure.text(x, .761, subtitle, color=MUTED, fontsize=8.9, va="top")
        handles = [Line2D([], [], color=color, linestyle=dash, linewidth=1.8, marker="o", markerfacecolor="white",
                          markersize=4.5, label=name) for color, dash, name in zip(COLORS, DASHES, LABELS, strict=True)]
        figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(.075, .135), ncol=2, frameon=False,
                      borderaxespad=0., columnspacing=1.35, handlelength=1.9, labelcolor=MUTED, fontsize=8.9)
        figure.text(.345, .144, "Points are fit–arm cells. Lines average three fits. Late ticks in B span each cell’s two held folds.",
                    color=MUTED, fontsize=8.5, va="center")
        figure.add_artist(Line2D([.075, .959], [.104, .104], color=GRID, linewidth=.85,
                                 transform=figure.transFigure))
        figure.text(.075, .074, "At updates 192 → 256, all six fit–arm cells show material movement compatible with an approximate common similarity.",
                    color=INK, fontsize=9.0, weight="bold", va="center")
        figure.text(.075, .038, f"Late fitted scales {min(scales):.4f}–{max(scales):.4f}. "
                    f"The shared mean shift accounts for {min(translation):.1%}–{max(translation):.1%} of squared movement.",
                    color=MUTED, fontsize=8.5, va="center")
        provenance = f"Frozen aggregate SHA-256 {RECEIPT}"
        figure.savefig(output.with_suffix(".png"), dpi=300,
                       metadata={"Software": "KAM research figures", "Description": provenance})
        figure.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM research figures",
                       "Title": "Held-family HotpotQA distance strain", "Subject": provenance,
                       "CreationDate": None, "ModDate": None})
        plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output stem for PDF and PNG")
    args = parser.parse_args()
    render(load(args.input), args.output)


if __name__ == "__main__":
    main()
