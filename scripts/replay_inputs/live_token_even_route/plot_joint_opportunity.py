"""Plot the sealed HotpotQA local-edit feasibility result and its two ceilings."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from reduce_joint_opportunity import (
    AGE, ARM, COHORTS, POOLED_SHA256, PROTOCOL_SHA256, REQUIRED, SEEDS, STRATA, STUDY, open_document,
    require, two_of_three_ceiling,
)


SOURCE_SHA256 = "1c2b18b2387154f9c837b0611b7c7e7ee655f35d749248727d9b3545e33a2347"
INK = "#182833"
MUTED = "#52636c"
GRID = "#dfe7ea"
GATE = "#78507c"
COLORS = {"linked": "#005887", "unlinked": "#a34418"}


def read(path):
    report = open_document(path, SOURCE_SHA256)
    expected = {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "prior_pooled_sha256": POOLED_SHA256,
                "arm": ARM, "age": AGE, "layer": 23, "observed_site": "final_query",
                "source_questions": 192, "source_presentations": 384, "required_families": REQUIRED,
                "candidate_forwarded_downstream": False, "new_answer_effects_scored": False,
                "decision": "close_site_below_48"}
    require(all(type(report[key]) is type(value) and report[key] == value for key, value in expected.items()),
            "receipt does not describe the frozen feasibility test")
    require(set(report["fits"]) == set(map(str, SEEDS)) and set(report["cohorts"]) == set(COHORTS),
            "figure requires all three fits and both source strata")
    by_fit = {cohort: [] for cohort in STRATA}
    for seed in SEEDS:
        groups = report["fits"][str(seed)]["cohorts"]
        require(set(groups) == set(COHORTS) and groups["all"]["eligible_both_mirrors"] == sum(
            groups[cohort]["eligible_both_mirrors"] for cohort in STRATA), "a fit has inconsistent stratum counts")
        for cohort in STRATA:
            cell = groups[cohort]
            count = cell["eligible_both_mirrors"]
            require(cell["questions"] == COHORTS[cohort] and type(count) is int and
                    0 <= count <= cell["both_order_structural_cap"] <= COHORTS[cohort], "wrong paired denominator or count")
            by_fit[cohort].append(count)
    bounds = {cohort: two_of_three_ceiling(by_fit[cohort], COHORTS[cohort]) for cohort in STRATA}
    outcome = report["cohorts"]
    for cohort in COHORTS:
        row = outcome[cohort]
        require(row["questions"] == COHORTS[cohort] and row["eligible_at_least_two_fits"] ==
                row["eligible_exactly_two_fits"] + row["eligible_all_three_fits"], "wrong pooled eligibility denominator or count")
        if cohort in STRATA:
            require(row["eligible_at_least_two_fits"] <= bounds[cohort] <= row["structural_cap"], "inconsistent ceilings")
    for field in ("eligible_at_least_two_fits", "eligible_all_three_fits", "structural_cap"):
        require(outcome["all"][field] == sum(outcome[cohort][field] for cohort in STRATA), "inconsistent stratum partition")
    bounds_panel = (outcome["all"]["structural_cap"], sum(bounds.values()), outcome["all"]["eligible_at_least_two_fits"])
    require(bounds_panel[2] < REQUIRED <= bounds_panel[0], "wrong threshold relationship")
    return bounds_panel, by_fit


def axis_style(axis, grid_axis):
    axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
    axis.tick_params(length=0, colors=MUTED, labelsize=9, pad=5)
    axis.grid(axis=grid_axis, color=GRID, linewidth=.72)
    axis.set_axisbelow(True)


def render(bounds, by_fit, output):
    paths = [output.with_suffix(suffix) for suffix in (".png", ".pdf")]
    require(not any(path.exists() or path.is_symlink() for path in paths), "figure outputs must be new paths")
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 4.75), facecolor="white",
                                   gridspec_kw={"width_ratios": (1.18, 1)})
        fig.subplots_adjust(left=.218, right=.96, bottom=.245, top=.704, wspace=.31)
        fig.text(.065, .935, "How many questions support the local evidence edit?",
                 color=INK, fontsize=18.2, fontweight="bold", va="top")
        fig.text(.065, .876, "HotpotQA development · final query at layer 23 · top-four SiLU at update 256",
                 color=MUTED, fontsize=9.8, va="top")
        a.set_title("A  Joint eligibility across fits", loc="left", color=INK, fontsize=12, fontweight="bold", pad=11)
        b.set_title("B  Both-order eligibility in each fit", loc="left", color=INK, fontsize=12, fontweight="bold", pad=11)

        axis_style(a, "x")
        bars = a.barh((0, 1, 2), bounds, height=.53, color=("#9eb2bf", "#527e91", "#176b61"), zorder=2)
        a.set(yticks=[0, 1, 2], yticklabels=["Structural ceiling", "Ceiling from actual\nfit counts", "Exact joint count"],
              xticks=range(0, 61, 10), xlim=(0, 62), ylim=(2.58, -.72))
        a.axvline(REQUIRED, color=GATE, linestyle=(0, (4, 3)), linewidth=1.25, zorder=3)
        a.text(REQUIRED, -.50, f"Gate {REQUIRED}", color=GATE, fontsize=9.3, fontweight="bold", ha="center", va="center",
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4}, zorder=4)
        for bar, value in zip(bars, bounds, strict=True):
            a.text(value + 1.05, bar.get_y() + bar.get_height() / 2, str(value), color=INK, fontsize=11,
                   va="center", fontweight="bold")
        a.set_xlabel("Number of question families", color=MUTED, fontsize=9.2, labelpad=7)

        axis_style(b, "y")
        x = range(len(SEEDS))
        totals = [sum(values) for values in zip(*(by_fit[cohort] for cohort in STRATA), strict=True)]
        bases = [0] * len(SEEDS)
        for cohort in STRATA:
            values = by_fit[cohort]
            b.bar(x, values, bottom=bases, width=.52, color=COLORS[cohort], edgecolor="white", linewidth=.7, zorder=2)
            for i, (base, count) in enumerate(zip(bases, values, strict=True)):
                if count:
                    b.text(i, base + count / 2, str(count), color="white", fontsize=9.4,
                           ha="center", va="center", fontweight="bold")
            bases = [base + count for base, count in zip(bases, values, strict=True)]
        for i, count in enumerate(totals):
            b.text(i, count + .31, str(count), color=INK, fontsize=10.7, ha="center", va="bottom", fontweight="bold")
        b.set(xticks=list(x), xticklabels=list(map(str, SEEDS)), yticks=range(0, 11, 2), ylim=(0, 11.4), xlim=(-.55, 2.55))
        b.set_xlabel("Training seed", color=MUTED, fontsize=9.2, labelpad=7)
        b.set_ylabel("Number of question families", color=MUTED, fontsize=9.2, labelpad=8)
        cohort_key = [Patch(color=COLORS[label], label=label.capitalize()) for label in STRATA]
        fig.legend(handles=cohort_key, ncols=2, loc="upper right", bbox_to_anchor=(.969, .841),
                   frameon=False, labelcolor=MUTED, fontsize=8.9, handlelength=1.15)

        fig.text(.065, .103, "Each fit tested 192 questions, 96 per cohort. A family had to qualify in both answer orders in at least two fits.",
                 color=MUTED, fontsize=9.0)
        fig.text(.065, .059, "The single qualifying family was unlinked. The test stopped at local residual feasibility, before reader scoring.",
                 color=MUTED, fontsize=9.0)
        provenance = f"HotpotQA pooled opportunity receipt SHA-256 {SOURCE_SHA256}"
        fig.savefig(paths[0], dpi=250, metadata={"Software": "KAM scientific figures", "Description": provenance})
        fig.savefig(paths[1], metadata={"Creator": "KAM scientific figures", "Subject": provenance,
                                       "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="file stem for the PNG and PDF")
    args = parser.parse_args()
    render(*read(args.receipt), args.output)


if __name__ == "__main__":
    main()
