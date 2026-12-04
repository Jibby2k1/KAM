"""Plot certified upper bounds on attainable signed BF16 alignment."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SOURCE_SHA256 = "3dc5b4da7f7bbc0b2ee36c208e5bfa1ebd7a54c4dfe4e80cd151ad2ed17b42ca"
PROTOCOL_SHA256 = "8b6290d3564d354223a14d5408e77b3c9e92ee706e3c1a33f33af1d2b29d1841"
ROLES = ("v_plus", "v_minus", "z_plus", "z_minus")
LABELS = ("Evidence +v", "Evidence −v", "Control +z", "Control −z")
LEVELS = [0., .05, .25, .50, .75, .95, 1.]
ARTICLES, CELLS, UNRESOLVED, TARGET = 52, 594, 30, .95
INK, MUTED, GRID = "#1d3541", "#475c68", "#dce6eb"
EVIDENCE, CONTROL, CUT = "#0b6c80", "#704c86", "#965216"


def require(check, message):
    if not check:
        raise ValueError(message)


def read_receipt(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected == SOURCE_SHA256, "wrong sealed BF16 lattice aggregate")
    data = json.loads(raw)
    require(data["study"] == "kam-nq-centered-bf16-direction-lattice-v1" and data["protocol_sha256"] == PROTOCOL_SHA256
            and data["development_only"] is True and data["saved_score_values_accessed"] is False
            and data["model_forward_run"] is False and data["edits_or_plans_issued"] is False
            and data["articles"] == ARTICLES and data["states_per_article"] == 12
            and data["registered_evaluated_cells"] == CELLS and data["other_cells_unevaluated"] == UNRESOLVED
            and data["signed_alignment_minimum"] == TARGET and data["maximum_dose_multiple"] == 1.05,
            "the registered scale, study or no-score scope differs")
    require(CELLS + UNRESOLVED == ARTICLES * 12 and data["cells_with_at_least_one_signed_impossibility"] == CELLS
            and data["certified_impossible_sign_count_per_cell"] == {"0": 0, "1": 0, "2": 0, "3": 0, "4": CELLS}
            and data["registered_cells_by_fit"] == {"731201": 197, "731211": 200, "731221": 197}
            and data["original_precondition_replay"] == {"four_signed_edits_evaluated": CELLS, "insufficient_tangent_cap": UNRESOLVED},
            "state-level counts or completeness do not close")
    require(data["articles_with_a_certified_impossible_sign_by_width"] == {"2k-4k": 26, "4k-8k": 26},
            "the article-level exclusion does not cover both width bands")
    for key in ("original_cap_preserved", "original_cap_dropped_and_unexamined_cells_unresolved"):
        require(data[key] == {"at_most_articles": 0, "at_most_articles_by_width": {"2k-4k": 0, "4k-8k": 0},
                              "coverage_gate_certified_impossible": True, "required_articles": 24, "required_each_band": 8},
                "the upper limit after conservative treatment of missing cells differs")
    require(set(data["signed_roles"]) == set(ROLES), "the four signed directions changed")
    quantiles = {}
    for role in ROLES:
        record = data["signed_roles"][role]
        values = record["upper_signed_alignment_quantiles"]
        require(record["quantile_probabilities"] == LEVELS and len(values) == len(LEVELS)
                and all(math.isfinite(x) and 0. <= x < TARGET for x in values) and values == sorted(values)
                and record["cells_certified_impossible"] == CELLS and record["cells_unresolved"] == 0,
                "an upper-bound distribution is incomplete or inconsistent with the certificate")
        quantiles[role] = tuple(values[i] for i in (1, 3, 5, 6))
    return quantiles


def draw(quantiles, output):
    title = "BF16 bounds exclude every evaluated signed direction"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "pdf.fonttype": 42, "figure.facecolor": "white"}):
        figure, axis = plt.subplots(figsize=(7.65, 3.83))
        figure.subplots_adjust(left=.21, right=.957, top=.747, bottom=.333)
        figure.text(.043, .952, title, va="top", ha="left", fontsize=14.25, weight="bold")
        figure.text(.043, .858, "Natural Questions at the registered upper dose of 1.05d", va="top",
                    fontsize=9.8, color=MUTED)
        axis.set_ylim(3.52, -.60)
        axis.set_yticks(range(len(LABELS)), LABELS)
        axis.set_xticks((.78, .82, .86, .90, .94, .98), ("0.78", "0.82", "0.86", "0.90", "0.94", "0.98"))
        axis.set_xlim(.777, .986)
        axis.axvspan(TARGET, .986, color="#fbf1e5", linewidth=0., zorder=0)
        axis.grid(axis="x", color=GRID, linewidth=.7, zorder=0)
        axis.axvline(TARGET, color=CUT, linewidth=1.2, linestyle=(0, (4, 2)), zorder=1)
        axis.text(TARGET + .004, -.38, "0.95\nrequired", va="center", ha="left", fontsize=8.4, color=CUT)
        for i, role in enumerate(ROLES):
            left, median, right, maximum = quantiles[role]
            color = EVIDENCE if i < 2 else CONTROL
            axis.hlines(i, right, maximum, color=color, linestyle=(0, (2, 3)), linewidth=1., alpha=.7, zorder=2)
            axis.hlines(i, left, right, color=color, linewidth=2.15, zorder=3)
            axis.vlines((left, right), i - .084, i + .084, color=color, linewidth=1.2, zorder=3)
            axis.scatter(median, i, marker="o", s=28, color=color, zorder=4)
            axis.scatter(maximum, i, marker="D", s=26, linewidths=1.22, edgecolors=color, facecolors="white", zorder=5)
            axis.text(maximum + .0038, i, f"{maximum:.4f}", va="center", ha="left", fontsize=8.3, color=color)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
        axis.tick_params(axis="both", length=0, pad=6)
        axis.tick_params(axis="x", labelcolor=MUTED, labelsize=8.5)
        axis.set_xlabel("Conservative upper bound on attainable signed cosine", fontsize=9.6, labelpad=7)
        legend = [
            Line2D([], [], color=MUTED, lw=2, label="5th–95th percentile"),
            Line2D([], [], color=MUTED, marker="o", ms=4.5, linestyle="none", label="Median"),
            Line2D([], [], color=MUTED, marker="D", markerfacecolor="white", ms=4.5, linestyle="none", label="Maximum"),
        ]
        figure.legend(handles=legend, loc="lower left", bbox_to_anchor=(.033, .164), ncol=3,
                      frameon=False, fontsize=8.5, handlelength=1.65, columnspacing=1.45)

        figure.text(.043, .098, "All 2,376 evaluated directions across 594 cells have bounds below 0.95.",
                    fontsize=8.65, color=INK)
        figure.text(.043, .045, "Every article has a certified failure, so 0/52 can pass even with 30 unevaluated cells unresolved.",
                    fontsize=8.65, color=MUTED)
        figure.savefig(output.with_suffix(".png"), dpi=300, metadata={
            "Title": title, "Description": f"Verified aggregate SHA-256: {SOURCE_SHA256}"})
        figure.savefig(output.with_suffix(".pdf"), metadata={
            "Title": title, "Subject": f"Verified aggregate SHA-256: {SOURCE_SHA256}", "CreationDate": None, "ModDate": None})
        plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    draw(read_receipt(args.receipt, args.sha256), args.output_prefix)
