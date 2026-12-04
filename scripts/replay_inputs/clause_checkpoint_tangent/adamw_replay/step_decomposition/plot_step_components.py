"""Render the approved aggregate AdamW teacher-work decomposition."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


PIN = "e08746f31f662741bfd654fecf8390780bfc2425c437ac18850fd9b265ab2195"
PROSPECT_PIN = "17bf2a52c2c4206e522dca4ae1fcf92d2a38faf2de9dcafa454dadd2734bb6e4"
ORIGINAL_PIN = "ac04006e43ead4dd265e3b64604bf56d2afeb61813c5607745b69c4f421b1b72"
ARMS = {"full": "Trained factors", "frozen_factors": "Frozen factors", "direct_matrix": "Direct matrix"}
TERMS = {
    "raw_current": ("Raw gradient, same rate", "#dce4ee", "#54708a"),
    "diagonal_current": ("Gradient with observed diagonal", "#328a94", "#276671"),
    "realized_first_order": ("Realized first-order step", "#243551", "#243551"),
}
FIT_IDS = tuple(map(str, range(731531, 731543)))
Y = (2, 1, 0)
INK, MUTED, GRID = "#17243a", "#4a586e", "#e2e9f1"
TITLE = "What accounts for AdamW’s teacher alignment?"


def require(test, message):
    if not test:
        raise ValueError(message)


def mean(values):
    return math.fsum(values) / len(values)


def checked_input(path):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == PIN, "Input differs from the approved safe receipt")
    doc = json.loads(data)
    require(doc["study"] == "kam-generated-clause-adamw-teacher-step-decomposition-v1"
            and doc["prospect_sha256"] == PROSPECT_PIN and doc["old_safe_aggregate_sha256"] == ORIGINAL_PIN
            and doc["held_roles_opened"] is False and doc["full_original_aggregate_byte_exact"] is True
            and doc["primary_updates_per_fit"] == 12 and doc["total_primary_updates"] == 432
            and doc["original_checkpoints_byte_exact"] == 144
            and doc["original_checkpoints_layout_and_tensor_exact"] == 144
            and doc["multiplicative_box"] == [.75, 1.25]
            and tuple(map(str, doc["roster"])) == FIT_IDS, "Study, role, or sample shape differs")
    fixed = doc["fixed_fit_summaries"]
    require(set(doc["by_arm"]) == set(ARMS) and set(fixed) == set(FIT_IDS)
            and all(set(row) == set(ARMS) for row in fixed.values()), "Fixed-fit arm roster differs")
    result = {}
    for arm in ARMS:
        pooled = doc["by_arm"][arm]
        fixed_arm = [fixed[seed][arm] for seed in FIT_IDS]
        require(pooled["total_updates"] == 144 and pooled["fixed_fits"] == len(FIT_IDS)
                and all(fit["updates"] == 12 for fit in fixed_arm), "Update denominators differ")
        term_means = {}
        for key, measurement in pooled["teacher_projection"].items():
            fit_values = [fit["teacher_projection"][key] for fit in fixed_arm]
            value = measurement["mean"]
            require(math.isfinite(value) and all(math.isfinite(x) for x in fit_values)
                    and math.isclose(value, mean(fit_values), rel_tol=0., abs_tol=1e-15), "Pooled means did not replay")
            term_means[key] = value
        predicted = math.fsum(term_means[key] for key in ("diagonal_current", "first_moment_substitution",
                                                         "weight_decay", "arithmetic_remainder"))
        require(math.isclose(predicted, term_means["realized_first_order"], rel_tol=0., abs_tol=1e-15),
                "Reported first-order decomposition did not close")
        robust_counts = []
        for baseline in ("raw", "diagonal"):
            counts = pooled["step_robustness_counts"][baseline]
            n = counts["strictly_positive"]
            require(sum(counts.values()) == 144 and 0 <= n <= 144
                    and n == sum(fit["step_robustness_counts"][baseline]["strictly_positive"]
                                 for fit in fixed_arm), "Per-step robustness did not replay")
            robust_counts.append(n)
        result[arm] = term_means, robust_counts
    return result


def visual(data):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8b99ab", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.8, 5.4), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=(1.82, 1.0), left=.164, right=.968, top=.725, bottom=.265, wspace=.30)
    ax = fig.add_subplot(gs[0])
    table = fig.add_subplot(gs[1])

    fig.text(.058, .946, TITLE, fontsize=20, fontweight="bold", va="top")
    fig.text(.058, .879, "Generated clause training · 128–512 labels · 12 fixed fits per arm",
             color=MUTED, fontsize=10.5, va="top")
    handles = [Patch(facecolor=face, edgecolor=edge, label=label) for label, face, edge in TERMS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.056, .831), frameon=False,
               ncols=3, handlelength=1.3, handleheight=.79, columnspacing=1.65, fontsize=9.3, borderpad=0.)

    ax.set_title("A   Mean teacher projection", loc="left", fontsize=11.8, fontweight="bold", pad=10)
    ax.spines.left.set_visible(False)
    ax.set_xlim(0, .704)
    ax.set_ylim(-.49, 2.57)
    ax.set_yticks(Y, tuple(ARMS.values()))
    ax.set_xticks([0.0, .15, .30, .45, .60], ["0", ".15", ".30", ".45", ".60"])
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.axvline(0., color="#8b99ab", lw=.85)
    ax.set_xlabel("Effective-matrix projection onto the unit teacher", labelpad=8)

    for y, (arm, _) in zip(Y, ARMS.items(), strict=True):
        values, _ = data[arm]
        for offset, (term, (_, fill, edge)) in zip((.24, 0., -.24), TERMS.items(), strict=True):
            magnitude = values[term]
            ax.barh(y + offset, magnitude, height=.169, facecolor=fill, edgecolor=edge, linewidth=.75, zorder=3)
            number = f"{magnitude:.4f}" if term == "raw_current" else f"{magnitude:.3f}"
            ax.text(magnitude + .012, y + offset, number, va="center",
                    ha="left", color=edge, fontsize=8.7)

    table.set_title("B   Robustly positive updates", loc="left", fontsize=11.8, fontweight="bold", pad=10)
    table.set_axis_off()
    table.set_xlim(0., 1.06)
    table.set_ylim(-.75, 2.93)
    table.text(.01, 2.71, "±25% coordinate-wise stress", color=MUTED, fontsize=9.1, va="center")
    table.text(.60, 2.40, "Raw", color="#54708a", fontsize=9.1, fontweight="bold", ha="center", va="center")
    table.text(.87, 2.40, "Diagonal", color="#276671", fontsize=9.1, fontweight="bold", ha="center", va="center")
    table.hlines((2.27, 1.48, .48, -.40), .01, 1.03, color=GRID, lw=.85)
    for y, (arm, label) in zip(Y, ARMS.items(), strict=True):
        _, counts = data[arm]
        table.text(.01, y, label, color=INK, fontsize=8.6, va="center")
        for x, value, col in zip((.60, .87), counts, ("#54708a", "#276671"), strict=True):
            table.text(x, y, f"{value}/144", color=col, fontsize=9.3, ha="center", va="center")
    table.text(.01, -.58, "Lower bound above zero at a fixed state", color=MUTED, fontsize=8.1, va="center")

    full = data["full"][0]
    coefficient, exponent = f"{full['arithmetic_remainder']:+.2e}".split("e")
    superscript = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    components = ("Trained factors, after diagonal weighting    "
                  f"First-moment substitution {full['first_moment_substitution']:+.3f}    "
                  f"Weight decay {format(full['weight_decay'], '+.6f').replace('-', '−')}    "
                  f"Arithmetic remainder {coefficient.replace('-', '−')} × 10{superscript}")
    fig.text(.058, .112, components, fontsize=9.0, color=INK, va="bottom")
    fig.text(.058, .066, "Local accounting in saved parameter coordinates. The raw gradient is a reference for scale.",
             fontsize=9.0, color=MUTED, va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--safe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    png, pdf = (args.output.with_suffix(ext) for ext in (".png", ".pdf"))
    require(not png.exists() and not pdf.exists(), "Output already exists")
    figure = visual(checked_input(args.safe))
    time = datetime(2026, 12, 4, tzinfo=timezone.utc)
    figure.savefig(png, dpi=180, facecolor="white", metadata={"Software": "KAM reproducible AdamW step analysis"})
    figure.savefig(pdf, facecolor="white", metadata={"Title": TITLE, "Creator": "KAM research",
                                                   "CreationDate": time, "ModDate": time})
    plt.close(figure)


if __name__ == "__main__":
    main()
