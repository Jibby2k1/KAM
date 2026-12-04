"""Plot verified outcomes from the generated covariance factor fork."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RECEIPT = "087939747fdeef2d55dcd16990aa1b023d345d76c24571dc6857515a5afbac40"
SEAL = "135df1eb95b2a65a70dedefece10aa7eabfc243ec5f69b7d8de3c8b07fec46e4"
N_FAMILIES = 36864
SEEDS = tuple(map(str, range(731531, 731543)))
ARMS = (
    ("full", "Full updates"),
    ("direction_only", "Direction only"),
    ("norm_only", "Norm only"),
    ("hold_both", "Hold both"),
)
CONTRASTS = (
    ("direction_effect", "Direction effect"),
    ("norm_effect", "Norm effect"),
    ("direction_minus_norm", "Direction minus norm"),
)


def check(test, detail):
    if not test:
        raise ValueError(detail)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-14)


def read_result(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    check(sha256(raw).hexdigest() == RECEIPT, "unapproved generated aggregate")
    result = json.loads(raw)
    check(result["study"] == "kam-clause-factor-direction-norm-v1" and result["pre_held_seal_sha256"] == SEAL
          and tuple(map(str, result["fixed_seeds"])) == SEEDS and result["fresh_generated_family_count"] == N_FAMILIES
          and result["unit"] == "strict accuracy on both jointly relabeled layouts"
          and result["primary_exposure"] == 512 and result["recovery_exposure_descriptive"] == 2048
          and result["original_held_role_opened"] is False and result["raw_family_results_exported"] is False
          and result["direction_policy_screen_passed"] is True, "sealed causal-fork scope differs")
    planned, raw_scores = result["registered_primary"], result["accuracy"]
    check(set(planned) == {"direction_effect", "direction_minus_norm"}
          and set(raw_scores) == {"128", "512", "2048"}, "missing or extra primary statistic or checkpoint")
    raw_contrasts = result["descriptive_contrasts"]["512"]
    accuracies = {}
    for age, cells in raw_scores.items():
        expected = {"common"} if age == "128" else set(dict(ARMS))
        check(set(cells) == expected, "reported model arm roster differs")
        accuracies[age] = {}
        for name, stats in cells.items():
            check(type(stats["numerator"]) is int and 0 <= stats["numerator"] <= N_FAMILIES
                  and set(stats["by_fixed_fit"]) == set(SEEDS)
                  and close(stats["strict"], stats["numerator"] / N_FAMILIES)
                  and close(stats["strict"], math.fsum(stats["by_fixed_fit"].values()) / len(SEEDS)),
                  "paired strict accuracy failed reaggregation")
            accuracies[age][name] = 100. * stats["strict"]

    main = accuracies["512"]
    algebra = {
        "direction_effect": .5 * (main["full"] - main["norm_only"] + main["direction_only"] - main["hold_both"]),
        "norm_effect": .5 * (main["full"] - main["direction_only"] + main["norm_only"] - main["hold_both"]),
        "direction_minus_norm": main["direction_only"] - main["norm_only"],
    }
    contrasts = {}
    for key, _ in CONTRASTS:
        effect = 100. * raw_contrasts[key]
        check(close(effect, algebra[key]), "causal contrast failed direct arithmetic parity")
        if key in planned:
            item = planned[key]
            lo, hi = item["simultaneous_95_interval"]
            radius = result["bootstrap"]["max_centered_95_radius"]
            fits = item["by_fixed_fit"]
            check(close(effect, 100. * item["estimate"]) and set(fits) == set(SEEDS)
                  and item["positive_fixed_fits"] == sum(v > 0 for v in fits.values()) == len(SEEDS)
                  and close(lo, item["estimate"] - radius) and close(hi, item["estimate"] + radius)
                  and item["screen_positive"] is True, "paired simultaneous interval changed")
            contrasts[key] = (effect, 100. * lo, 100. * hi)
        else:
            contrasts[key] = (effect, None, None)
    return accuracies, contrasts


def figure(scores, effects):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10., "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#758297", "text.color": "#182333", "axes.labelcolor": "#243145",
        "xtick.color": "#3e4960", "ytick.color": "#3e4960", "pdf.fonttype": 42,
    })
    fig, (progress, contrast) = plt.subplots(1, 2, figsize=(11.5, 4.7),
                                             gridspec_kw={"width_ratios": [1.16, 1.]})
    fig.subplots_adjust(left=.135, right=.980, top=.743, bottom=.229, wspace=.48)
    fig.text(.078, .943, "Factor directions help early covariance learning", fontsize=20, fontweight="bold", va="top")
    fig.text(.078, .872, "Generated task · 36,864 fresh families at unseen clause counts · 12 fixed fits",
             fontsize=10.7, color="#47576c", va="top")

    y = (3., 2., 1., 0.)
    navy, teal = "#192941", "#287070"
    progress.set_title("A   Strict accuracy by update policy", loc="left", fontweight="bold", pad=9)
    progress.set_xlim(74., 101.2)
    progress.set_ylim(-.53, 3.66)
    progress.set_xticks((75., 80., 85., 90., 95., 100.))
    progress.set_yticks(y, tuple(label for _, label in ARMS))
    progress.tick_params(axis="y", length=0, pad=8)
    progress.set_xlabel("Strict accuracy in both layouts (%)")
    progress.grid(axis="x", color="#dce4ed", linewidth=.65)
    progress.set_axisbelow(True)
    start = scores["128"]["common"]
    progress.axvline(start, color="#6b778a", linestyle="--", linewidth=1.)
    progress.text(start + .35, .22, f"Shared start\n{start:.2f}%", color="#526278", fontsize=8.2, va="bottom")

    for ypos, (name, _) in zip(y, ARMS, strict=True):
        early, late = (scores[age][name] for age in ("512", "2048"))
        progress.plot((early, late), (ypos, ypos), color="#a2adb9", lw=1.3)
        progress.plot(early, ypos, "o", color=navy, ms=6, zorder=3)
        progress.plot(late, ypos, "D", markerfacecolor="white", markeredgecolor=teal, ms=6, zorder=3)
        progress.text(early, ypos - .145, f"{early:.2f}", color=navy, fontsize=8, va="top", ha="center")
        progress.text(late, ypos + .145, f"{late:.2f}", color=teal, fontsize=8, va="bottom", ha="center")
    legend = [plt.Line2D([], [], marker="o", color=navy, linestyle="none", label="512 labels"),
              plt.Line2D([], [], marker="D", color=teal, markerfacecolor="white", linestyle="none",
                         label="2,048 after release")]
    progress.legend(handles=legend, loc="upper left", bbox_to_anchor=(.08, 1.008), frameon=False,
                    ncols=2, fontsize=8.1, borderaxespad=.14, columnspacing=.9, handletextpad=.4)

    contrast.set_title("B   Paired effects at 512 labels", loc="left", fontweight="bold", pad=9)
    contrast.set_xlim(-.65, 12.4)
    contrast.set_ylim(-.53, 2.65)
    contrast.set_yticks((2., 1., 0.), tuple(label for _, label in CONTRASTS))
    contrast.tick_params(axis="y", length=0, pad=8)
    contrast.set_xticks((0., 2., 4., 6., 8., 10., 12.))
    contrast.set_xlabel("Strict accuracy difference (percentage points)")
    contrast.grid(axis="x", color="#dce4ed", linewidth=.65)
    contrast.set_axisbelow(True)
    contrast.axvline(0., color="#5e6d80", linewidth=1.)
    for y_pos, (key, _) in zip((2., 1., 0.), CONTRASTS, strict=True):
        mean, lo, hi = effects[key]
        if lo is None:
            contrast.plot(mean, y_pos, "D", markerfacecolor="white", markeredgecolor=teal, ms=6, zorder=3)
            contrast.text(mean, y_pos + .15, f"{mean:+.2f} · descriptive", color=teal, fontsize=8.3, ha="left")
        else:
            contrast.hlines(y_pos, lo, hi, color=navy, linewidth=1.9)
            contrast.plot((lo, hi), (y_pos, y_pos), "|", color=navy, ms=7)
            contrast.plot(mean, y_pos, "o", color=navy, ms=6, zorder=3)
            contrast.text(mean, y_pos + .168, f"{mean:+.2f}", color=navy, fontsize=8.7,
                          fontweight="bold", ha="center")
    fig.text(.078, .104, "All branches share the verified 128-label checkpoint, optimizer state, batches, and update clock.",
             fontsize=9., color="#47576c", va="bottom")
    fig.text(.078, .062, "Bars mark preregistered simultaneous 95% intervals. Effects concern the tested update policies on generated data.",
             fontsize=9., color="#47576c", va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--safe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(all(not args.out.with_suffix(ext).exists() for ext in (".png", ".pdf")), "figure files already exist")
    image = figure(*read_result(args.safe))
    date = datetime(2026, 12, 4, tzinfo=timezone.utc)
    image.savefig(args.out.with_suffix(".png"), dpi=180, facecolor="white",
                  metadata={"Software": "KAM reproducible covariance factor-fork figure"})
    image.savefig(args.out.with_suffix(".pdf"), facecolor="white",
                  metadata={"Title": "Factor directions help early covariance learning", "Creator": "KAM research",
                            "CreationDate": date, "ModDate": date})
    plt.close(image)


if __name__ == "__main__":
    main()
