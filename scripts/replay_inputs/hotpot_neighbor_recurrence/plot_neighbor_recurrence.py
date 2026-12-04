"""Plot the verified HotpotQA top-four score-neighbor recurrence aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

RECEIPT = "a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7"
PROTOCOL = "229ff22c82840689b22a8d552b53852974cc5f54ef60f933a079f71b13ef9d87"
PROJECTION = "3a36024797933a0dd75af52d33fc86f2ba26d4517b427ea3be5d1a0235536e31"
ARMS = ("top4-linear", "top4-silu")
SEEDS = (731201, 731211, 731221)
AGES = (64, 128, 192, 256)
TRANSITIONS = ("64-128", "128-192", "192-256")
FIELDS = ("observed_recurrence", "randomized_mean_recurrence", "alignment_adjusted_recurrence")
INK, MUTED, GRID, TEAL, ORANGE, NULL = "#192d37", "#455b68", "#dce5ea", "#007466", "#9c4d2b", "#607186"
ZERO, LIMIT = "#8b9ca6", "#a25335"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(first, second):
    return isclose(first, second, rel_tol=0., abs_tol=2e-15)


def read_row(row):
    require(set(row) == set(FIELDS), "Recurrence fields changed")
    observed, randomized, adjusted = (row[field] for field in FIELDS)
    require(all(type(value) is float and isfinite(value) for value in (observed, randomized, adjusted))
            and 0. <= observed <= 1. and 0. <= randomized <= 1.
            and same(observed-randomized, adjusted), "Invalid observed/reference recurrence or adjustment")
    return observed, randomized, adjusted


def require_mean(measured, values):
    require(all(same(stated, mean(entries)) for stated, entries in zip(measured, zip(*values), strict=True)),
            "Recorded recurrence does not reaggregate from its admitted fit/transition cells")


def read_receipt(path):
    payload = path.read_bytes()
    require(sha256(payload).hexdigest() == RECEIPT, "Wrong frozen recurrence aggregate SHA-256")
    x = json.loads(payload)
    require(x["study"] == "kam-hotpot-archived-top4-neighbor-recurrence-numerics-v1"
            and x["scope"] == "archived_hotpotqa_development" and x["families"] == 138
            and x["cohort_families"] == {"linked": 68, "unlinked": 70}
            and tuple(x["arms"]) == ARMS and tuple(x["fit_seeds"]) == SEEDS and tuple(x["ages"]) == AGES
            and x["neighbors"] == 8 and x["coordinates_per_family"] == 32
            and x["protocol_sha256"] == PROTOCOL and x["projection_receipt_sha256"] == PROJECTION
            and x["reference_draws"] == 4096 and x["reference_seed"] == 901269
            and x["native_outcomes_opened"] is False and x["new_inference_run"] is False
            and x["individual_family_values_exported"] is False,
            "Invalid archived development-panel authority")
    fits = x["by_fit"]
    transitions = x["pooled_by_transition"]
    require(set(fits) == {str(seed) for seed in SEEDS} and set(transitions) == set(TRANSITIONS),
            "Incomplete fixed fit or transition coverage")
    cells = {}
    contrasts = {}
    for seed in SEEDS:
        fixed = fits[str(seed)]
        for arm in ARMS:
            group = fixed["arms"][arm]
            require(set(group["by_transition"]) == set(TRANSITIONS), "Missing fitted transition")
            for transition in TRANSITIONS:
                cells[seed, arm, transition] = read_row(group["by_transition"][transition])
            require_mean(read_row(group["recurrence"]), [cells[seed, arm, t] for t in TRANSITIONS])
        diff = fixed["silu_minus_linear_adjusted"]
        require(same(diff, mean(cells[seed, ARMS[1], t][2] - cells[seed, ARMS[0], t][2] for t in TRANSITIONS))
                and fixed["silu_minus_linear_sign"] == (diff > 0) - (diff < 0), "Fit contrast failed reaggregation")
        contrasts[seed] = diff

    by_arm = {}
    for arm in ARMS:
        levels = []
        for transition in TRANSITIONS:
            row = read_row(transitions[transition]["arms"][arm])
            require_mean(row, [cells[seed, arm, transition] for seed in SEEDS])
            levels.append(row)
        by_arm[arm] = levels
        require_mean(read_row(x["pooled_by_arm"][arm]), levels)
    for step, transition in enumerate(TRANSITIONS):
        require(same(transitions[transition]["silu_minus_linear_adjusted"],
                     by_arm[ARMS[1]][step][2] - by_arm[ARMS[0]][step][2]), "Incorrect pooled transition difference")
    effect = x["silu_minus_linear_adjusted"]
    gate = x["material_absolute_difference"]
    positivity = x["decision"]["subsample_sign_counts"]
    hits, n = x["decision"]["subsample_agreement_count"], x["decision"]["subsample_total"]
    require(same(effect, mean(contrasts.values())) and effect > 0. and gate == .05
            and abs(effect) < gate and any(value < 0. for value in contrasts.values())
            and x["subsamples"] == n == 256 and x["subsample_families_by_cohort"] == {"linked": 54, "unlinked": 56}
            and hits == positivity["positive"] and sum(positivity.values()) == n and hits/n < .90
            and x["decision"]["criteria"] == {"absolute_difference_at_least_material_threshold": False,
                                             "all_three_fits_have_same_nonzero_sign": False,
                                             "at_least_ninety_percent_subsamples_have_same_nonzero_sign": False}
            and x["decision"]["status"] == "material-difference-gate-missed", "Frozen decision gate did not reproduce")
    return by_arm, contrasts, effect, gate, hits, n


def pp(value, decimals=3):
    if value == 0.:
        return "0"
    return f"{value:+.{decimals}f}".replace("-", "−")


def axes_style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#9babb3")
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", colors=MUTED, length=0, labelsize=9, pad=5)
    axis.minorticks_off()
    axis.yaxis.label.set_color(MUTED)
    axis.xaxis.label.set_color(MUTED)


def levels(axis, by_arm):
    axes_style(axis)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.set(xlim=(-.10, 2.14), ylim=(0., 1.02), xticks=(0, 1, 2),
             xticklabels=[f"{a} → {b}" for a, b in zip(AGES[:-1], AGES[1:], strict=True)],
             yticks=(0., .25, .50, .75, 1.), xlabel="Adjacent optimizer updates")
    axis.yaxis.set_major_formatter(PercentFormatter(1.))
    for arm, color, mark, state, dash in zip(ARMS, (TEAL, ORANGE), ("o", "D"), ("white", ORANGE), ("-", "--"), strict=True):
        data = by_arm[arm]
        axis.plot(range(3), [x[0] for x in data], color=color, linestyle=dash, marker=mark, linewidth=2,
                  markersize=7 if arm == ARMS[0] else 4.5, markerfacecolor=state, zorder=5 if arm == ARMS[1] else 4,
                  clip_on=False)
        axis.plot(range(3), [x[1] for x in data], color=NULL, linestyle=":", alpha=.82, linewidth=1.7,
                  marker=mark, markersize=6 if arm == ARMS[0] else 3.4, markerfacecolor="white", zorder=3)
    latest = sorted(by_arm[arm][-1][0] for arm in ARMS)
    earliest = sorted(by_arm[arm][0][0] for arm in ARMS)
    for x, span in ((0, earliest), (2, latest)):
        axis.annotate(f"{span[0]:.1%}–{span[1]:.1%}", (x, span[1]), xytext=(0, 10), textcoords="offset points",
                      va="bottom", ha="left" if x == 0 else "right", color=INK, fontsize=9.1, weight="bold")
    reference_mean = mean(value[1] for arm in ARMS for value in by_arm[arm])
    axis.annotate(f"Randomized reference ≈ {reference_mean:.2%}", (1, reference_mean),
                  xytext=(0, 12), textcoords="offset points", ha="center", va="bottom", color=NULL, fontsize=9)


def magnitudes(axis, overview, contrasts, effect, gate):
    axes_style(overview)
    overview.spines["bottom"].set_visible(False)
    gate *= 100
    overview.set(xlim=(-5.42, 5.42), ylim=(-.4, .4), yticks=[], xticks=(-gate, 0, gate),
                 xticklabels=("−5 pp", "0", "+5 pp"))
    overview.tick_params(axis="x", pad=1, labelsize=8)
    overview.hlines(0, -gate, gate, color=GRID, linewidth=3.2)
    overview.vlines((-gate, gate), -.27, .27, color=LIMIT, linewidth=1.3)
    overview.scatter([effect*100], [0], s=35, color="white", edgecolor=TEAL, linewidth=1.7, zorder=4)
    overview.text(.018, 1.03, "Full threshold scale", transform=overview.transAxes, color=MUTED, fontsize=8.2)

    axes_style(axis)
    axis.set(xlim=(-.86, .86), ylim=(-.5, 3.45), yticks=(3, 2, 1, 0),
             yticklabels=[f"Fit {seed}" for seed in SEEDS] + ["Pooled"],
             xticks=(-.8, -.4, 0., .4, .8), xlabel="Adjusted SiLU − linear (percentage points, detail)")
    axis.set(xticklabels=[pp(value, 1) for value in (-.8, -.4, 0., .4, .8)])
    axis.tick_params(axis="y", pad=10)
    axis.axvline(0, color=ZERO, linewidth=1.0, zorder=1)
    for y, raw in zip((3, 2, 1, 0), [*contrasts.values(), effect], strict=True):
        x = 100*raw
        color = TEAL if y == 0 else NULL
        axis.hlines(y, 0, x, color=color, linewidth=1.25)
        axis.scatter([x], [y], marker="D" if y == 0 else "o", s=46 if y == 0 else 30,
                     facecolor="white" if y == 0 else color, edgecolor=color, linewidth=1.4, zorder=3)
        # Keep long labels readable even at an outer fit position.
        label_right = -.77 < x < .44 and x >= 0.
        axis.annotate(pp(x), (x, y), xytext=(8 if label_right else -8, 7 if x >= .44 else 0), textcoords="offset points",
                      ha="left" if label_right else "right", va="center", fontsize=8.8, color=color, weight="bold")


def render(data, output):
    by_arm, contrasts, effect, gate, sign_hits, subsamples = data
    style = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
             "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True}
    with matplotlib.rc_context(style):
        figure = plt.figure(figsize=(11.5, 5.15))
        a = figure.add_axes([.081, .247, .414, .467])
        b = figure.add_axes([.663, .247, .296, .348])
        overview = figure.add_axes([.663, .649, .296, .064])
        levels(a, by_arm)
        magnitudes(b, overview, contrasts, effect, gate)
        figure.text(.073, .944, "Evidence-score neighbors recur more at later checkpoints",
                    color=INK, fontsize=19.6, weight="bold", va="top")
        figure.text(.075, .869, "Archived HotpotQA development · 138 question families · three fixed paired fits · eight nearest neighbors",
                    color=MUTED, fontsize=10, va="top")
        for x, tag, title, subtitle in (
            (.075, "A", "Observed recurrence rises in both arms", "Cross-age overlap of neighbors in evidence-score profiles"),
            (.592, "B", "No material SiLU advantage", "Observed overlap minus the reindexed reference, by fit"),
        ):
            figure.text(x, .805, tag, color=TEAL, fontsize=10, weight="bold", va="top")
            figure.text(x+.027, .805, title, color=INK, fontsize=11.6, weight="bold", va="top")
            figure.text(x, .760, subtitle, color=MUTED, fontsize=8.9, va="top")
        handles = [Line2D([], [], color=color, linestyle=dash, linewidth=1.8, marker=marker,
                          markerfacecolor=face, markersize=5.2, label=name)
                   for color, dash, marker, face, name in ((TEAL, "-", "o", "white", "Linear query"),
                                                            (ORANGE, "--", "D", ORANGE, "SiLU query"),
                                                            (NULL, ":", "", NULL, "Randomized reference"))]
        figure.legend(handles=handles, loc="lower left", bbox_to_anchor=(.077, .119), ncol=3,
                      frameon=False, borderaxespad=0., columnspacing=1.2, handlelength=1.9,
                      labelcolor=MUTED, fontsize=8.7)
        figure.add_artist(Line2D([.076, .959], [.100, .100], color=GRID, linewidth=.85,
                                 transform=figure.transFigure))
        figure.text(.076, .069, f"Material-difference gate missed  ·  {pp(100*effect)} pp pooled  ·  "
                    f"{sign_hits}/{subsamples} subsamples agree in sign ({sign_hits/subsamples:.1%}, required 90%)",
                    color=INK, fontsize=9.1, weight="bold", va="center")
        figure.text(.076, .035, "Reference shuffles family correspondence within linked and unlinked strata. "
                    "Recurrence describes score geometry.", color=MUTED, fontsize=8.5, va="center")
        provenance = f"Frozen aggregate SHA-256 {RECEIPT}"
        figure.savefig(output.with_suffix(".png"), dpi=300,
                       metadata={"Software": "KAM research figures", "Description": provenance})
        figure.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM research figures",
                       "Title": "HotpotQA score-neighbor recurrence", "Subject": provenance,
                       "CreationDate": None, "ModDate": None})
        plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output stem for PDF and PNG")
    options = parser.parse_args()
    render(read_receipt(options.input), options.output)


if __name__ == "__main__":
    main()
