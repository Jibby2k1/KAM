"""Render the verified 2Wiki evidence-score neighbor recurrence aggregate."""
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
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter


RECEIPT = "d87b6495e8148a0f437cfd19e53ad02037be58f69717d077b8e28f38e870b606"
HOTPOT_RECEIPT = "a50b129c0f4f40aa7c33f4563252bf356097aab5946b9f18e856d39c28ae61e7"
PROTOCOL = "1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c"
PROJECTION = "05e0cfbc34dd32225f3860732e3a630ad7d4025ce219e0f250e24ce8fec858ea"
ARMS = ("top4-linear", "top4-silu")
LABELS = ("Linear", "SiLU")
AGES = (64, 128, 192, 256)
SEEDS = (731201, 731211, 731221)
TRANSITIONS = ("64-128", "128-192", "192-256")
FIELDS = ("observed_recurrence", "randomized_mean_recurrence", "alignment_adjusted_recurrence")
INK, MUTED, RULE = "#192d37", "#455b68", "#dbe4ea"
TEAL, COPPER, NEUTRAL = "#007466", "#a44a2b", "#627583"
COLORS = (TEAL, COPPER)
MARKERS = ("o", "D")
LINESTYLES = ("-", (0, (4, 2.6)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(first, second):
    return isclose(first, second, abs_tol=2e-15, rel_tol=0.)


def signed(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, "aggregate SHA-256 differs from frozen receipt")
    return json.loads(raw)


def read_level(row):
    require(set(row) == set(FIELDS), "recurrence fields changed")
    observed, reference, adjusted = (row[key] for key in FIELDS)
    require(all(type(value) is float and isfinite(value) for value in (observed, reference, adjusted))
            and 0 <= observed <= 1 and 0 <= reference <= 1 and same(adjusted, observed - reference),
            "observed, randomized or adjusted measure is invalid")
    return observed, reference, adjusted


def read_twowiki(path):
    value = signed(path, RECEIPT)
    require(value["study"] == "kam-twowiki-native-neighbor-replication-v1"
            and value["scope"] == "independently_sourced_2wiki_archived_panel"
            and value["protocol_sha256"] == PROTOCOL and value["projection_receipt_sha256"] == PROJECTION
            and value["primary_cohort"] == "unlinked" and value["primary_practical_threshold"] == 0.10
            and tuple(value["ages"]) == AGES and tuple(value["arms"]) == ARMS and tuple(value["fit_seeds"]) == SEEDS
            and value["neighbors"] == 8 and value["rank_coordinates"] == 32 and value["pooled_reference_draws"] == 4096
            and value["model_outcomes_opened"] is False and value["new_inference_run"] is False
            and value["score_or_profile_rows_exported"] is False, "frozen 2Wiki recurrence authority differs")
    cohort = value["cohorts"]["unlinked"]
    require(cohort["family_count"] == 148 and value["cohorts"]["linked"]["family_count"] == 19,
            "independent unlinked or descriptive linked scope changed")
    levels, fits, rises, fit_rises = {}, {}, {}, {}
    for arm in ARMS:
        row = cohort["arms"][arm]
        require(set(row["by_transition"]) == set(TRANSITIONS) and set(row["by_fit"]) == set(map(str, SEEDS)),
                "incomplete 2Wiki arm trajectory")
        fits[arm] = tuple(tuple(read_level(row["by_fit"][str(seed)][t]) for t in TRANSITIONS) for seed in SEEDS)
        levels[arm] = tuple(read_level(row["by_transition"][t]) for t in TRANSITIONS)
        for t, level in enumerate(levels[arm]):
            require(all(same(number, mean(group[t][kind] for group in fits[arm])) for kind, number in enumerate(level)),
                    "pooled level does not match the fixed fit trajectory")
        rises[arm] = levels[arm][-1][2] - levels[arm][0][2]
        fit_rises[arm] = tuple(fit[-1][2] - fit[0][2] for fit in fits[arm])
        require(same(rises[arm], row["temporal_change"]) and all(
            same(number, row["temporal_change_by_fit"][str(seed)]) for seed, number in zip(SEEDS, fit_rises[arm], strict=True)
        ), "registered earliest-to-latest adjusted rise has inconsistent accounting")
    decision = cohort["decision"]
    require(decision["status"] == "shared-stabilization-replicated"
            and set(decision["criteria"]) == {"at_least_ninety_percent_joint_positive_subsamples", "both_arms_clear_ten_points",
                                              "every_fit_positive_in_both_arms"}
            and all(flag is True for flag in decision["criteria"].values())
            and all(rises[arm] >= .10 and min(fit_rises[arm]) > 0 for arm in ARMS)
            and decision["joint_positive_subsamples"] == decision["subsamples"] == 256,
            "replication decision or finite subsample evidence changed")
    return levels, fits, rises, fit_rises, decision


def read_hotpot(path):
    value = signed(path, HOTPOT_RECEIPT)
    require(value["study"] == "kam-hotpot-archived-top4-neighbor-recurrence-numerics-v1"
            and value["scope"] == "archived_hotpotqa_development" and value["families"] == 138
            and tuple(value["arms"]) == ARMS and tuple(value["ages"]) == AGES and value["neighbors"] == 8,
            "HotpotQA development reference authority differs")
    by_transition = value["pooled_by_transition"]
    return {arm: tuple(read_level(by_transition[t]["arms"][arm])[0] for t in (TRANSITIONS[0], TRANSITIONS[-1])) for arm in ARMS}


def clean_axes(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=RULE, linewidth=.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor=MUTED)


def render(output, summary, hotpot=None):
    levels, fits, rises, fit_rises, decision = summary
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": MUTED, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.facecolor": "white", "figure.facecolor": "white", "pdf.fonttype": 42,
        "pdf.compression": 9, "figure.dpi": 160, "savefig.dpi": 300,
    })
    fig = plt.figure(figsize=(9.5, 4.75))
    left = fig.add_axes((.109, .285, .435, .43))
    right = fig.add_axes((.681, .35, .261, .30))
    fig.text(.082, .925, "Evidence-score neighborhoods stabilize on 2Wiki", fontsize=21, fontweight="bold")
    fig.text(.083, .865, "148 independent unlinked families  ·  Three matched fits  ·  Eight nearest neighbors",
             fontsize=10.5, color=MUTED)

    fig.text(.083, .777, "A", fontsize=11, fontweight="bold")
    fig.text(.11, .777, "Observed neighbor recurrence", fontsize=13, fontweight="bold")
    handles = [Line2D((0, 1), (.5, .5), color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=5,
                      label=label) for color, marker, ls, label in zip(COLORS, MARKERS, LINESTYLES, LABELS, strict=True)]
    left.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.02, .02), frameon=False,
                labelcolor=INK, handletextpad=.55, borderpad=0, fontsize=9.5, ncol=2)
    lane = (0, 1, 2)
    for j, (arm, color, shape, ls) in enumerate(zip(ARMS, COLORS, MARKERS, LINESTYLES, strict=True)):
        for fit in fits[arm]:
            left.plot(lane, [row[0] for row in fit], color=color, linewidth=.9, alpha=.21, zorder=2)
        observed = [row[0] for row in levels[arm]]
        left.plot(lane, observed, color=color, linewidth=2.1, linestyle=ls, zorder=3+j)
        left.scatter(lane, observed, marker=shape, color=color, s=(62 if j == 0 else 42),
                     edgecolors="white", linewidths=.8, zorder=5+j)
        for index, shift in ((0, (1, 15 if j == 0 else -22)), (2, (0, 15 if j == 0 else -24))):
            left.annotate(f"{observed[index]:.1%}", xy=(index, observed[index]), xytext=shift, textcoords="offset points",
                          color=color, size=9.3, weight="bold", ha="center", va="center")
    left.set_xlim(-.22, 2.25)
    left.set_ylim(.595, 1.015)
    left.set_xticks(lane, ("64→128", "128→192", "192→256"))
    left.set_xlabel("Adjacent checkpoint updates", labelpad=9)
    left.yaxis.set_major_locator(FixedLocator((.60, .70, .80, .90, 1.00)))
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    clean_axes(left, "y")

    fig.text(.625, .777, "B", fontsize=11, fontweight="bold")
    fig.text(.652, .777, "Both arms clear +10 pp", fontsize=13, fontweight="bold")
    right.axvline(10, color=NEUTRAL, linestyle=(0, (2.8, 2.3)), linewidth=1.25, zorder=2)
    right.text(10, 1.44, "Registered\nthreshold", fontsize=8, color=NEUTRAL, ha="center", va="bottom", linespacing=1.25)
    for j, (arm, color, marker) in enumerate(zip(ARMS, COLORS, MARKERS, strict=True)):
        y = 1-j
        point = 100*rises[arm]
        right.plot((0, point), (y, y), color=color, alpha=.34, linewidth=5, solid_capstyle="round", zorder=2)
        right.plot(point, y, marker=marker, color=color, markersize=6.8, zorder=4)
        right.text(point+1.1, y, f"+{point:.2f}", color=color, va="center", fontsize=10.2, weight="bold")
        right.scatter([100*x for x in fit_rises[arm]], [y-.23]*len(SEEDS), marker=marker, color=color,
                      alpha=.53, s=15, linewidths=0, zorder=3)
    right.set(xlim=(0, 34.5), ylim=(-.5, 1.82), yticks=(1, 0), yticklabels=LABELS)
    right.xaxis.set_major_locator(FixedLocator((0, 10, 20, 30)))
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.0f}" if value else "0"))
    right.set_xlabel("Adjusted recurrence increase (pp)", labelpad=9)
    clean_axes(right, "x")
    fig.text(.625, .211, f"{decision['joint_positive_subsamples']}/{decision['subsamples']} subsamples positive in both arms",
             fontsize=9.3, fontweight="bold")

    fig.add_artist(Line2D((.082, .943), (.156, .156), transform=fig.transFigure, linewidth=.65, color=RULE))
    baseline = mean(row[1] for history in levels.values() for row in history)
    fig.text(.083, .108, f"Faint marks show individual fits. Shuffled family correspondence averaged {baseline:.2%} recurrence.",
             fontsize=8.8, color=MUTED)
    if hotpot:
        arms = "   ·   ".join(f"{label} {hotpot[arm][0]:.1%} → {hotpot[arm][1]:.1%}"
                              for label, arm in zip(LABELS, ARMS, strict=True))
        fig.text(.083, .061, f"Separate HotpotQA development reference (138 questions)   ·   {arms}", fontsize=8.5, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    base = output.with_suffix("") if output.suffix in (".png", ".pdf") else output
    fig.savefig(base.with_suffix(".png"), metadata={"Software": "KAM research"})
    fig.savefig(base.with_suffix(".pdf"), metadata={"Creator": "KAM research", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--receipt", required=True, type=Path)
    cli.add_argument("--hotpot", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    render(args.output, read_twowiki(args.receipt), read_hotpot(args.hotpot) if args.hotpot else None)


if __name__ == "__main__":
    main()
