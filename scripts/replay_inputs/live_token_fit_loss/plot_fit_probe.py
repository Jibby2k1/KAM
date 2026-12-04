"""Plot authenticated fixed-batch CE and KL at four saved adapter updates."""

from argparse import ArgumentParser
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from reduce_fit_probe import (
    AGES, ARMS, COMMON_PINS, DOMAINS, DRAW_COUNT, DRAW_SEED, ROLES, SEEDS, STUDY, TOLERANCE, pinned_json,
)


INK = "#152839"
MUTED = "#46586A"
GRID = "#DFE8ED"
ARM_STYLE = {
    ARMS[0]: dict(color="#215A87", linestyle="-", marker="o", markerfacecolor="#215A87", label="Top-four linear"),
    ARMS[1]: dict(color="#AD4B28", linestyle=(0, (4, 2)), marker="D", markerfacecolor="white", label="Top-four SiLU"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_summary(cell):
    require(set(cell) == {"all", "by_domain"} and set(cell["by_domain"]) == set(DOMAINS),
            "wrong aggregate summary or domain shape")
    for row in (cell["all"], *cell["by_domain"].values()):
        require(set(row) == {"ce", "kl"} and all(number(v) for v in row.values()), "invalid reported CE or KL")


def validate_match(match, trajectory):
    status = match["status"]
    require(status in {"verified", "checkpoint_grid_miss", "independent_role_miss", "no_common_interior_range"}
            and match["authorized"] is (status == "verified"), "invalid equal-fit decision")
    fields = {"status", "authorized", "choosing_role_common_observed_range"}
    endpoints = match["choosing_role_common_observed_range"]
    require(len(endpoints) == 2 and all(map(number, endpoints)), "invalid choosing-role CE range")
    lower, upper = endpoints
    require((lower >= upper) is (status == "no_common_interior_range"), "equal-fit decision differs from CE overlap")
    if status != "no_common_interior_range":
        fields |= {"target_midpoint_ce", "candidate_ages", "chosen_role_ce"}
        midpoint, ages, chosen = (match[key] for key in ("target_midpoint_ce", "candidate_ages", "chosen_role_ce"))
        require(number(midpoint) and midpoint == (lower + upper) / 2 and set(ages) == set(chosen) == set(ARMS)
                and all(type(age) is int and age in AGES for age in ages.values()), "wrong equal-fit age grid")
        choosing = trajectory["choose"]
        require(all(math.isclose(chosen[arm], choosing[arm][str(ages[arm])]["absolute"]["all"]["ce"],
                                 rel_tol=0, abs_tol=1e-10) for arm in ARMS),
                "reported choosing losses differ from the visible checkpoint records")
        within = all(lower <= value <= upper for value in chosen.values())
        close = abs(chosen[ARMS[0]] - chosen[ARMS[1]]) <= TOLERANCE
        require((within and close) is (status != "checkpoint_grid_miss"), "equal-fit decision differs from the age grid")
    if status in ("verified", "independent_role_miss"):
        fields |= {"verify_linear_minus_silu_ce", "verify_paired_batch_95", "unequal_exposure", "verify_role",
                   "verify_role_vs_untouched"}
        interval, delta = match["verify_paired_batch_95"], match["verify_linear_minus_silu_ce"]
        require(len(interval) == 2 and all(map(number, (*interval, delta))) and interval[0] <= interval[1]
                and (-TOLERANCE <= interval[0] and interval[1] <= TOLERANCE) is (status == "verified")
                and match["unequal_exposure"] is (ages[ARMS[0]] != ages[ARMS[1]]), "invalid verification interval or ages")
        verify = trajectory["verify"]
        for key, field in (("verify_role", "absolute"), ("verify_role_vs_untouched", "vs_untouched")):
            require(match[key] == {arm: verify[arm][str(ages[arm])][field] for arm in ARMS},
                    "verification ages and reported losses differ")
        values = [match["verify_role"][arm]["all"]["ce"] for arm in ARMS]
        require(math.isclose(values[0] - values[1], delta, rel_tol=0, abs_tol=1e-10),
                "verification contrast disagrees with the two loss means")
    require(set(match) == fields, "unexpected equal-fit receipt fields")


def read_receipt(path, stamp):
    result = pinned_json(path, stamp)
    fixed = {"study": STUDY, **COMMON_PINS, "new_held_answers_scored": False, "age_match_tolerance_nats": TOLERANCE,
             "bootstrap_draws": DRAW_COUNT, "bootstrap_seed": DRAW_SEED}
    require(set(result) == set(fixed) | {"fit_results", "fits", "layout_sha256", "canary", "native_precision"}
            and all(result[key] == value for key, value in fixed.items()), "wrong fixed training-probe aggregate")
    require(set(result["fit_results"]) == set(result["fits"]) == set(map(str, SEEDS)),
            "figure requires all three registered fits")
    for fit in result["fit_results"].values():
        require(set(fit) == {"trajectory", "late_minus_early", "equal_fit_match"}, "unexpected fit result fields")
        trajectory = fit["trajectory"]
        require(set(trajectory) == set(ROLES), "missing choosing or verification role")
        for role in ROLES:
            states = trajectory[role]
            require(set(states) == {"pretrained", *ARMS}, "each role needs the untouched model and both matched arms")
            validate_summary(states["pretrained"])
            require(states["pretrained"]["all"]["kl"] == 0, "untouched self KL must be zero")
            for arm in ARMS:
                require(set(states[arm]) == set(map(str, AGES)), "checkpoint axis requires exactly four registered ages")
                for age in AGES:
                    values = states[arm][str(age)]
                    require(set(values) == {"absolute", "vs_untouched"}, "wrong saved checkpoint summary shape")
                    for summary in values.values():
                        validate_summary(summary)
                    require(values["absolute"]["all"]["kl"] == values["vs_untouched"]["all"]["kl"],
                            "forward KL must use the untouched teacher")
        validate_match(fit["equal_fit_match"], trajectory)
    return result["fit_results"]


def traces(fit):
    verify = fit["trajectory"]["verify"]
    out = {}
    for arm in ARMS:
        scores = [verify[arm][str(age)]["absolute"]["all"] for age in AGES]
        out[arm] = ([row["ce"] - scores[0]["ce"] for row in scores], [row["kl"] for row in scores])
    return out


def match_annotation(match):
    status = match["status"]
    if status == "no_common_interior_range":
        return "No shared CE range", "No candidate checkpoint pair", None
    candidate = match["candidate_ages"]
    ages = f"Linear {candidate[ARMS[0]]}  ·  SiLU {candidate[ARMS[1]]}"
    if status == "checkpoint_grid_miss":
        return "Saved ages missed the match", ages, "Choosing batches failed the match rule"
    delta, lower, upper = (1000 * value for value in (match["verify_linear_minus_silu_ce"],
                                                       *match["verify_paired_batch_95"]))
    estimate = f"ΔCE {delta:+.3f}  [{lower:+.3f}, {upper:+.3f}]".replace("-", "−")
    if status == "independent_role_miss":
        return "Verification missed the match", ages, estimate
    detail = "different updates" if match["unequal_exposure"] else "same update"
    return f"Verified · {detail}", ages, estimate


def limits(data, panel):
    values = [0., *(value for parts in data.values() for arm in ARMS for value in parts[arm][panel])]
    low, high = min(values), max(values)
    margin = max((high - low) * .16, .0002)
    return low - margin, high + margin


def configure(ax, limits_for_panel, bottom):
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=9, pad=6, colors=MUTED, labelbottom=bottom)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.axhline(0, color=MUTED, linewidth=.8, alpha=.85, zorder=1)
    ax.set_axisbelow(True)
    ax.set(xlim=(50, 270), ylim=limits_for_panel, xticks=AGES)
    if bottom:
        ax.set_xlabel("Training update", color=MUTED, fontsize=9.5, labelpad=5)


def render(fits, output, stamp):
    results = {seed: traces(fits[str(seed)]) for seed in SEEDS}
    extents = [limits(results, panel) for panel in range(2)]
    output_name = (output.with_suffix(".png"), output.with_suffix(".pdf"))
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 2, figsize=(11.5, 8.0), facecolor="white")
        fig.subplots_adjust(left=.154, right=.96, top=.767, bottom=.264, hspace=.33, wspace=.23)
        fig.text(.059, .946, "What changes across four saved updates?", color=INK, fontsize=22, fontweight="bold")
        fig.text(.060, .898, "Fixed verification batches seen during training · Llama 3 8B · three paired seeds",
                 color=MUTED, fontsize=11)
        legend = [Line2D([], [], markersize=5.5, linewidth=1.8, **ARM_STYLE[arm]) for arm in ARMS]
        fig.legend(handles=legend, ncols=2, loc="upper right", bbox_to_anchor=(.977, .882), frameon=False,
                   labelcolor=INK, fontsize=10, handletextpad=.55)
        x_left, x_right = (axes[0, j].get_position().x0 for j in range(2))
        fig.text(x_left, .823, "Change in cross-entropy", color=INK, fontsize=13.5, fontweight="bold")
        fig.text(x_right, .823, "Forward KL from untouched Llama", color=INK, fontsize=13.5, fontweight="bold")
        fig.text(x_left, .795, "Relative to update 64 (nats per token)", color=MUTED, fontsize=9.4)
        fig.text(x_right, .795, "Nats per position, sampled every fourth token", color=MUTED, fontsize=9.4)
        for i, seed in enumerate(SEEDS):
            for column, ax in enumerate(axes[i]):
                configure(ax, extents[column], i == len(SEEDS) - 1)
                for arm in ARMS:
                    ax.plot(AGES, results[seed][arm][column], linewidth=1.65, markersize=5.3,
                            markeredgewidth=1.2, zorder=3, **ARM_STYLE[arm])
            bbox = axes[i, 0].get_position()
            fig.text(.043, (bbox.y0 + bbox.y1) * .5, f"Seed\n{seed}", color=INK,
                     fontsize=9.1, fontweight="bold", linespacing=1.32, va="center")
        fig.add_artist(Line2D((.059, .960), (.207, .207), transform=fig.transFigure, color=GRID, linewidth=1))
        fig.text(.059, .179, "Equal-fit checkpoint check", color=INK, fontsize=12.4, fontweight="bold")
        fig.text(.059, .152, "Verified when the paired 95% interval lies within ±10 milli-nats per token on separate batches.",
                 color=MUTED, fontsize=9.35)
        for x, seed in zip((.059, .359, .66), SEEDS, strict=True):
            status, age_text, effect = match_annotation(fits[str(seed)]["equal_fit_match"])
            fig.text(x, .119, f"{seed}  ·  {status}", color=INK, fontsize=9.25, fontweight="bold")
            fig.text(x, .095, age_text, color=MUTED, fontsize=9.1)
            if effect is not None:
                fig.text(x, .073, effect, color=MUTED, fontsize=9.05)
        fig.text(.059, .033, "ΔCE is linear minus SiLU, in milli-nats per token. Lines connect only the four observed updates.",
                 color=MUTED, fontsize=8.6)
        provenance = f"Registered reducer receipt SHA-256 {stamp}"
        fig.savefig(output_name[0], dpi=230, metadata={"Software": "KAM scientific figures", "Description": provenance})
        fig.savefig(output_name[1], metadata={"Creator": "KAM scientific figures", "Subject": provenance,
                                              "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="output file stem for PNG and PDF")
    args = parser.parse_args()
    render(read_receipt(args.receipt, args.receipt_sha256), args.output, args.receipt_sha256)


if __name__ == "__main__":
    main()
