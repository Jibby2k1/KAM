"""Render the focal Natural Questions crossed source-state aggregate."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


PROSPECT = "a90fc36bef51b5dccfc6394166e95cd0a56637ff4f7671357b8f91addf31f1aa"
PRIOR_PROTOCOL = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
FITS = (731201, 731211, 731221)
BANDS = ("2k-4k", "4k-8k")
STATE = "top4-silu:256"
EFFECTS = ("residual:witness", "residual:specificity", "adapter:witness", "adapter:specificity",
           "adapter_minus_residual:specificity")
COMPONENTS = {"residual": ("X", "x_donor_rms_row_l2", "#176088"),
              "adapter": ("U", "cast_u_donor_rms_row_l2", "#AD591C")}
INK, MID, GRID = "#183044", "#486073", "#DCE5EC"
TITLE = "Which source state carries the witness?"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    return isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def strengths(item):
    require(set(item["by_fit"]) == {str(seed) for seed in FITS} and set(item["by_width"]) == set(BANDS)
            and all(isfinite(value) for value in [item["mean"], *item["by_fit"].values(), *item["by_width"].values()])
            and close(item["mean"], mean(item["by_fit"].values()))
            and close(item["mean"], mean(item["by_width"].values())), "fixed fit and balanced width means differ")
    return [item["mean"], *(item["by_fit"][str(seed)] for seed in FITS),
            *(item["by_width"][band] for band in BANDS)]


def check_sum(first, second, total, sign=1):
    require(all(close(a + sign * b, c) for a, b, c in zip(strengths(first), strengths(second), strengths(total), strict=True)),
            "source allocation or specificity does not close on fixed means")


def geometry_dose(result):
    physics = result["physical_geometry"]
    require(physics["unit"] == "descriptive_article_fit_cell" and set(physics["states"]) == {STATE},
            "native source-dose definition differs")
    bank = physics["states"][STATE]
    doses = {}
    for group in ("W", "C"):
        doses[group] = {}
        for component, (_, field, _) in COMPONENTS.items():
            summary = bank[group]["bank"][field]
            minimum, median, p95, maximum = summary["min_median_p95_max"]
            require(summary["article_fit_cells"] == 288 and summary["undefined_cells"] == 0
                    and 0 <= summary["zero_cells"] <= 288 and 0 <= minimum <= median <= p95 <= maximum
                    and all(map(isfinite, (minimum, median, p95, maximum, summary["mean"])))
                    and minimum - 1e-12 <= summary["mean"] <= maximum + 1e-12
                    and (minimum == 0) == (summary["zero_cells"] > 0),
                    "native dose quantiles or denominator differ")
            doses[group][component] = (minimum, median, p95, maximum)
    return doses


def grade_decisions(analysis, estimates):
    decisions = analysis["decision"]["component_decisions"]
    require(set(decisions) == set(COMPONENTS), "expected the focal two-component decision")
    support = {}
    for component in COMPONENTS:
        w, d = (estimates[f"{component}:{kind}"] for kind in ("witness", "specificity"))
        support[component] = w["mean"] >= .10 and all(
            item["simultaneous_ci95"][0] > 0 and all(v > 0 for v in strengths(item)[1:]) for item in (w, d))
        require(decisions[component] == {
            "material_specific_transport": support[component],
            "witness_equivalent_to_zero": -.05 < w["simultaneous_ci95"][0] <= w["simultaneous_ci95"][1] < .05,
            "specificity_equivalent_to_zero": -.05 < d["simultaneous_ci95"][0] <= d["simultaneous_ci95"][1] < .05,
        }, "focal component decision does not reproduce")
    lower, upper = estimates[EFFECTS[-1]]["simultaneous_ci95"]
    expected = {"adapter_dominant": support["adapter"] and lower > .05,
                "residual_dominant": support["residual"] and upper < -.05,
                "specificity_difference_equivalent_to_zero": -.05 < lower <= upper < .05}
    require(analysis["decision"]["relative_specificity"] == expected, "dominance or equivalence decision differs")
    return support, expected


def admit(result):
    require(result["study"] == "kam-nq-source-bank-component-confirmation-result-v1"
            and result["component_prospect_sha256"] == PROSPECT
            and result["fresh_predecessor_protocol_sha256"] == PRIOR_PROTOCOL
            and result["branch"] == "focal", "expected the registered focal source-component aggregate")
    selection = result["selection"]
    require(selection["branch"] == "focal" and selection["articles"] == 96
            and selection["articles_by_width"] == dict.fromkeys(BANDS, 48)
            and tuple(selection["fit_seeds"]) == FITS and selection["arm_ages"] == [["top4-silu", 256]]
            and selection["all_selected_confirmation_article_state_pairs"] == 288
            and selection["source_role_scope"] == "provisional_known_overlap_only"
            and selection["engineering_articles"] == 16, "component role changed")
    flags = result["custody"]
    require(flags == {"complete_state_seals_before_component_decode": True, "same_order_as_signed_prior_and_source": True,
                      "archived_stock_endpoints_and_whole_bank_geometry_replayed": True, "geometry_filter_used": False,
                      "per_article_values_exported": False, "reuses_archived_full_span_confirmation_role": True,
                      "independent_component_replication": False}, "aggregate custody differs")
    require(set(result["confirmation_states"]) == {f"{fit}-top4-silu-256" for fit in FITS},
            "three authenticated focal state receipts are required")
    data = result["analysis"]
    require(data["study"] == "kam-nq-source-component-whole-article-statistics-v1"
            and data["branch"] == "focal" and data["states"] == [["top4-silu", 256]]
            and data["source_families"] == 96 and data["band_counts"] == dict.fromkeys(BANDS, 48)
            and tuple(data["fit_seeds"]) == FITS and data["units"] == "teacher_forced_nats_per_answer_token"
            and data["draws"] == 20_000 and data["bootstrap_seed"] == 901279, "analysis roster differs")
    primary = data["primary"]
    estimates = primary["estimates"]
    require(tuple(primary["family"]) == EFFECTS and set(estimates) == set(EFFECTS)
            and primary["method"] == "max_abs_centered_paired_width_stratified_article_bootstrap"
            and isfinite(primary["radius"]) and primary["radius"] >= 0, "registered simultaneous family differs")
    for row in estimates.values():
        center = strengths(row)[0]
        lower, upper = row["simultaneous_ci95"]
        require(close(lower, center - primary["radius"]) and close(upper, center + primary["radius"]),
                "plotted simultaneous endpoints differ from common radius")

    state = data["all_states"][STATE]
    mirrors = result["endpoint_mirrors"][STATE]
    for component in COMPONENTS:
        for lane, full in (("witness", "W_transport"), ("specificity", "specificity")):
            row = estimates[f"{component}:{lane}"]
            require(strengths(row) == strengths(state[component][full]), "description and primary points differ")
        check_sum(state[component]["W_transport"], state[component]["C_transport"],
                  estimates[f"{component}:specificity"], -1)
    check_sum(estimates["adapter:specificity"], estimates["residual:specificity"], estimates[EFFECTS[-1]], -1)
    for group in ("W", "C", "union"):
        check_sum(state["residual"][f"{group}_transport"], state["adapter"][f"{group}_transport"],
                  mirrors[group]["signed_transport"])
        check_sum(mirrors[group]["signed_transport"], mirrors[group]["host_neutral_drift"], mirrors[group]["acquisition"])
        check_sum(mirrors[group]["signed_transport"], mirrors[group]["host_neutral_drift"], mirrors[group]["loss"], -1)

    support, relative = grade_decisions(data, estimates)
    return {"estimates": estimates, "doses": geometry_dose(result), "supported": support, "relative": relative}


def read_safe(path, digest):
    raw = path.read_bytes()
    require(re.fullmatch(r"[a-f0-9]{64}", digest) and sha256(raw).hexdigest() == digest,
            "safe aggregate digest differs from independent SHA-256")
    return admit(json.loads(raw))


def axis_style(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=6, labelsize=9.3, colors=MID)


def _main_panel(ax, estimates):
    rows = ((0., "residual:witness", "X  ·  witness", COMPONENTS["residual"][2]),
            (1., "adapter:witness", "U  ·  witness", COMPONENTS["adapter"][2]),
            (2.13, "residual:specificity", "X  ·  witness − editorial", COMPONENTS["residual"][2]),
            (3.13, "adapter:specificity", "U  ·  witness − editorial", COMPONENTS["adapter"][2]),
            (4.26, EFFECTS[-1], "U − X  ·  specificity", INK))
    endpoints = [0., .10, -.05]
    for y, name, _, shade in rows:
        row = estimates[name]
        low, high = row["simultaneous_ci95"]
        point = row["mean"]
        fit = [row["by_fit"][str(seed)] for seed in FITS]
        endpoints.extend((low, high, *fit))
        ax.hlines(y - .085, low, high, linewidth=1.8, color=shade, zorder=3)
        ax.vlines((low, high), y - .145, y - .025, linewidth=1.1, color=shade, zorder=3)
        ax.plot(point, y - .085, "o", color=shade, markersize=6, zorder=4)
        for index, value in enumerate(fit):
            ax.plot(value, y + .11 + .115 * index, ".", color=shade, alpha=.7, markersize=4.9, zorder=4)
        if name.endswith(":witness"):
            ax.vlines(.10, y - .32, y + .38, color="#6D9E9C", linewidth=.95, linestyles="--", zorder=2)
    lower, upper = min(endpoints), max(endpoints)
    pad = max(.055, (upper - lower) * .075)
    ax.set_xlim(lower - pad, upper + pad)
    ax.set_ylim(4.87, -.58)
    ax.axvline(0., color="#728797", linewidth=1.0)
    ax.axhline(1.63, color=GRID, linewidth=.75)
    ax.axhline(3.76, color=GRID, linewidth=.75)
    ax.set_yticks([row[0] for row in rows], [row[2] for row in rows])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel("Allocated change in gold log likelihood (nats per answer token)", color=MID, fontsize=9.6, labelpad=8)


def _dose_panel(ax, doses):
    all_doses = [values for group in doses.values() for values in group.values()]
    smallest = min(row[0] for row in all_doses)
    peak = max(row[2] for row in all_doses)
    log_scale = smallest > 0 and peak / smallest > 8.
    if log_scale:
        ax.set_xscale("log")
        ax.set_xlim(smallest * .72, peak * 1.35)
    else:
        ax.set_xlim(0, max(peak * 1.16, 1e-6))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for y, group in enumerate(("W", "C")):
        for component, (_, _, color) in COMPONENTS.items():
            minimum, median, p95, _ = doses[group][component]
            offset = -.13 if component == "residual" else .13
            marker = "o" if component == "residual" else "D"
            ax.hlines(y + offset, minimum, p95, color=color, linewidth=1.45, alpha=.8)
            ax.plot(median, y + offset, marker=marker, color=color, markersize=6,
                    markerfacecolor=color if marker == "o" else "white", linestyle="none")
    ax.set_ylim(1.49, -.49)
    ax.set_yticks((0., 1.), ("Witness", "Editorial control"))
    label = "Activation displacement per source row (RMS L2)"
    ax.set_xlabel(label + (" · log scale" if log_scale else ""), color=MID, fontsize=9.6, labelpad=8)


def make_figure(data):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.65, 8.2), gridspec_kw={"height_ratios": (1.7, .75)})
    fig.subplots_adjust(left=.29, right=.955, top=.798, bottom=.155, hspace=.65)
    fig.text(.065, .97, TITLE, color=INK, fontsize=20.0, weight="bold", va="top")
    fig.text(.065, .925, "Natural Questions  ·  SiLU at update 256  ·  Post-block 16",
             color=MID, fontsize=10.6, va="top")
    fig.text(.065, .885, "X is the pre-add residual. U is the local adapter write.",
             color=MID, fontsize=9.7, va="top")
    ax1.set_title("A   Witness transport and specificity", loc="left", pad=25, color=INK, fontsize=11.6, weight="bold")
    ax1.text(0, 1.015, "Dots below each interval are the three fixed fits.",
             transform=ax1.transAxes, color=MID, fontsize=8.5, va="bottom")
    ax2.set_title("B   Native movement size", loc="left", pad=24, color=INK, fontsize=11.6, weight="bold")
    ax2.text(0, 1.02, "Median and range from minimum to 95th percentile.",
             transform=ax2.transAxes, color=MID, fontsize=8.5, va="bottom")
    for ax in (ax1, ax2):
        axis_style(ax)
    _main_panel(ax1, data["estimates"])
    _dose_panel(ax2, data["doses"])
    dose_keys = [Line2D([], [], color=color, marker="o" if short == "X" else "D", markersize=5.5,
                         markerfacecolor=color if short == "X" else "white", label=short, linewidth=1.35)
                 for short, _, color in COMPONENTS.values()]
    ax2.legend(handles=dose_keys, loc="lower right", bbox_to_anchor=(1., 1.04), borderaxespad=0,
               fontsize=8.9, frameon=False, labelcolor=MID, ncol=2, handlelength=1.2, columnspacing=.75)

    support = data["supported"]
    count = sum(support.values())
    summary = (f"{count}/2 components pass the witness and specificity gates. "
               + ("U is directionally dominant." if data["relative"]["adapter_dominant"] else
                  "X is directionally dominant." if data["relative"]["residual_dominant"] else
                  "The specificity difference is equivalent within ±0.05." if data["relative"]["specificity_difference_equivalent_to_zero"] else
                  "Directional dominance remains unresolved."))
    adapter_bands = [data["estimates"][f"adapter:{kind}"]["simultaneous_ci95"] for kind in ("witness", "specificity")]
    if data["relative"]["residual_dominant"] and not support["adapter"] and any(
            not (-.05 < limits[0] <= limits[1] < .05) for limits in adapter_bands):
        summary = "X clears both gates and dominates specificity. U equivalence remains unresolved."
    fig.add_artist(Line2D([.065, .955], [.087, .087], color=GRID, linewidth=.85, transform=fig.transFigure))
    fig.text(.065, .074, "96 reused articles, three fixed fits, simultaneous 95% intervals. Witness gate: +0.10.",
             fontsize=8.1, color=MID, va="center")
    fig.text(.065, .052, summary, fontsize=8.1, color=MID, va="center")
    fig.text(.065, .030, "The splice uses native movement sizes. The pre-add residual can include earlier adapter writes.",
             fontsize=8.1, color=MID, va="center")
    fig.text(.065, .012, "This focal decomposition concerns teacher-forced likelihood on the existing confirmation role.",
             fontsize=8.1, color=MID, va="center")
    return fig


def render(data, digest, out):
    provenance = f"Verified aggregate SHA-256 {digest}"
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                                "figure.facecolor": "white", "savefig.facecolor": "white"}):
        figure = make_figure(data)
        figure.savefig(out.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        figure.savefig(out.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                                                          "CreationDate": None, "ModDate": None,
                                                          "Creator": "KAM research figures"})
        plt.close(figure)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    render(read_safe(args.input, args.sha256), args.sha256, args.output)


if __name__ == "__main__":
    main()
