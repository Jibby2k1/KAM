"""Plot the authenticated donor-only geometry prediction grade."""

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
from matplotlib.ticker import MaxNLocator, PercentFormatter


PROTOCOL = "8202933d7b2d31e6f2e4e9409d1459cdce2147f8fa43ac08185538d796fe1f4c"
METHODS = ("identity", "full", "chord_quarter", "polar_quarter", "scrambled_matched")
PRIMARY = ("chord_quarter", "polar_quarter")
ARMS = ("top4-linear", "top4-silu")
FITS = (731201, 731211, 731221)
LABELS = {
    "full": "Full orthogonal map",
    "chord_quarter": "Quarter straight chord",
    "polar_quarter": "Quarter orthogonal move",
    "scrambled_matched": "Shuffled, dose-matched",
}
INK, MID, GRID = "#183044", "#486073", "#DCE5EC"
PRIMARY_COLOR, CONTROL_COLOR = "#176088", "#686378"
TITLE = "Can donor-only motion predict 2Wiki?"


def require(test, message):
    if not test:
        raise ValueError(message)


def _is_number(value):
    return type(value) in (float, int) and isfinite(value)


def _gain_matches_rms(rms, gain, base):
    if gain is None:
        return rms is None or base in (None, 0)
    return (_is_number(gain) and _is_number(rms) and rms >= 0 and _is_number(base) and base > 0
            and isclose(1 - (rms / base) ** 2, gain, rel_tol=0, abs_tol=5e-13))


def prepare_grade(record):
    require(record["study"] == "kam-profile-donor-forecast-v1" and record["protocol_sha256"] == PROTOCOL
            and record["geometry_only"] is True and record["model_inference_run"] is False
            and record["model_answer_arrays_opened"] is False and record["target_families"] == 148
            and record["coordinate_count"] == 32 and record["recipient_bootstrap_fold_sizes"] == [74, 74]
            and record["required_fit_arm_cells"] == 6 and record["paired_whole_family_draws"] == 20_000
            and record["paired_whole_family_pcg64_seed"] == 903627 and record["practical_gain_fraction"] == .01
            and record["forecast_job"] != record["grade_job"] and tuple(record["primary_methods"]) == PRIMARY,
            "fixed grade scope or prospect differs")
    for name in ("stage_manifest_sha256", "forecast_lock_sha256", "predictions_sha256", "recipient_alignment_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", record[name]), "grade commitment malformed")
    technical = record["technical"]
    require(tuple(technical["methods"]) == METHODS and technical["alpha"] == .25
            and technical["scramble_seed"] == 903641
            and technical["recipient_late_loaded_at_forecast_issue"] is False,
            "forecast issue contract differs")
    counts = record["forecast_complete_fit_arm_cells"]
    pooled = record["pooled_identity_sse_reduction_fraction"]
    rms = record["pooled_held_rms_auc"]
    require(set(counts) == set(pooled) == set(rms) == set(METHODS), "incomplete method inventory")
    base = rms["identity"]
    interval = record["simultaneous_primary_and_pointwise_secondary_intervals"]
    require(set(interval) <= set(METHODS[1:]), "an unregistered interval was provided")
    if set(PRIMARY) <= interval.keys():
        left_width, right_width = (interval[key][1] - interval[key][0] for key in PRIMARY)
        require(isclose(left_width, right_width, abs_tol=1e-13, rel_tol=0)
                and all(isclose(sum(interval[key]) / 2, pooled[key], abs_tol=1e-13, rel_tol=0)
                        for key in PRIMARY), "primary intervals do not replay as common centered bands")
    by_seed = record["fixed_fit_pooled_gains"]
    require(set(by_seed) == {str(seed) for seed in FITS}, "one of the fixed recipient fits is missing")
    count_replay = dict.fromkeys(METHODS, 0)
    losses = {method: [] for method in METHODS}
    expected_cells = [(seed, arm) for seed in FITS for arm in ARMS]
    for expected, observed, provenance in zip(expected_cells, record["held_fit_arms"], technical["cells"], strict=True):
        require(expected == (observed["recipient_seed"], observed["arm"])
                == (provenance["recipient_seed"], provenance["arm"])
                and provenance["donor_seeds"] == [seed for seed in FITS if seed != expected[0]],
                "omitted-fit lineage does not match the plotted roster")
        for method in METHODS:
            value = observed["held_rms_auc"][method]
            complete = provenance["method_status"][method] == "issued"
            require((complete and _is_number(value)) or (not complete and value is None),
                    "forecast admission and measured cell RMS disagree")
            require(_gain_matches_rms(value, observed["identity_sse_reduction_fraction"][method],
                                      observed["held_rms_auc"]["identity"]), "cell SSE gain does not match its RMS")
            count_replay[method] += complete
            losses[method].append(value ** 2 if complete else None)
    require(counts == count_replay, "reported complete-method denominator differs")
    rows = {}
    for method in METHODS:
        require((type(counts[method]) is int and 0 <= counts[method] <= 6)
                and (_is_number(rms[method]) if counts[method] == 6 else rms[method] is None)
                and _gain_matches_rms(rms[method], pooled[method], base)
                and (counts[method] != 6 or isclose(rms[method] ** 2, mean(losses[method]), abs_tol=1e-15, rel_tol=0)),
                "pooled SSE gain or denominator does not match the sealed roster")
        if method == "identity":
            continue
        bounds = interval.get(method)
        if bounds is not None:
            require(isinstance(bounds, list) and len(bounds) == 2 and all(map(_is_number, bounds))
                    and bounds[0] <= bounds[1] and pooled[method] is not None, "invalid paired interval")
        fit_values = [by_seed[str(seed)][method] for seed in FITS]
        require(all(value is None or _is_number(value) for value in fit_values), "invalid fixed fit gains")
        primary = method in PRIMARY
        passed = None
        if primary:
            expected_positive = sum(value is not None and value > 0 for value in fit_values)
            passed = (pooled[method] is not None and pooled[method] >= .01 and bounds is not None
                      and bounds[0] > 0 and expected_positive == 3)
            require(record["decision_by_method"][method] == {
                "positive_held_fit_means": expected_positive, "passed": passed,
            }, "registered geometry gate does not reproduce")
        rows[method] = {"estimate": pooled[method], "interval": bounds, "count": counts[method],
                        "primary": primary, "passed": passed}
    require(record["joint_decision_passed"] is all(rows[method]["passed"] for method in PRIMARY),
            "joint screen disposition differs")
    return {"rows": rows, "identity_rms_auc": base}


def read_grade(path, digest):
    raw = path.read_bytes()
    require(re.fullmatch("[a-f0-9]{64}", digest) and sha256(raw).hexdigest() == digest,
            "grade digest does not match the independently supplied safe receipt SHA-256")
    return prepare_grade(json.loads(raw))


def figure_for(data):
    fig, ax = plt.subplots(figsize=(7.6, 5.35))
    fig.subplots_adjust(left=.33, right=.96, top=.68, bottom=.24)
    fig.text(.07, .95, TITLE, color=INK, fontsize=20.5, weight="bold", va="top")
    fig.text(.07, .881, "HotpotQA donors  →  2Wiki recipients  ·  Updates 192 → 256",
             color=MID, fontsize=10.5, va="top")

    values = [0., .01]
    for row in data["rows"].values():
        if row["estimate"] is not None:
            values.append(row["estimate"])
        if row["interval"] is not None:
            values.extend(row["interval"])
    lower, upper = min(values), max(values)
    spread = max(upper - lower, .018)
    ax.set_xlim(min(lower - .13 * spread, -.002), upper + .14 * spread)
    ax.set_ylim(3.62, -.69)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(0, color="#718695", linewidth=1.0, zorder=1)
    ax.axvline(.01, color="#5D8591", linewidth=1., linestyle="--", zorder=1)
    transform = ax.get_xaxis_transform()
    ax.text(.01, 1.04, "+1% screen", transform=transform, fontsize=8.6, va="bottom",
            ha="right" if .01 > .6 * (upper + .14 * spread) else "left", color=MID)
    for index, (method, row) in enumerate(data["rows"].items()):
        point, bounds = row["estimate"], row["interval"]
        primary = row["primary"]
        shade = PRIMARY_COLOR if primary else CONTROL_COLOR
        if point is None:
            ax.text(.04, index, f"Unresolved ({row['count']}/6 cells)", transform=ax.get_yaxis_transform(),
                    va="center", color=MID, fontsize=9, style="italic")
            continue
        if bounds is not None:
            ax.hlines(index, *bounds, color=shade, linewidth=2 if primary else 1.55,
                      linestyle="solid" if primary else (0, (3, 1.6)))
            ax.vlines(bounds, index - .065, index + .065, color=shade, linewidth=1.2)
        ax.plot(point, index, color=shade, marker="o" if primary else "D",
                markerfacecolor=shade if primary else "white", markersize=7., linestyle="none", zorder=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    precision = 0 if spread > .20 else 1
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=precision))
    ax.set_yticks(range(4), list(LABELS.values()))
    ax.tick_params(axis="both", length=0, pad=7, labelsize=9.1, colors=MID)
    ax.set_xlabel("Held squared error removed vs. donor identity", color=MID, fontsize=10., labelpad=8)

    labels = [Line2D([], [], color=PRIMARY_COLOR, marker="o", linestyle="solid", linewidth=1.9,
                     label="Primary · simultaneous 95%"),
              Line2D([], [], color=CONTROL_COLOR, marker="D", markerfacecolor="white", linestyle="--",
                     linewidth=1.45, label="Descriptive · pointwise 95%")]
    fig.legend(handles=labels, ncol=2, fontsize=8.7, frameon=False, labelcolor=MID,
               loc="lower left", bbox_to_anchor=(.07, .766), handlelength=1.65, columnspacing=1.25,
               borderaxespad=0)
    fig.add_artist(Line2D([.07, .96], [.12, .12], color=GRID, linewidth=.9, transform=fig.transFigure))
    fig.text(.07, .092, "148 unlinked families, three omitted fits, two query maps. Resample families within fixed folds.",
             color=MID, fontsize=8.25, va="center")
    base = data["identity_rms_auc"]
    status = sum(data["rows"][method]["passed"] for method in PRIMARY)
    baseline = f"Donor identity RMS: {base:.5f} AUC per coordinate." if base is not None else "Identity RMS unresolved."
    fig.text(.07, .055, f"{baseline}  {status}/2 quarter moves passed the geometry screen.",
             color=MID, fontsize=8.25, va="center")
    return fig


def render(data, digest, output):
    provenance = f"Verified aggregate SHA-256 {digest}"
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                                "figure.facecolor": "white", "savefig.facecolor": "white"}):
        fig = figure_for(data)
        fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Title": TITLE, "Description": provenance})
        fig.savefig(output.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                                                          "CreationDate": None, "ModDate": None,
                                                          "Creator": "KAM research figures"})
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True, help="PNG and vector PDF output stem")
    args = parser.parse_args()
    render(read_grade(args.input, args.sha256), args.sha256, args.output)


if __name__ == "__main__":
    main()
