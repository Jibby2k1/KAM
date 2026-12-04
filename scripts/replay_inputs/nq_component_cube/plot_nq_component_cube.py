"""Plot the authenticated Natural Questions component cube at two scales."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter


SOURCE_SHA256 = "af81931913b9608933fcf6461198b04c756ada2fcb12485a631f742f0a25604b"
PROTOCOL_SHA256 = "062700ac1eae236e54129d79d77c6c26c15ece38a1f7db5d89ae549393dd56d3"
STUDY = "kam-nq-upstream-component-cube-development-result-v1"
FITS = ("731201", "731211", "731221")
MAIN = ("stock", "H", "X", "U")
ZOOM = ("X", "U", "X_minus_U")
COLORS = {"stock": "#536571", "H": "#275c89", "X": "#0a6a77", "U": "#a6532e", "X_minus_U": "#714884"}
INK, MUTED, GRID = "#183340", "#455c68", "#dce6eb"


def require(check, message):
    if not check:
        raise ValueError(message)


def close(left, right):
    return math.isclose(left, right, rel_tol=2e-13, abs_tol=2e-15)


def check_estimate(row, interval):
    point, limits = row["mean"], row[interval]
    require(len(limits) == 2 and set(row["by_fit"]) == set(FITS)
            and all(math.isfinite(x) for x in (point, *limits, *row["by_fit"].values()))
            and limits[0] <= point <= limits[1] and close(point, fmean(row["by_fit"].values())),
            "invalid endpoint or fit summary")
    return point, *limits


def read_receipt(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected == SOURCE_SHA256, "the frozen cube result SHA-256 differs")
    result = json.loads(raw)
    require(result["study"] == STUDY and result["protocol_sha256"] == PROTOCOL_SHA256
            and result["development_only"] is True and result["held_confirmation_run"] is False
            and result["native_replay_exact"] is True and result["physical_recombinations_finite"] is True
            and result["physical_eligibility_filter_used"] is False
            and result["arm"] == "top4-silu" and result["age"] == 256
            and result["native_cases_per_fit"] == 52 and result["score_cells"] == 52 * 3 * 8
            and result["source_geometry"]["articles"] == 52 and set(result["fit_receipts"]) == set(FITS)
            and result["units"]["mean"] == "nats_per_answer_token",
            "unexpected article, model, unit or replay scope")
    require(result["bootstrap"] == {"draws": 20_000, "generator": "PCG64", "seed": 901251, "unit": "whole_article"},
            "unexpected fixed article-bootstrap design")
    mean = result["measures"]["mean"]
    estimates = {"stock": mean["stock"], **mean["allocation"]}
    full = {key: check_estimate(estimates[key], "pointwise_ci95") for key in MAIN}
    require(close(sum(full[name][0] for name in MAIN[1:]), full["stock"][0])
            and all(close(a, b) for a, b in zip(full["stock"],
                                                check_estimate(result["focal_stock_gate"], "pointwise_ci95"), strict=True)),
            "the score allocations or stock anchor do not reproduce")
    require(all(close(sum(estimates[name]["by_fit"][fit] for name in MAIN[1:]), estimates["stock"]["by_fit"][fit])
                for fit in FITS), "an individual fit does not close its stock allocation")

    primary = result["primary"]
    radius = primary["simultaneous_radius"]
    require(primary["family"] == list(ZOOM) and set(primary["estimates"]) == set(ZOOM)
            and primary["method"] == "unstudentized_max_abs_centered_whole_article_bootstrap"
            and math.isfinite(radius) and radius > 0., "the simultaneous interval family differs")
    zoom = {key: check_estimate(primary["estimates"][key], "simultaneous_ci95") for key in ZOOM}
    require(all(close(point, estimates[key]["mean"]) and close(point - low, radius) and close(high - point, radius)
                for key, (point, low, high) in zoom.items())
            and close(zoom["X"][0] - zoom["U"][0], zoom["X_minus_U"][0]), "small-component estimates or bounds do not close")
    decision = result["decision"]
    threshold = decision["zero_equivalence_halfwidth"]
    require(threshold == .05 and decision["stock_gate_passed"] is True
            and decision["branch_decisions"] == {"X": "practically_equivalent_to_zero", "U": "practically_equivalent_to_zero"}
            and all(-threshold < zoom[name][1] <= zoom[name][2] < threshold for name in ("X", "U")),
            "the registered equivalence decision or threshold differs")
    return full, zoom, threshold


def signed(value, digits):
    return f"{value:+.{digits}f}".replace("-", "−")


def interval_axis(axis, rows, labels, x_bounds, ticks, title, interval_legend, text_offset, detail):
    axis.set_xlim(x_bounds)
    axis.set_ylim(len(rows) - .47, -.58)
    axis.set_yticks(range(len(rows)), labels=labels)
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(
        (lambda value, _: "0" if value == 0 else f"{value:.3f}".replace("-", "−")) if detail
        else (lambda value, _: f"{value:g}")))
    axis.grid(axis="x", linewidth=.7, color=GRID, zorder=0)
    axis.axvline(0., color="#899ea7", linewidth=1., zorder=2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, labelsize=8.6, pad=5, labelcolor=MUTED)
    axis.tick_params(axis="y", labelsize=9.1, labelcolor=INK, pad=9)
    axis.text(0., 1.21, title, transform=axis.transAxes, ha="left", va="bottom", fontsize=10.9, weight="bold")
    axis.text(0., 1.08, interval_legend, transform=axis.transAxes, ha="left", va="bottom", fontsize=8.35, color=MUTED)
    for y, (key, (point, lo, hi)) in enumerate(rows.items()):
        color = COLORS[key]
        axis.errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt="o", color=color,
                      markeredgewidth=1., markersize=5.8, capsize=3.4, elinewidth=1.5, linewidth=1.45, zorder=4)
        axis.text(hi + text_offset, y, signed(point, 5 if detail or key in ("X", "U") else 4),
                  va="center", ha="left", color=color, fontsize=8.55, weight="bold")


def draw(full, zoom, equivalence, output):
    title = "The stock response was allocated almost entirely to the host"
    style = {"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
             "pdf.fonttype": 42, "figure.facecolor": "white"}
    with plt.rc_context(style):
        figure, (overview, detail) = plt.subplots(1, 2, figsize=(8.85, 3.8), gridspec_kw={"width_ratios": (1.07, 1.)})
        figure.subplots_adjust(left=.193, right=.974, bottom=.287, top=.658, wspace=.60)
        figure.text(.039, .955, title, fontsize=14.7, weight="bold", va="top")
        figure.text(.039, .862, "Natural Questions, 52 development articles and three fixed top-four SiLU fits at update 256",
                    fontsize=9.25, color=MUTED, va="top")
        interval_axis(overview, full, ("Stock response", "Rest of host (H)", "Pre-add residual (X)", "Adapter write (U)"),
                      (-.12, 2.42), (0., .5, 1., 1.5, 2.), "A   Stock and allocation", "Pointwise 95% intervals", .052, False)
        interval_axis(detail, zoom, ("Pre-add residual (X)", "Adapter write (U)", "X − U"),
                      (-.00465, .0103), (-.004, 0., .004, .008), "B   Component zoom", "Simultaneous 95% intervals", .00032, True)
        figure.text(.61, .172, f"X and U equivalence limits of ±{equivalence:.2f} lie outside the zoom.",
                    fontsize=8.15, color=MUTED, ha="left")
        figure.text(.039, .178, "Effect in teacher-forced nats per answer token.",
                    fontsize=8.5, color=INK, ha="left")
        figure.text(.039, .076, "The intervention changes one residual row at the last question token after decoder block 16.",
                    fontsize=8.65, color=MUTED, ha="left")
        figure.savefig(output.with_suffix(".png"), dpi=300, metadata={
            "Title": title, "Description": f"Verified cube aggregate SHA-256: {SOURCE_SHA256}"})
        figure.savefig(output.with_suffix(".pdf"), metadata={
            "Title": title, "Subject": f"Verified cube aggregate SHA-256: {SOURCE_SHA256}", "CreationDate": None, "ModDate": None})
        plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("output_prefix", type=Path)
    args = parser.parse_args()
    draw(*read_receipt(args.receipt, args.sha256), args.output_prefix)
