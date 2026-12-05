"""Plot the accepted finite BF16 NQ weight-dose grade and descriptive KL."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


SOURCE = "6389f12c7902534d5826d89a4fa4d76076ca8fc38fbee33ceb296c830bcd8cb0"
PROTOCOL = "b04df2ac382c821f3125f710300049425ceb947e32c59da9a339dac36a4f767f"
ROUTES = ("top4-odd", "top4-silu")
ROUTE_LABELS = ("Top-4 odd", "Top-4 SiLU")
DIRECTIONS = ("Full", "Protected", "Sham")
INK, DIM, GRID = "#1e2a3a", "#536479", "#e4ebef"
ODD, SILU, GATE = "#146a79", "#a24c34", "#873963"
ROUTE_COLORS, ROUTE_MARKERS = (ODD, SILU), ("o", "D")
METRICS = ("protected_evidence_present_gain", "protected_minus_sham_evidence_present_gain",
           "sham_minus_protected_removed_disturbance", "protected_minus_sham_removal_sensitivity")
NI_LIMIT = -.01


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite_shape(value, dims):
    if not dims:
        return type(value) in (float, int) and isfinite(value)
    return type(value) is list and len(value) == dims[0] and all(finite_shape(item, dims[1:]) for item in value)


def interval(row, expected, half):
    center = row["mean"]
    lo, hi = row["simultaneous_paired_ci95"]
    require(all(isfinite(x) for x in (lo, hi, center)) and lo <= center <= hi
            and isclose(center, expected, abs_tol=1e-12, rel_tol=0.)
            and isclose(center-lo, half, abs_tol=1e-12, rel_tol=0.)
            and isclose(hi-center, half, abs_tol=1e-12, rel_tol=0.), "inconsistent frozen simultaneous interval")
    return center, lo, hi


def load(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SOURCE, "expected the authenticated finite-dose safe aggregate")
    result = json.loads(raw)
    require(result["study"] == "kam-nq-nuisance-weight-dose-owner-grade-v1" and result["job_id"] == "54279568"
            and result["evaluation_protocol_sha256"] == PROTOCOL and result["all_six_tapes_authenticated_before_owner_orientation"] is True
            and result["untouched_nll_scalar_words_match_all_six"] is True
            and result["independent_holdout_opened"] is result["individual_records_exported"] is False,
            "safe grade custody or registered study changed")
    data = result["analysis"]
    require(data["study"] == "kam-nq-evidence-specific-finite-evaluation-v1" and data["routes"] == list(ROUTES)
            and data["directions"] == ["full", "protected", "sham"] and data["signs"] == ["plus", "minus"]
            and data["input_views"] == ["I", "S", "R"] and data["archived_seeds"] == [731201, 731211, 731221]
            and data["articles_by_width"] == {"2k-4k": 12, "4k-8k": 12}
            and data["bootstrap"]["draws"] == 20000 and data["bootstrap"]["seed"] == 914071
            and data["bootstrap"]["simultaneous_interval"] == "max_absolute_centered_error_over_all_nine_effects",
            "registered fixed pairs, width strata, or bootstrap changed")
    present, disturbance, sensitivity, kl = (data[key] for key in ("evidence_present_gain_route_direction",
        "removed_disturbance_route_direction", "removal_sensitivity_route_direction", "native_removed_kl_route_direction_sign"))
    require(all(finite_shape(value, dims) for value, dims in ((present, (2, 3)), (disturbance, (2, 3)),
                    (sensitivity, (2, 3)), (kl, (2, 3, 2))))
            and min(value for rows in disturbance for value in rows) >= 0.
            and min(value for rows in kl for pair in rows for value in pair) >= 0., "invalid descriptive measures")
    require(all(disturbance[i][1] < disturbance[i][2] and all(kl[i][1][j] > kl[i][2][j] for j in range(2))
                for i in range(2)), "the descriptive gold-token and KL ordering changed")
    family = data["paired_primary_effects"]
    require(set(family) == {f"{route}.{term}" for route in ROUTES for term in METRICS} | {"silu_minus_odd.interaction_removal_sensitivity"},
            "wrong nine-effect interval roster")
    half = data["bootstrap"]["simultaneous_half_width"]
    require(type(half) is float and isfinite(half) and half > 0., "invalid simultaneous error radius")
    primary = []
    for i, route in enumerate(ROUTES):
        points = (present[i][1], present[i][1]-present[i][2], disturbance[i][2]-disturbance[i][1], sensitivity[i][1]-sensitivity[i][2])
        primary.append([interval(family[f"{route}.{term}"], point, half) for term, point in zip(METRICS, points, strict=True)])
        fit_signs = family[f"{route}.{METRICS[-1]}"]["by_seed"]
        require(set(fit_signs) == {"731201", "731211", "731221"} and all(x > 0. for x in fit_signs.values()), "route sign gate changed")
        decision = data["decision"]["by_route"][route]
        gates = decision["conditions"]
        require(list(gates.values()).count(True) == 3 and gates["protected_evidence_present_gain_preserved_vs_sham"] is False
                and decision["passes_registered_route_test"] is False
                and primary[i][0][1] > 0. and primary[i][1][1] < NI_LIMIT < primary[i][1][2]
                and primary[i][2][0] >= .01 and primary[i][2][1] > 0.
                and primary[i][3][0] >= .02 and primary[i][3][1] > 0., "route's displayed gates changed")
    require(data["decision"]["independent_confirmation_authorized"] is False, "receipt unexpectedly opened a confirmation lane")
    return primary, disturbance, sensitivity, kl


def clean(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)


def headings(fig, x, top, title, subtitle):
    fig.text(x, top, title, fontweight="bold", fontsize=13.2, color=INK)
    fig.text(x, top-.033, subtitle, fontsize=9.0, color=DIM)


def gate_panel(fig, primary):
    headings(fig, .044, .792, "A  Registered gold-token gates", "Simultaneous 95% intervals from the nine-effect family")
    ax = fig.add_axes((.232, .501, .268, .225))
    clean(ax)
    ax.set_xlim(-.093, .238)
    ax.set_ylim(-.45, 4.4)
    ax.set_xticks((-.05, 0., .05, .10, .15, .20), ("−.05", "0", ".05", ".10", ".15", ".20"))
    ax.set_yticks([])
    ax.grid(axis="x", color=GRID, linewidth=.75)
    ax.axvline(0., color="#8c9cac", linewidth=.8)
    rows = (3.85, 2.73, 1.60, .48)
    names = ("Protected gain with evidence", "Protected minus sham gain", "Sham minus protected disturbance", "Protected minus sham sensitivity")
    for y, label in zip(rows, names, strict=True):
        tone = GATE if y == rows[1] else INK
        ax.text(-.706, y, label+("\nNoninferiority margin −0.01" if y == rows[1] else ""),
                transform=ax.get_yaxis_transform(), va="center", color=tone, fontsize=9.3,
                fontweight="bold" if y == rows[1] else "normal")
    ax.axvspan(NI_LIMIT, 0., ymin=(rows[1]-.42+.45)/4.85, ymax=(rows[1]+.42+.45)/4.85, color="#f5e7ee", zorder=0)
    ax.vlines(NI_LIMIT, rows[1]-.42, rows[1]+.42, color=GATE, linewidth=1.65, linestyle=(0, (2.2, 1.6)), zorder=1)
    for route, (estimates, color, marker) in enumerate(zip(primary, ROUTE_COLORS, ROUTE_MARKERS, strict=True)):
        offset = .16 if route == 0 else -.16
        for y, (point, lo, hi) in zip(rows, estimates, strict=True):
            ax.errorbar(point, y+offset, xerr=[[point-lo], [hi-point]], color=color, marker=marker, markersize=4.1,
                        linestyle="none", linewidth=1.26, capsize=2.8, zorder=4)
    ax.set_xlabel("Contrast (nats per answer token)", color=DIM, labelpad=8)


def kl_panel(fig, kl):
    headings(fig, .55, .792, "B  Full-distribution KL after witness removal", "Descriptive mean KL from each route’s stock distribution")
    ax = fig.add_axes((.643, .501, .311, .225))
    clean(ax)
    ax.set_xlim(-.0004, .0365)
    ax.set_ylim(-.36, 3.1)
    ax.set_xticks((0, .01, .02, .03))
    ax.set_yticks((2.6, 1.58, .55), DIRECTIONS)
    ax.grid(axis="x", color=GRID, linewidth=.75)
    ax.axvline(0., color="#8c9cac", linewidth=.8)
    for route, (matrix, color) in enumerate(zip(kl, ROUTE_COLORS, strict=True)):
        offset = .22 if route == 0 else -.22
        for y, (plus, minus) in zip((2.6, 1.58, .55), matrix, strict=True):
            plus_y, minus_y = y+offset+.085, y+offset-.085
            ax.plot((plus, minus), (plus_y, minus_y), color=color, linewidth=.75)
            ax.scatter(plus, plus_y, color=color, marker="o", s=21, zorder=4)
            ax.scatter(minus, minus_y, edgecolor=color, facecolor="white", marker="^", s=28, linewidth=1.15, zorder=5)
    signs = [Line2D([], [], color=DIM, marker=marker, markerfacecolor=face, linestyle="none", markersize=5., label=label)
             for marker, face, label in (("o", DIM, "+ edit"), ("^", "white", "− edit"))]
    ax.legend(handles=signs, loc="center right", ncol=1, frameon=False, fontsize=8.6, handletextpad=.45)
    ax.set_xlabel("KL(stock ∥ edit), nats per answer token", color=DIM, labelpad=8)


def mean_panel(fig, x, title, subtitle, values, ymax, yticks):
    headings(fig, x, .414, title, subtitle)
    ax = fig.add_axes((x+.062, .145, .345, .194))
    clean(ax)
    ax.set_xlim(-.57, 2.57)
    ax.set_ylim(0., ymax)
    ax.set_yticks(yticks)
    ax.set_xticks(range(3), DIRECTIONS)
    ax.set_ylabel("Nats per answer token", color=DIM)
    ax.grid(axis="y", color=GRID, linewidth=.75)
    for matrix, color, offset in zip(values, ROUTE_COLORS, (-.17, .17), strict=True):
        for i, value in enumerate(matrix):
            ax.bar(i+offset, value, width=.28, color=color)
            ax.text(i+offset, value+.025*ymax, f"{value:.3f}", va="bottom", ha="center", color=color, fontsize=8.5, fontweight="bold")


def plot(data, output):
    intervals, disturbance, sensitivity, kl = data
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.2, 8.2), facecolor="white")
    fig.text(.044, .953, "Protected weight edits fell short of the registered gain gate", fontsize=20, fontweight="bold", color=INK)
    fig.text(.044, .914, "Natural Questions · 24 fresh evaluation articles · three fixed seeds · signed finite BF16 weight edits",
             fontsize=10.3, color=DIM)
    swatches = [Line2D([], [], label=label, color=color, marker=marker, linestyle="none", markersize=6)
                for label, color, marker in zip(ROUTE_LABELS, ROUTE_COLORS, ROUTE_MARKERS, strict=True)]
    fig.legend(handles=swatches, loc="center left", bbox_to_anchor=(.04, .863), ncol=2, frameon=False, prop={"size": 10.15},
               handletextpad=.2, labelcolor=INK)
    fig.text(.328, .858, "Each route cleared 3 of 4 gates. The protected gain relative to sham did not meet noninferiority.",
             fontsize=9.9, color=GATE, fontweight="bold")
    fig.add_artist(Line2D([.044, .954], [.831, .831], transform=fig.transFigure, color=GRID, linewidth=.9))

    gate_panel(fig, intervals)
    kl_panel(fig, kl)
    mean_panel(fig, .044, "C  Absolute gold-token disturbance", "Mean absolute NLL change from stock with the witness removed", disturbance, .59, (0., .10, .20, .30, .40, .50))
    mean_panel(fig, .55, "D  Gold-token removal sensitivity", "Mean decrease in signed gain after removing the witness", sensitivity, .121, (0., .025, .050, .075, .10))
    fig.add_artist(Line2D([.044, .954], [.095, .095], transform=fig.transFigure, color=GRID, linewidth=.9))
    fig.text(.044, .055, "On the removed view, protected edits moved gold-token NLL less than sham. Their full-distribution KL was larger for both edit signs.",
             fontsize=9.35, color=DIM)
    fig.savefig(output.with_suffix(".png"), dpi=300, metadata={"Software": "KAM figure replay"})
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None, "Title": "Natural Questions finite weight dose"})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("safe_aggregate", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    plot(load(args.safe_aggregate), args.output_stem)


if __name__ == "__main__":
    main()
