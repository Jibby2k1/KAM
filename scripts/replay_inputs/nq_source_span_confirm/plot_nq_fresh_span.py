"""Render the verified fresh Natural Questions source-span aggregate."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory


STUDY = "kam-nq-fresh-source-span-confirmation-result-v1"
PROTOCOL = "c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98"
FIT_IDS = ("731201", "731211", "731221")
ARMS = ("top4-linear", "top4-silu")
AGES = ("64", "256")
BANDS = ("2k-4k", "4k-8k")
FOCAL = ("top4-silu", "256")
PRIMARY = ("silu_256_W", "silu_256_specificity", "late_silu_minus_linear_specificity", "specificity_learning_interaction")
ARCHITECTURE = PRIMARY[2:]
WITNESS_TARGET, ARCH_TARGET = .10, .05
INK, MUTED, GRID = "#132f3e", "#46606b", "#dce6ec"
WITNESS, EDITORIAL, DIFF, TARGET, FOCUS = "#087460", "#3b6287", "#30495c", "#a04b2a", "#edf6f4"
STATUS = {"gain_supported": "Gain supported", "practically_equivalent": "Practical equivalence",
          "positive_threshold_excluded": "Positive target excluded", "inconclusive": "Unresolved"}
TITLE = "Fresh Natural Questions source-span replay"


@dataclass(frozen=True)
class Estimate:
    point: float
    lower: float
    upper: float
    fits: tuple


@dataclass(frozen=True)
class FigureData:
    transport: dict
    focal: dict
    architecture: dict
    classification: dict
    replicates: bool
    source_sha256: str


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pin(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def close(first, second):
    return math.isclose(first, second, rel_tol=1e-12, abs_tol=1e-12)


def read_estimate(row, interval):
    require(type(row) is dict and type(row.get("by_fit")) is dict and set(row["by_fit"]) == set(FIT_IDS)
            and type(row.get(interval)) is list and len(row[interval]) == 2, "invalid fitted interval or fit roster")
    point = row["mean"]
    low, high = row[interval]
    fits = tuple(row["by_fit"][seed] for seed in FIT_IDS)
    require(all(type(value) in (int, float) and math.isfinite(value) for value in (point, low, high, *fits))
            and low <= high and close(fmean(fits), point), "invalid estimate, finite limits or fixed-fit mean")
    return Estimate(point, low, high, fits)


def vectors_same(observed, expected):
    return all(close(a, b) for a, b in zip(observed, expected, strict=True))


def inspect_protocol(result):
    require(result["study"] == STUDY and result["protocol_sha256"] == PROTOCOL
            and result["role_scope"] == "provisional_known_overlap_only" and result["first_passing_prefix"] in (6, 12, 24)
            and result["units"] == "teacher_forced_nats_per_answer_token"
            and result["model_state_roster"] == {"seeds": [int(seed) for seed in FIT_IDS], "arms": list(ARMS),
                                                  "ages": [int(age) for age in AGES]}
            and result["bootstrap"] == {"draws": 20000, "seed": 901261, "generator": "PCG64", "unit": "whole_article",
                                        "width_bands_in_rng_order": list(BANDS), "draws_per_band_within_replicate": 48,
                                        "average_fixed_fits_within_article": True}
            and result["embedding_union_full_words_exact"] is True and result["engineering_and_confirmation_ids_disjoint"] is True
            and result["geometry_filter_used"] is False and result["source_rows_or_individual_outcomes_exported"] is False,
            "unexpected study, technical lineage, fixed fits or bootstrap")
    require(set(result["source_roles"]) == {"engineering", "confirmation"}, "source roles are incomplete")
    for role, count in (("engineering", 8), ("confirmation", 48)):
        material = result["source_roles"][role]
        require(material["articles"] == 2 * count and material["articles_by_width"] == dict.fromkeys(BANDS, count)
                and pin(material.get("wire_sha256")) and pin(material.get("ranges_sha256"))
                and result[f"{role}_replay_article_state_pairs"] == 2 * count * 12
                and result["embedding_union_likelihood_checks"][role] == 2 * count * 12 * 2,
                "source counts or sealed role replay checks differ")
    roster = result["schedulers"]
    require(set(roster) == {f"{seed}-{arm}-{age}" for seed in FIT_IDS for arm in ARMS for age in AGES},
            "the full set of twelve fitting states is required")
    jobs = set()
    for row in roster.values():
        require(all(pin(row.get(field)) for field in ("execution_sha256", "engineering_sha256", "checkpoint_sha256", "score_tape_sha256")),
                "a state lost a checkpoint or receipt commitment")
        for field in ("execution_job_id", "engineering_job_id"):
            job = row.get(field)
            require(type(job) is str and re.fullmatch(r"[1-9][0-9]*", job) and job not in jobs, "malformed or repeated fixed job")
            jobs.add(job)


def extract_states(result):
    body = result["states"]
    require(type(body) is dict and set(body) == set(ARMS) and all(set(ages) == set(AGES) for ages in body.values()),
            "descriptive state grid differs from frozen ages or arms")
    transport, specificity = {}, {}
    for arm in ARMS:
        for age in AGES:
            cut = body[arm][age]["cuts"]["post_block16"]
            transport[arm, age] = state = {}
            for group in ("W", "C"):
                bank = cut["groups"][group]
                state[group] = read_estimate(bank["signed_transport"], "pointwise_ci95")
                source_edges = [read_estimate(bank[key], "pointwise_ci95") for key in ("acquisition", "loss")]
                require(close(state[group].point, fmean(edge.point for edge in source_edges))
                        and vectors_same(state[group].fits, (fmean(pair) for pair in zip(*(edge.fits for edge in source_edges), strict=True))),
                        "signed W/C transport does not average the two recorded directions")
            spec = specificity[arm, age] = read_estimate(cut["specificity"], "pointwise_ci95")
            require(close(spec.point, state["W"].point - state["C"].point)
                    and vectors_same(spec.fits, (w - c for w, c in zip(state["W"].fits, state["C"].fits, strict=True))),
                    "descriptive specificity is not W minus C")
    stock = read_estimate(body[FOCAL[0]][FOCAL[1]]["stock_sham_minus_removed"], "pointwise_ci95")
    return transport, specificity, stock


def extract_primary(result, transport, specificity):
    primary = result["primary"]
    require(primary["family"] == list(PRIMARY) and set(primary["estimates"]) == set(PRIMARY)
            and primary["method"] == "unstudentized_max_abs_centered_stratified_whole_article_bootstrap",
            "incorrect frozen simultaneous family")
    radius = primary["simultaneous_radius"]
    values = {label: read_estimate(primary["estimates"][label], "simultaneous_ci95") for label in PRIMARY}
    require(type(radius) in (int, float) and math.isfinite(radius) and radius >= 0.
            and all(close(x.point - x.lower, radius) and close(x.upper - x.point, radius) for x in values.values()),
            "simultaneous interval is not centered at the declared common radius")
    expected_w, expected_d = transport[FOCAL]["W"], specificity[FOCAL]
    l64, l256 = (specificity[ARMS[0], age] for age in AGES)
    s64 = specificity[ARMS[1], "64"]
    late = tuple(s - l for s, l in zip(expected_d.fits, l256.fits, strict=True))
    interaction = tuple(late_fit - (s - l) for late_fit, s, l in zip(late, s64.fits, l64.fits, strict=True))
    expected = (expected_w.fits, expected_d.fits, late, interaction)
    require(all(vectors_same(values[label].fits, vector) for label, vector in zip(PRIMARY, expected, strict=True)),
            "frozen W, specificity, late difference or difference-in-differences does not replay from the fixed fits")
    return values


def check_decisions(result, primary, stock):
    decision = result["decision"]

    def positive(estimate):
        return estimate.lower > 0. and all(value > 0. for value in estimate.fits)

    w, d = (primary[name] for name in PRIMARY[:2])
    stock_ok = stock.point >= WITNESS_TARGET and positive(stock)
    replicates = stock_ok and w.point >= WITNESS_TARGET and positive(w) and positive(d)
    checks = {"focal_stock_gate_passed": stock_ok, "witness_mean_at_or_above_target": w.point >= WITNESS_TARGET,
              "focal_witness_robust_positive": positive(w), "focal_specificity_robust_positive": positive(d),
              "source_transport_replicated": replicates}
    require(all(decision.get(key) is value for key, value in checks.items())
            and decision["focal_stock_target"] == WITNESS_TARGET and decision["witness_target"] == WITNESS_TARGET
            and decision["architecture_threshold_and_equivalence_halfwidth"] == ARCH_TARGET
            and set(decision["architecture_contrasts"]) == set(ARCHITECTURE), "recorded decision gate differs")
    labels = {}
    for label in ARCHITECTURE:
        row = primary[label]
        gain = replicates and row.point >= ARCH_TARGET and positive(row)
        equiv = -ARCH_TARGET < row.lower <= row.upper < ARCH_TARGET
        excluded = row.upper < ARCH_TARGET
        key = "gain_supported" if gain else "practically_equivalent" if equiv else "positive_threshold_excluded" if excluded else "inconclusive"
        recorded = decision["architecture_contrasts"][label]
        require(recorded["classification"] == key and recorded["gain_supported"] is gain
                and recorded["practically_equivalent"] is equiv and recorded["positive_threshold_excluded"] is excluded
                and recorded["positive_in_all_three_fits"] is all(value > 0. for value in row.fits),
                "classification does not reproduce from the simultaneous interval and fixed-fit gate")
        labels[label] = key
    return labels, replicates


def read_receipt(path, expected):
    payload = path.read_bytes()
    require(pin(expected) and sha256(payload).hexdigest() == expected, "fresh source-span aggregate does not match the supplied SHA-256")
    result = json.loads(payload)
    inspect_protocol(result)
    transport, specificity, stock = extract_states(result)
    primary = extract_primary(result, transport, specificity)
    classification, replicates = check_decisions(result, primary, stock)
    return FigureData(transport, {name: primary[name] for name in PRIMARY[:2]},
                      {name: primary[name] for name in ARCHITECTURE}, classification, replicates, expected)


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def axis_style(axis, bounds, rows, labels):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.75)
    axis.set(xlim=bounds, yticks=rows, yticklabels=labels, xlabel="Teacher-forced nats per answer token")
    axis.xaxis.set_major_locator(MaxNLocator(5))
    axis.tick_params(axis="both", length=0, pad=5, labelsize=9)
    axis.xaxis.label.set_color(MUTED)
    axis.axvline(0., color="#879ba7", linestyle=":", linewidth=1.1, zorder=2)


def bounds(estimates, anchors):
    numbers = [*anchors, *(value for x in estimates for value in (x.point, x.lower, x.upper))]
    lower, upper = min(numbers), max(numbers)
    pad = max(.011, (upper - lower) * .095)
    return lower - pad, upper + pad


def interval(axis, row, y, color, marker, filled):
    axis.hlines(y, row.lower, row.upper, color=color, linewidth=1.55, zorder=3)
    axis.vlines([row.lower, row.upper], y-.047, y+.047, color=color, linewidth=1.2, zorder=3)
    axis.plot([row.point], [y], marker=marker, color=color, markerfacecolor=color if filled else "white",
              linestyle="none", markersize=6, markeredgewidth=1.2, zorder=4)


def figure_for(data):
    fig = plt.figure(figsize=(12.2, 5.0))
    a = fig.add_axes([.139, .278, .357, .421])
    b = fig.add_axes([.697, .278, .258, .421])
    order = [(arm, age) for age in AGES for arm in ARMS]
    a_rows = (3, 2, 1, 0)
    names = {"top4-linear": "Linear", "top4-silu": "SiLU"}
    axis_style(a, bounds([row for lane in data.transport.values() for row in lane.values()], (0.,)), a_rows,
               [f"{names[arm]} · {age}" for arm, age in order])
    a.set_ylim(-.51, 3.53)
    a.axhspan(-.38, .38, color=FOCUS, zorder=0)
    for y, state in zip(a_rows, order, strict=True):
        interval(a, data.transport[state]["W"], y+.125, WITNESS, "o", True)
        interval(a, data.transport[state]["C"], y-.125, EDITORIAL, "s", False)
    axis_style(b, bounds(data.architecture.values(), (-ARCH_TARGET, 0., ARCH_TARGET)), (1, 0),
               ("Late specificity\n(update 256)", "Learning interaction\n(updates 64 → 256)"))
    b.set_ylim(-.54, 1.49)
    b.axvspan(-ARCH_TARGET, ARCH_TARGET, color=FOCUS, alpha=.64, zorder=0)
    b.axvline(ARCH_TARGET, color=TARGET, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
    label_transform = blended_transform_factory(b.transAxes, b.transData)
    for label, y in zip(ARCHITECTURE, (1, 0), strict=True):
        row = data.architecture[label]
        interval(b, row, y, DIFF, "D", True)
        b.annotate(signed(row.point), (row.point, y), xytext=(0, 11), textcoords="offset points", ha="center", va="bottom",
                   color=DIFF, weight="bold", fontsize=8.6)
        b.text(.976, y-.265, STATUS[data.classification[label]], transform=label_transform, color=MUTED, ha="right",
               va="center", fontsize=8.45)

    fig.text(.067, .940, TITLE, fontsize=20, weight="bold", color=INK, va="top")
    fig.text(.068, .863, "Post-block-16 swaps · 96 matched articles · three fixed fits", color=MUTED, fontsize=10.3, va="top")
    for x, tag, headline, subtitle in (
        (.068, "A", "Witness and editorial transport", "Descriptive pointwise 95% intervals"),
        (.548, "B", "Registered SiLU-minus-linear contrasts", "Simultaneous 95% intervals for the four-effect family"),
    ):
        fig.text(x, .801, tag, color=WITNESS, fontsize=10, weight="bold", va="top")
        fig.text(x+.023, .801, headline, color=INK, fontsize=11.8, weight="bold", va="top")
        fig.text(x, .752, subtitle, color=MUTED, fontsize=8.9, va="top")
    witness = Line2D([], [], marker="o", color=WITNESS, linestyle="-", markersize=5.5, label="Witness bank (W)")
    editorial = Line2D([], [], marker="s", color=EDITORIAL, linestyle="-", markersize=5.5, markerfacecolor="white",
                       label="Editorial bank (C)")
    target = Line2D([], [], color=TARGET, linestyle=(0, (4, 3)), label="+0.05 practical gain target")
    fig.legend(handles=(witness, editorial), loc="lower left", bbox_to_anchor=(.138, .170), ncol=2,
               frameon=False, borderaxespad=0., fontsize=8.9, handlelength=1.55, labelcolor=MUTED)
    fig.legend(handles=(target,), loc="lower left", bbox_to_anchor=(.697, .170), frameon=False, borderaxespad=0.,
               fontsize=8.8, handlelength=1.6, labelcolor=MUTED)

    def interval_text(effect):
        return f"{signed(effect.point)} [{signed(effect.lower)}, {signed(effect.upper)}]"

    w, spec = (data.focal[label] for label in PRIMARY[:2])
    conclusion = "replication gate passed" if data.replicates else "replication gate missed"
    fig.add_artist(Line2D([.068, .957], [.132, .132], color=GRID, linewidth=.85, transform=fig.transFigure))
    fig.text(.069, .094, f"Focal SiLU-256  ·  W {interval_text(w)}  ·  W−C {interval_text(spec)}  ·  {conclusion}",
             color=INK, fontsize=8.9, weight="bold", va="center")
    fig.text(.069, .052, "Focal intervals are simultaneous. The bootstrap pairs whole articles within width bands and keeps the fits fixed.",
             color=MUTED, fontsize=8.6, va="center")
    return fig


def render(data, outfile):
    style = {"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
             "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42, "figure.facecolor": "white",
             "savefig.facecolor": "white", "axes.unicode_minus": True}
    with matplotlib.rc_context(style):
        fig = figure_for(data)
        provenance = f"Verified aggregate SHA-256 {data.source_sha256}"
        fig.savefig(outfile.with_suffix(".png"), dpi=300,
                    metadata={"Title": TITLE, "Description": provenance, "Software": "KAM research figures"})
        fig.savefig(outfile.with_suffix(".pdf"), metadata={"Title": TITLE, "Subject": provenance,
                    "Creator": "KAM research figures", "CreationDate": None, "ModDate": None})
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Safe confirmation aggregate JSON")
    cli.add_argument("--sha256", required=True, help="Independently verified aggregate SHA-256")
    cli.add_argument("--output", type=Path, required=True, help="Output stem for PNG and vector PDF")
    options = cli.parse_args()
    render(read_receipt(options.input, options.sha256), options.output)


if __name__ == "__main__":
    main()
