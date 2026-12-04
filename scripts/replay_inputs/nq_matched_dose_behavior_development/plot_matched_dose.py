"""Render verified Natural Questions matched-dose development aggregates."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BEHAVIOR_PIN = "05561f7860c20c479deb148d870f0aaa96853e3194462975ffa7f5d5ff5afa8b"
SCALE_PIN = "53920bce02916105f3982041a43da742352ed264245785b49f25d7abbcc1b24e"
PROTOCOL_PIN = "f7346eaa1121be2c44dda14b996a77ddf58022c08cae6cd80affebda8868e2dd"
SEEDS = (731201, 731211, 731221)
WIDTHS = ("2k-4k", "4k-8k")
DOSE_ROWS = (
    ("target_rms_low", "Low matched target", 16, "#33577a"),
    ("target_rms_high", "High matched target", 16, "#33577a"),
    ("full_rms_u", "Full adapter U", 256, "#287070"),
    ("full_rms_x", "Full residual X", 256, "#9c5421"),
)
CONTRASTS = (
    ("late_u_silu_minus_linear", "Late U · adapter write"),
    ("u_learning_interaction", "Learning U · adapter write"),
    ("late_x_silu_minus_linear_control", "Late X · residual"),
    ("x_learning_interaction_control", "Learning X · residual"),
)


def check(ok, problem):
    if not ok:
        raise ValueError(problem)


def pinned(path, expected):
    value = path.read_bytes()
    check(sha256(value).hexdigest() == expected, f"approved aggregate digest changed for {path.name}")
    return value


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-14, rel_tol=1e-12)


def read_scale(path):
    rows = json.loads(pinned(path, SCALE_PIN))
    check(tuple(row["seed"] for row in rows) == SEEDS, "physical-scale fit order changed")
    values = {}
    for metric, _, expected_n, _ in DOSE_ROWS:
        values[metric] = []
        for row in rows:
            summary = row["summary"][metric]
            quantiles = [summary[key] for key in ("min", "p05", "median", "p95", "max")]
            check(summary["n"] == expected_n and all(math.isfinite(v) and v > 0. for v in quantiles)
                  and quantiles == sorted(quantiles), "invalid positive physical scale or denominator")
            values[metric].append(summary["median"])
    check(all(hi == 2 * lo for lo, hi in zip(values["target_rms_low"], values["target_rms_high"], strict=True)),
          "the registered two-to-one target ratio changed")
    return values


def specific_metric(values):
    for side in ("specificity", "witness_transport", "editorial_transport"):
        stats = values[side]
        mean = stats["mean"]
        by_seed = stats["by_fit"]
        by_band = stats["by_width"]
        interval = stats["paired_pointwise_ci95"]
        check(set(by_seed) == set(map(str, SEEDS)) and set(by_band) == set(WIDTHS)
              and all(math.isfinite(v) for v in (mean, *by_seed.values(), *by_band.values(), *interval))
              and close(mean, math.fsum(by_seed.values()) / len(SEEDS))
              and close(mean, math.fsum(by_band.values()) / len(WIDTHS))
              and len(interval) == 2 and interval[0] < interval[1],
              "the registered fit/width aggregate or pointwise interval changed")
    unique = values["specificity"]
    witness = values["witness_transport"]
    editorial = values["editorial_transport"]
    check(close(unique["mean"], witness["mean"] - editorial["mean"])
          and all(close(unique["by_fit"][seed], witness["by_fit"][seed] - editorial["by_fit"][seed])
                  for seed in map(str, SEEDS)), "specificity does not equal witness minus editorial transport")
    return np.array([unique["mean"], *unique["paired_pointwise_ci95"]]) * 1000.


def read_behavior(path):
    source = json.loads(pinned(path, BEHAVIOR_PIN))
    z = source["analysis"]
    study = "kam-nq-matched-source-dose-development-v1"
    keys = [key for key, _ in CONTRASTS]
    check(source["study"] == study and source["grade_job_id"] == "54207033"
          and source["behavior_protocol_sha256"] == PROTOCOL_PIN and z["protocol_sha256"] == PROTOCOL_PIN
          and source["held_role_opened"] is False and source["individual_scores_exported"] is False
          and source["logits_scored"] is True and source["block"] == 16
          and z["scope"] == "engineering_only_no_confirmatory_gate_or_advancement"
          and tuple(z["fit_seeds"]) == SEEDS and z["articles"] == 16
          and z["articles_by_width"] == dict.fromkeys(WIDTHS, 8)
          and z["units"] == "teacher_forced_nats_per_answer_token"
          and z["bootstrap"]["scope"] == "descriptive_pointwise"
          and z["bootstrap"]["draws"] == 20_000 and z["bootstrap"]["seed"] == 270411
          and set(z["primary"]) == {keys[0]}
          and set(z["secondary_high_dose"]) == set(keys[1:])
          and set(z["descriptive_low_dose"]) == set(keys), "the development result or outcome roster changed")
    return {
        "high": {key: specific_metric(contrast) for key, contrast
                 in {**z["primary"], **z["secondary_high_dose"]}.items()},
        "low": {key: specific_metric(contrast) for key, contrast in z["descriptive_low_dose"].items()},
    }


def figure(scales, effects):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10., "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#758297", "text.color": "#182333", "axes.labelcolor": "#243145",
        "xtick.color": "#3e4960", "ytick.color": "#3e4960", "pdf.fonttype": 42,
    })
    fig, (scale_axis, effect_axis) = plt.subplots(1, 2, figsize=(11.7, 4.75),
                                                  gridspec_kw={"width_ratios": [1., 1.18]})
    fig.subplots_adjust(left=.175, right=.982, top=.770, bottom=.240, wspace=.64)
    fig.text(.073, .945, "Equal-dose source edits on Natural Questions", fontsize=20, fontweight="bold", va="top")
    fig.text(.073, .875, "Development only · same 16 engineering articles · three fixed fits · block 16",
             fontsize=10.7, color="#47576c", va="top")
    scale_axis.set_title("A   Size of the source-bank edit", loc="left", fontweight="bold", pad=9)
    scale_axis.set_xscale("log")
    scale_axis.set_xlim(.056, 14.5)
    scale_axis.set_ylim(-.40, 3.66)
    scale_ticks = (.06, .1, .3, 1., 3., 10.)
    scale_axis.set_xticks(scale_ticks, ("0.06", "0.1", "0.3", "1", "3", "10"))
    scale_axis.minorticks_off()
    scale_axis.set_xlabel("RMS row L2 distance (log scale)")
    scale_axis.set_yticks((3, 2, 1, 0), tuple(row[1] for row in DOSE_ROWS))
    scale_axis.tick_params(axis="y", length=0, pad=8)
    scale_axis.grid(axis="x", color="#dde5ed", linewidth=.65)
    scale_axis.set_axisbelow(True)
    for y, (metric, _, _, color) in zip((3, 2, 1, 0), DOSE_ROWS, strict=True):
        medians = scales[metric]
        low, high = min(medians), max(medians)
        scale_axis.hlines(y, low, high, lw=2., color=color)
        scale_axis.scatter(medians, [y] * len(SEEDS), s=22, color=color, zorder=3)
        # Annotate small ranges without implying their width is a confidence interval.
        if low > 1.:
            align, x, precision = "right", high, 2
        elif low < .1:
            align, x, precision = "left", low, 3
        else:
            align, x, precision = "center", math.sqrt(low * high), 3
        scale_axis.text(x, y + .15, f"{low:.{precision}f}–{high:.{precision}f}", va="bottom", ha=align,
                        color=color, size=8.9)

    effect_axis.set_title("B   SiLU−linear specificity", loc="left", fontweight="bold", pad=9)
    effect_axis.axhspan(2.58, 3.42, color="#dbe8f0", alpha=.66, linewidth=0, zorder=0)
    effect_axis.axvline(0., color="#536076", lw=1., zorder=1)
    effect_axis.set_xlim(-22., 26.8)
    effect_axis.set_ylim(-.49, 3.67)
    effect_axis.set_xticks((-20., -10., 0., 10., 20.))
    effect_axis.set_yticks((3, 2, 1, 0), tuple(label for _, label in CONTRASTS))
    effect_axis.tick_params(axis="y", length=0, pad=9)
    effect_axis.set_xlabel("Specificity difference (millinats per answer token)")
    effect_axis.grid(axis="x", color="#dde5ed", linewidth=.65)
    effect_axis.set_axisbelow(True)
    palette = {"high": ("#192941", "o", .12), "low": ("#476c70", "D", -.12)}
    for y, (estimand, _) in zip((3, 2, 1, 0), CONTRASTS, strict=True):
        for dose, (color, marker, offset) in palette.items():
            estimate, low, high = effects[dose][estimand]
            pos = y + offset
            effect_axis.hlines(pos, low, high, color=color, lw=1.7)
            effect_axis.plot([low, high], [pos, pos], "|", color=color, ms=6)
            effect_axis.plot(estimate, pos, marker, color=color, ms=5.8,
                             markerfacecolor=color if dose == "high" else "white", zorder=4)
    effect_axis.text(9., 3.19, "Primary (high dose)", color="#192941", fontsize=8.4, va="center")
    handles = [plt.Line2D([], [], marker=marker, color=color, linestyle="none",
                          markerfacecolor=color if dose == "high" else "white", label=f"{dose.title()} dose")
               for dose, (color, marker, _) in palette.items()]
    effect_axis.legend(handles=handles, loc="upper right", bbox_to_anchor=(1., 1.196),
                       ncols=2, fontsize=8.4, frameon=False, borderaxespad=0., columnspacing=1.)

    fig.text(.073, .111,
             "A shows the range of three fit medians. B shows descriptive pointwise 95% intervals over articles.",
             fontsize=9, color="#47576c", va="bottom")
    fig.text(.073, .074,
             "Specificity is witness minus editorial transport. Late compares update 256. Learning compares the change from 64 to 256.",
             fontsize=9, color="#47576c", va="bottom")
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--behavior", type=Path, required=True)
    parser.add_argument("--scale", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(all(not args.out.with_suffix(suffix).exists() for suffix in (".png", ".pdf")), "figure output already exists")
    chart = figure(read_scale(args.scale), read_behavior(args.behavior))
    time = datetime(2026, 12, 4, tzinfo=timezone.utc)
    chart.savefig(args.out.with_suffix(".png"), dpi=180, facecolor="white",
                  metadata={"Software": "KAM reproducible Natural Questions matched-dose figure"})
    chart.savefig(args.out.with_suffix(".pdf"), facecolor="white",
                  metadata={"Title": "Equal-dose source edits on Natural Questions", "Creator": "KAM research",
                            "CreationDate": time, "ModDate": time})
    plt.close(chart)


if __name__ == "__main__":
    main()
