"""Render the independently reproduced clause-covariance convex-fit receipt."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, PercentFormatter


PIN = "6a7e765fa1ce488ff6e7f9c17f7ccf08a391ca1871110f724c4c170c3f8901c9"
PROTOCOL = "053289fc555f60030990b65063050ef60cec541391908600d7fa0590b7a18123"
AGES = (128, 512, 2048, 8192)
LENGTHS = ("8", "12", "16")
FITS = tuple(range(731561, 731573))
ARMS = ("full_adamw", "direct_adamw", "convex_ridge")
STYLES = {
    "full_adamw": ("#325c8a", "o", "-", "Trained factors · AdamW 0.045"),
    "direct_adamw": ("#a55028", "s", (0, (3.5, 2)), "Direct matrix · AdamW 0.045"),
    "convex_ridge": ("#126d64", "D", "-", "Certified direct ridge · λ = 0.0001"),
}
INK, MUTED, GRID = "#192b36", "#506571", "#e2e9ec"


def require(check, message):
    if not check:
        raise ValueError(message)


def close(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def aggregate(cells, expected_families):
    total = sum(cell["families"] for cell in cells)
    correct = sum(cell["strict_correct"] for cell in cells)
    layouts = sum(cell["layouts"] for cell in cells)
    require(total == expected_families and layouts == 2 * total and all(
        type(cell["strict_correct"]) is int and 0 <= cell["strict_correct"] <= cell["families"]
        and math.isfinite(cell["mean_logistic_loss"]) and cell["mean_logistic_loss"] >= 0
        for cell in cells), "unexpected paired family count or loss")
    loss = math.fsum(cell["layouts"] * cell["mean_logistic_loss"] for cell in cells) / layouts
    return correct, correct / total, loss


def match_pooled(calculated, published, n):
    count, accuracy, loss = calculated
    require(published["families"] == n and published["layouts"] == 2 * n
            and published["strict_correct"] == count and close(accuracy, published["strict_accuracy"])
            and close(loss, published["mean_logistic_loss"]), "unseen aggregate does not match its declared source groups")


def read(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    require(sha256(raw).hexdigest() == PIN, "receipt differs from the replicated input")
    data = json.loads(raw)
    boot = data["bootstrap"]
    require(data["study"] == "kam-clause-covariance-convex-fit-v1" and data["phase"] == "held-aggregate"
            and data["protocol_sha256"] == PROTOCOL and tuple(data["ages"]) == AGES and tuple(data["fits"]) == FITS
            and data["adamw_rate"] == .045 and data["ridge_penalty"] == .0001
            and boot["resamples"] == 20_000 and boot["pcg64_seed"] == 901238 and boot["noninferiority_floor"] == -.02
            and data["validated_certificates"]["checkpoints_independently_recomputed"] == 48,
            "unexpected paired study scope or certificate")

    unseen = data["unseen"]
    n = unseen["families_per_fit_and_length"]
    split = unseen["counts_and_loss_by_fit_age_length"]
    pooled = unseen["pooled_by_age_length"]
    require(tuple(map(str, unseen["lengths"])) == LENGTHS and n == 1024 and set(split) == set(map(str, FITS))
            and set(pooled) == set(map(str, AGES)), "unexpected unseen lengths, fit roster or label budgets")

    outputs = {arm: {"accuracy": [], "loss": []} for arm in ARMS}
    per_fit_effect = {str(fit): [] for fit in FITS}
    for age in map(str, AGES):
        require(set(pooled[age]) == {*LENGTHS, "pooled"}
                and all(set(rows[age]) == {*LENGTHS, "pooled"} for rows in split.values()), "missing a length stratum")
        for arm in ARMS:
            calculated = []
            for length in LENGTHS:
                cells = [split[str(seed)][age][length][arm] for seed in FITS]
                require(all(cell["families"] == n and cell["layouts"] == 2 * n for cell in cells),
                        "learning trajectory lacks equally sized fit-length cells")
                summary = aggregate(cells, n * len(FITS))
                match_pooled(summary, pooled[age][length][arm], n * len(FITS))
                calculated.extend(cells)
            full_n = n * len(FITS) * len(LENGTHS)
            summary = aggregate(calculated, full_n)
            match_pooled(summary, pooled[age]["pooled"][arm], full_n)
            outputs[arm]["accuracy"].append(summary[1])
            outputs[arm]["loss"].append(summary[2])
        for seed, effects in per_fit_effect.items():
            counts = [
                aggregate([split[seed][age][length][arm] for length in LENGTHS], n * len(LENGTHS))[0]
                for arm in ("convex_ridge", "full_adamw")
            ]
            effects.append((counts[0] - counts[1]) / (n * len(LENGTHS)))

    curves = data["unseen_primary"]
    radius = boot["simultaneous_radius"]
    effects = []
    for j, name in enumerate(("early_equal_age_mean", "terminal")):
        row = curves[name]
        by_fit = {seed: math.fsum(values[:3]) / 3 if j == 0 else values[-1]
                  for seed, values in per_fit_effect.items()}
        expected = math.fsum(by_fit.values()) / len(FITS)
        point, (low, high) = row["convex_minus_full_adamw"], row["simultaneous_95_interval"]
        require(all(close(row["by_fit"][seed], value) for seed, value in by_fit.items())
                and close(point, expected) and close(low, point - radius) and close(high, point + radius)
                and row["passes_ni"] == (low > boot["noninferiority_floor"]),
                "published paired interval or effect disagrees with exact component counts")
        effects.append(tuple(100 * value for value in (point, low, high)))
    require(curves["both_budgets_noninferior"] is True, "paired source decision changed")
    return outputs, effects, 100 * boot["noninferiority_floor"]


def section(ax, letter, title, subtitle):
    ax.text(0, 1.188, f"{letter}  {title}", transform=ax.transAxes, fontsize=13.2,
            fontweight="bold", color=INK, va="top")
    ax.text(0, 1.088, subtitle, transform=ax.transAxes, fontsize=8.6, color=MUTED, va="top")


def set_budgets(ax):
    ax.set_xscale("log", base=4)
    ax.set_xlim(104, 10200)
    ax.xaxis.set_major_locator(FixedLocator(AGES))
    ax.xaxis.set_major_formatter(FixedFormatter([f"{age:,}" for age in AGES]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Distinct labeled families", color=MUTED, labelpad=6)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def curve(ax, scores, arm):
    color, marker, line, _ = STYLES[arm]
    ax.plot(AGES, scores, color=color, marker=marker, linestyle=line, linewidth=1.8, markersize=5.4,
            markerfacecolor="white" if arm == "direct_adamw" else color, markeredgewidth=1.15,
            zorder=4 if arm == "convex_ridge" else 3)


def statistics(points):
    return f"{points[0]:+.3f} [{points[1]:.3f}, {points[2]:.3f}]".replace("-", "−")


def render(receipt, output):
    trajectories, effects, floor = read(receipt)
    png, pdf = (output.with_suffix(suffix) for suffix in (".png", ".pdf"))
    require(not any(path.exists() or path.is_symlink() for path in (png, pdf)), "choose fresh output files")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.4, "axes.unicode_minus": True, "pdf.fonttype": 42}):
        fig, (acc, loss, contrast) = plt.subplots(
            1, 3, figsize=(12.5, 4.63), facecolor="white", gridspec_kw={"width_ratios": [1, 1, 1.22]},
        )
        fig.subplots_adjust(left=.064, right=.967, bottom=.237, top=.652, wspace=.44)
        fig.text(.064, .944, "Convex fitting recovers early clause-pair accuracy", color=INK,
                 fontsize=19.4, fontweight="bold", va="top")
        fig.text(.064, .886, "Generated unseen lengths 8, 12 and 16  •  12 paired fits  •  Equal weight per length",
                 color=MUTED, fontsize=10.25, va="top")

        section(acc, "A", "Strict paired accuracy", "Both clause relabelings must rank correctly")
        set_budgets(acc)
        acc.set(ylim=(.655, 1.027), yticks=(.70, .80, .90, 1.00))
        acc.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        for arm in ARMS:
            curve(acc, trajectories[arm]["accuracy"], arm)

        section(loss, "B", "Held logistic loss", "Mean over the same layouts and stock scores")
        set_budgets(loss)
        loss.set_yscale("log")
        loss.set_ylim(.009, .805)
        loss.yaxis.set_major_locator(FixedLocator((.01, .03, .10, .30)))
        loss.yaxis.set_major_formatter(FixedFormatter(("0.01", "0.03", "0.10", "0.30")))
        loss.yaxis.set_minor_formatter(NullFormatter())
        for arm in ARMS:
            curve(loss, trajectories[arm]["loss"], arm)
        loss.text(.035, .04, "Log scale", ha="left", va="bottom", transform=loss.transAxes, fontsize=8.3, color=MUTED)

        section(contrast, "C", "Registered accuracy contrasts", "Ridge minus trained factors · simultaneous 95% intervals")
        contrast.set(xlim=(-3.0, 10.6), ylim=(-.38, 1.67), xticks=(-2, 0, 2, 4, 6, 8, 10), yticks=[])
        contrast.set_xlabel("Strict accuracy difference (percentage points)", color=MUTED, labelpad=6)
        contrast.axvline(0, linewidth=.85, color="#a9b7be", zorder=0)
        contrast.axvline(floor, linewidth=1.23, linestyle=(0, (3, 2)), color=STYLES["direct_adamw"][0], zorder=0)
        contrast.text(floor, 1.57, "NI floor", ha="center", va="bottom", fontsize=8, color=STYLES["direct_adamw"][0],
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
        teal = STYLES["convex_ridge"][0]
        for y, effect, name in zip((1.05, .19), effects, ("Early mean (128–2,048 labels)", "Final (8,192 labels)"), strict=True):
            value, low, high = effect
            contrast.errorbar(value, y, xerr=[[value - low], [high - value]], color=teal, marker="o",
                              linestyle="none", markersize=3.3, linewidth=1.7, capsize=3.5, zorder=3)
            contrast.text(-1.25, y + .12, name, va="bottom", fontsize=8.8, color=INK, fontweight="bold",
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            x_label = 10.20 if value > 5 else 1.58
            align = "right" if value > 5 else "left"
            contrast.text(x_label, y - .11, statistics(effect), ha=align, va="top", fontsize=8.4, color=teal)

        for ax in (acc, loss, contrast):
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(axis="both", which="both", length=0, pad=5, labelsize=9, colors=MUTED)

        handles = [Line2D([], [], color=color, marker=mark, linestyle=line, linewidth=1.65,
                          markersize=5, markerfacecolor="white" if arm == "direct_adamw" else color, label=title)
                   for arm, (color, mark, line, title) in STYLES.items()]
        fig.legend(handles=handles, ncols=3, loc="upper left", bbox_to_anchor=(.06, .834), frameon=False,
                   labelcolor=MUTED, fontsize=9, columnspacing=1.36, handlelength=2.1, handletextpad=.55)
        fig.add_artist(Line2D((.064, .967), (.146, .146), transform=fig.transFigure, color=GRID, linewidth=.9))
        fig.text(.064, .109, "Same labeled prefixes and stock margins. The objectives and computational updates differ.",
                 va="center", fontsize=8.7, color=MUTED)
        fig.text(.064, .067, "Intervals resample paired families within fixed fits. NI = noninferiority.",
                 va="center", fontsize=8.7, color=MUTED)
        provenance = f"Reproduced generated convex-fit receipt SHA-256 {PIN}"
        fig.savefig(png, dpi=240, metadata={"Software": "Matplotlib", "Description": provenance})
        fig.savefig(pdf, metadata={"Subject": provenance, "CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output filename stem")
    args = parser.parse_args()
    render(args.receipt, args.output)
