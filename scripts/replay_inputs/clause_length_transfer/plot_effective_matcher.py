"""Plot the sealed generated effective-matcher trajectories and diagnostics."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

RECEIPT_SHA256 = "56ee1a44df5a8a307564b127d7c6ded39d8ebfa18e05c27fdbf62f50cc40d1e7"
PROTOCOL_SHA256 = "f999cc83e9b0a34cccd41443cec8e5dcd1ffc6d7973cb5c5448f4a9f1c197b6b"
FIT_SHA256 = "725d5665117e30a0f23258bdf70d198af8488064b4bef61aded430ae1d805705"
AGES = (0, 128, 512, 2048, 8192)
SEEDS = tuple(str(seed) for seed in range(731401, 731413))
LENGTHS = (8, 12, 16)
PER_LENGTH = 1024
INK, MUTED, GRID = "#1b2c36", "#496071", "#dce6ea"
TEACHER, NOISE, FULL, EXCHANGE = "#096c7e", "#a44927", "#243d4e", "#8e4825"
ACCURACY = ("native_strict_correct", "teacher_projection_strict_correct_same_stock",
            "initial_factors_same_readout_strict_correct_same_stock")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, *, minimum, maximum=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def decode(receipt):
    require(receipt["study"] == "kam-clause-length-effective-matcher-v1"
            and receipt["analysis_protocol_sha256"] == PROTOCOL_SHA256
            and receipt["both_fit_locks_sha256"] == FIT_SHA256
            and receipt["diagnostic_roles"]["unseen"] == list(LENGTHS)
            and receipt["families_per_fit_and_length"] == PER_LENGTH
            and set(receipt["by_fit"]) == set(SEEDS), "Invalid analysis or fixed family authority")
    fits = receipt["by_fit"]
    require(all(set(fit["ages"]) == set(map(str, AGES)) for fit in fits.values()), "Missing fitted checkpoint age")
    records = []
    expected = len(LENGTHS) * PER_LENGTH
    for age in AGES:
        age_rows = [fits[fit]["ages"][str(age)] for fit in SEEDS]
        cosines = [row["matrix_geometry"]["signed_teacher_cosine"] for row in age_rows]
        data = [row["empirical"]["unseen"]["pooled"] for row in age_rows]
        require(all(row["families"] == expected and row["layout_margin_words"] == 2 * expected for row in data),
                "Wrong unseen length or relabeling denominator")
        n = sum(row["families"] for row in data)
        scores = {}
        for name in ACCURACY:
            counts = [row[name] for row in data]
            require(all(type(count) is int and 0 <= count <= expected for count in counts), "Invalid strict count")
            scores[name] = (sum(counts), 100 * sum(counts) / n)
        teacher = [row["signed_component_margins"]["teacher"] for row in data]
        combined_nuisance = [row["signed_sum_of_nuisance_margins"] for row in data]
        for values in (teacher, combined_nuisance):
            require(all(value["count"] == expected and finite(value["rms"], minimum=0.) for value in values),
                    "RMS omitted a fixed diagnostic family")
        pooled_rms = [math.sqrt(math.fsum(value["count"] * value["rms"]**2 for value in values) / n)
                      for values in (teacher, combined_nuisance)]
        if age == 0:
            require(all(cosine is None for cosine in cosines) and pooled_rms == [0., 0.],
                    "There must be no teacher angle or learned margin at zero readout")
            alignment = None
        else:
            require(all(finite(cosine, minimum=-1., maximum=1.) for cosine in cosines), "Invalid signed cosine")
            alignment = (mean(cosines), min(cosines), max(cosines))
        records.append({"count": n, "alignment": alignment, "rms": pooled_rms, "scores": scores})
    return records


def style(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=.8)
    axis.minorticks_off()
    axis.tick_params(axis="both", which="both", length=0, labelsize=9, colors=MUTED, pad=5)
    axis.set(xlim=(-.16, 4.17), xticks=range(len(AGES)), xticklabels=[f"{age:,}" for age in AGES])
    axis.set_xlabel("Distinct labels seen", fontsize=9.1, color=INK, labelpad=6)


def legend(axis, handles, *, ncol):
    frame = axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.012, 1.015), ncol=ncol,
                        frameon=False, fontsize=8.6, handletextpad=.55, columnspacing=1.05, borderaxespad=.0)
    for label in frame.get_texts():
        label.set_color(MUTED)


def curve(axis, values, *, color, marker, label, dash="-", white=False, zorder=3):
    line, = axis.plot(range(len(values)), values, color=color, linewidth=1.9, marker=marker,
                      markerfacecolor="white" if white else color, markeredgewidth=1.3,
                      markersize=5.8, linestyle=dash, label=label, zorder=zorder, clip_on=False)
    return line


def draw_alignment(axis, records):
    xs = range(1, len(records))
    center, low, high = zip(*(row["alignment"] for row in records[1:]), strict=True)
    band = axis.fill_between(xs, low, high, color=TEACHER, alpha=.18, linewidth=0, label="Fit min–max")
    line = curve(axis, [math.nan, *center], color=TEACHER, marker="o", label="Fit mean", white=True)
    axis.set(ylim=(.40, 1.045), yticks=[.4, .6, .8, 1.])
    style(axis)
    axis.set_ylabel("Signed Frobenius cosine", fontsize=9.2, color=INK)
    axis.text(.02, .05, "Undefined at zero readout", transform=axis.transAxes, fontsize=8.4, color=MUTED)
    legend(axis, [line, band], ncol=2)


def draw_amplitude(axis, records):
    teacher, nuisance = zip(*(row["rms"] for row in records), strict=True)
    left = curve(axis, teacher, color=TEACHER, marker="o", label="Teacher component", white=True)
    right = curve(axis, nuisance, color=NOISE, marker="s", label="Combined nuisance", dash=(0, (3, 2)), zorder=2)
    axis.set_yscale("symlog", linthresh=.35, linscale=.80)
    axis.set(ylim=(-.043, 33.), yticks=[0., .35, 1., 3., 10., 30.])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    style(axis)
    axis.set_ylabel("RMS score margin · log above 0.35", fontsize=9.2, color=INK)
    legend(axis, [left, right], ncol=2)


def draw_accuracy(axis, records):
    names = ("Full covariance", "Teacher component", "Original factors")
    colors, markers = (FULL, TEACHER, EXCHANGE), ("o", "D", "s")
    series = [curve(axis, [row["scores"][key][1] for row in records], color=color, marker=marker,
                    label=name, white=i == 0, dash="-" if i == 0 else (0, (3 + i, 2)), zorder=5-i)
              for i, (key, name, color, marker) in enumerate(zip(ACCURACY, names, colors, markers, strict=True))]
    axis.set(ylim=(47, 103.5), yticks=[50, 60, 70, 80, 90, 100])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}%"))
    style(axis)
    axis.set_ylabel("Strict family accuracy", fontsize=9.2, color=INK)
    legend(axis, series, ncol=3)


def final_scores(axis, record):
    axis.set_axis_off()
    axis.text(0, 1.0, "At 8,192 labels", va="top", fontsize=10.7, fontweight="bold", color=INK)
    metrics = ("Full covariance", "Teacher component", "Original factors")
    for line, (key, title, color, marker) in enumerate(zip(ACCURACY, metrics, (FULL, TEACHER, EXCHANGE), ("o", "D", "s"), strict=True)):
        count, rate = record["scores"][key]
        y = .74 - line * .19
        axis.add_line(Line2D([.028], [y], transform=axis.transAxes, marker=marker, linestyle="none", markersize=6.,
                             markerfacecolor="white" if line == 0 else color, markeredgewidth=1.25, markeredgecolor=color))
        axis.text(.10, y, title, va="center", fontsize=9.2, color=INK)
        axis.text(.94, y, f"{rate:.2f}%", va="center", ha="right", fontsize=10.4, fontweight="bold", color=color)
        axis.text(.94, y - .087, f"{count:,}/{record['count']:,}", va="center", ha="right", fontsize=7.4, color=MUTED)
    axis.text(0, .076, "All three retain the fixed stock margin.", va="center", fontsize=8.3, color=MUTED)


def draw(records, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(10.8, 7.2), facecolor="white")
        fig.text(.065, .958, "The learned covariance aligns with the generated teacher", fontsize=17.7,
                 va="top", fontweight="bold", color=INK)
        fig.text(.065, .897, "Unseen lengths 8, 12 and 16 · 12 fixed fits · 3,072 independent diagnostic families per fit",
                 va="top", fontsize=9.9, color=MUTED)
        for x, y, title in ((.117, .827, "A   Direction in matcher space"),
                            (.617, .827, "B   Realized margin amplitudes"),
                            (.117, .423, "C   Checkpoint readout diagnostics")):
            fig.text(x, y, title, fontsize=11.6, fontweight="bold", color=INK)
        left = fig.add_axes((.117, .513, .342, .259))
        right = fig.add_axes((.617, .513, .337, .259))
        bottom = fig.add_axes((.117, .135, .535, .231))
        notes = fig.add_axes((.701, .132, .249, .231))
        draw_alignment(left, records)
        draw_amplitude(right, records)
        draw_accuracy(bottom, records)
        final_scores(notes, records[-1])
        fig.text(.065, .039, "Teacher directions are known from the generator. Factor exchange holds the learned readout fixed. Frozen-feature retraining is a separate test.",
                 fontsize=8.05, color=MUTED)
        title = "Generated clause length transfer · effective matcher diagnostics"
        provenance = f"Sealed aggregate SHA-256 {RECEIPT_SHA256}"
        try:
            fig.savefig(output.with_suffix(".png"), dpi=300,
                        metadata={"Software": "KAM scientific figures", "Description": provenance})
            fig.savefig(output.with_suffix(".pdf"), metadata={"Creator": "KAM scientific figures", "CreationDate": None,
                                                               "ModDate": None, "Title": title, "Subject": provenance})
        finally:
            plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = args.receipt.read_bytes()
    require(hashlib.sha256(receipt).hexdigest() == RECEIPT_SHA256, "The figure requires the verified aggregate")
    draw(decode(json.loads(receipt)), args.output)


if __name__ == "__main__":
    main()
