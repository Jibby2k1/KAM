"""Render verified fit and width aggregates from the passive native direction capture."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


FIT_PINS = {
    731201: ("54218668", "7ee63a250247c13c34c9b424bbc5b98d9cac04df7f99ebaca933c2b8c69ae9f2"),
    731211: ("54218669", "934d1219547f8de0c5e129aa4b3458b36a769bf17ef3ae94e835871ad4ea769c"),
    731221: ("54218583", "ebbb177c9d4a2b1591c90f9a375205bfc6a22a16a6f1cf1834168d3ab7683863"),
}
ARMS = ("top4-linear", "top4-silu")
BANDS = ("2k-4k", "4k-8k")
PAIR_ROWS = (
    ("architecture", "64:W:u", "Change query map · step 64"),
    ("architecture", "256:W:u", "Change query map · step 256"),
    ("age_drift", "top4-linear:W:u", "Train from 64 to 256 · linear"),
    ("age_drift", "top4-silu:W:u", "Train from 64 to 256 · SiLU"),
)
STAGE = "2b324d895212b6c226a6836b2b17ee31b21be2e36290dbc3a6842c309644d105"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read_fit(root, seed):
    job, digest = FIT_PINS[seed]
    raw = decompress((root / f"seed-{seed}.safe.json.gz").read_bytes())
    require(sha256(raw).hexdigest() == digest, "fit aggregate failed its independently verified digest")
    body = json.loads(raw)
    require(body["job_id"] == job and body["seed"] == seed and body["stage_sha256"] == STAGE
            and body["physical_gate_replayed_exact"] is True and body["stock_prefix_forwards"] == 128
            and body["logits_scored"] is body["held_role_opened"] is body["individual_geometry_exported"] is False
            and body["answer_head_calls"] == body["edited_model_forwards"] == 0,
            "native aggregate scope or identity differs")
    return body


def group_values(fits, family, key):
    values = []
    for fit in fits:
        for band in BANDS:
            value = fit["alignment"]["by_width"][band][family][key]
            metrics = value["article_host_mean"]
            require(value["articles"] == 8 and metrics["cosine"]["defined"] == 8,
                    "missing paired evidence direction in fit and width")
            values.append({
                "seed": fit["seed"], "width": band, "cosine": metrics["cosine"]["mean"],
                "right_over_left_norm": metrics["right_over_left_norm"]["mean"],
                "both_host_alignment_count": value["all_registered_cosines_at_least_reference"],
            })
    return values


def summarize(root):
    fits = [read_fit(root, seed) for seed in FIT_PINS]
    rows = {label: group_values(fits, family, key) for family, key, label in PAIR_ROWS}
    late = rows["Change query map · step 256"]
    rounding = {}
    for arm in ARMS:
        rounding[arm] = [
            {"seed": fit["seed"], "width": band, "cosine": fit["rounding"]["by_width"][band]["directions"][
                f"{arm}:256:W:u"]["raw_to_outgoing"]["cosine"]["article_host_mean"]["mean"]}
            for fit in fits for band in BANDS
        ]
    return {
        "study": "kam-nq-native-direction-fit-band-summary-v1",
        "fit_receipts": {str(seed): {"job": job, "sha256": checksum} for seed, (job, checksum) in FIT_PINS.items()},
        "evidence": rows,
        "editorial": {label: group_values(fits, family, key.replace(":W:", ":C:"))
                      for family, key, label in PAIR_ROWS},
        "late_incoming_residual_query_map": group_values(fits, "architecture", "256:W:x"),
        "late_adapter_rounding": rounding,
        "late_adapter_alignment_count": sum(item["both_host_alignment_count"] for item in late),
        "late_adapter_alignment_denominator": 8 * len(late),
        "alignment_common_in_every_fit_band": all(item["both_host_alignment_count"] >= 6 for item in late),
    }


def render(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": "#17283b", "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    figure.subplots_adjust(left=.24, right=.96, top=.71, bottom=.23, wspace=.14)
    figure.text(.24, .92, "Changing the checkpoint moves the write", size=19, weight="bold")
    figure.text(.24, .85, "Natural Questions · witness positions · block 16", size=10)
    labels = list(summary["evidence"])
    slots = tuple(range(len(labels) - 1, -1, -1))
    for axis, metric, xlabel, bounds, guide in (
        (axes[0], "cosine", "Direction agreement (cosine)", (.44, 1.035), 1),
        (axes[1], "right_over_left_norm", "Write size ratio", (.89, 2.46), 1),
    ):
        axis.axvline(guide, color="#617287", linestyle=":", linewidth=1.25)
        for slot, label in zip(slots, labels, strict=True):
            vals = [entry[metric] for entry in summary["evidence"][label]]
            color = "#237480" if label.startswith("Change query") else "#8b4b25"
            axis.hlines(slot, min(vals), max(vals), color=color, linewidth=1.9, alpha=.75)
            axis.scatter(vals, [slot] * len(vals), color=color, s=15, alpha=.75, zorder=3)
            axis.scatter(mean(vals), slot, s=65, color=color, edgecolor="white", linewidth=.9, zorder=4)
        axis.set(xlim=bounds, ylim=(-.48, len(labels)-.52), xlabel=xlabel)
        axis.grid(axis="x", color="#dce4ec", linewidth=.65)
        axis.set_axisbelow(True)
    axes[0].set_yticks(slots, labels)
    axes[1].tick_params(axis="y", left=False)
    figure.text(.24, .09, "Small dots are the six fit × width means. Large dots give their mean.", fontsize=9)
    figure.text(.24, .047, "Each fit contains the same 16 articles. All captures stop before the answer head.", fontsize=9)
    date = datetime(2026, 12, 4, tzinfo=timezone.utc)
    figure.savefig(output.with_suffix(".png"), dpi=180, facecolor="white", metadata={"Software": "KAM native geometry"})
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": date, "ModDate": date, "Creator": "KAM research"})
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.fits)
    with args.out.with_suffix(".safe.json").open("x") as stream:
        json.dump(summary, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    render(summary, args.out)


if __name__ == "__main__":
    main()
