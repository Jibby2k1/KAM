"""Plot selected defaults from the two signed GPU profiler aggregates."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
WIDTHS = (64, 128, 256, 512)
PATHS = (
    ("Implicit · grouped · Flash", "implicit-causal", "native-grouped", "_flash_attention", "#196767", "o", "-"),
    ("Implicit · repeated · Flash", "implicit-causal", "repeated-kv", "_flash_attention", "#196767", "x", "--"),
    ("Explicit · repeated · Efficient", "explicit-one-padded-peer", "repeated-kv", "_efficient_attention", "#b74b31", "s", "-"),
    ("Explicit · grouped · Math", "explicit-one-padded-peer", "native-grouped", "_attention_math", "#524784", "D", "-"),
)


def selected_defaults(path):
    receipt = json.loads(path.read_text())
    assert receipt["no_real_model_native_source_or_answer_key_accessed"] is True
    assert tuple(group["width"] for group in receipt["results"]) == WIDTHS
    defaults = {}
    for group in receipt["results"]:
        for row in group["rows"]:
            if row["backend_policy"] == "auto":
                key = group["width"], row["mask"], row["head_path"]
                assert key not in defaults and row["supported"] and row["repeat_exact"]
                defaults[key] = row
    assert len(defaults) == len(WIDTHS) * len(PATHS)
    return defaults


def make_figure(output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "text.color": "#172a34",
        "axes.labelcolor": "#172a34",
        "xtick.color": "#435a66",
        "ytick.color": "#435a66",
        "axes.edgecolor": "#a4b6b9",
        "axes.spines.right": False,
        "axes.spines.top": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6.1), sharex=True, sharey="row")
    fig.patch.set_facecolor("#f4f8f7")
    for col, (slug, title) in enumerate((("l4", "NVIDIA L4"), ("rtx", "RTX PRO 6000"))):
        defaults = selected_defaults(ROOT / f"{slug}.safe.json")
        timing, difference = axes[:, col]
        timing.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)
        for label, mask, role, backend, color, marker, style in PATHS:
            rows = [defaults[width, mask, role] for width in WIDTHS]
            assert all(any(backend in call for call in row["aten_selected"]) for row in rows)
            times = [1e6 * row["median_sync_operator_seconds"] for row in rows]
            drift = [row["target_bit_mismatches_vs_implicit_native"] / row["target_elements"] for row in rows]
            timing.plot(WIDTHS, times, color=color, marker=marker, linestyle=style, lw=2, label=label)
            difference.plot(WIDTHS, drift, color=color, marker=marker, linestyle=style, lw=2)
        timing.set_yscale("log")
        difference.set_ylim(-0.016, 0.42)
        difference.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        difference.set_xlabel("Sequence width (tokens)", fontsize=10)
        for ax in (timing, difference):
            ax.set_facecolor("#f4f8f7")
            ax.set_xscale("log", base=2)
            ax.set_xticks(WIDTHS, labels=[str(width) for width in WIDTHS])
            ax.grid(axis="y", color="#c8d8d8", linewidth=0.7, alpha=0.8)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Median attention time (µs)", fontsize=10)
    axes[1, 0].set_ylabel("Target values with different bits", fontsize=10)
    fig.text(0.105, 0.954, "One padded peer can change attention on another row", fontsize=16, fontweight="bold")
    fig.text(0.105, 0.914, "Generated BF16 tensors · Target inputs and allowed keys stay fixed", fontsize=10, color="#435a66")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.51, 0.011), ncols=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.173, top=0.845, hspace=0.24, wspace=0.12)
    fig.savefig(output, dpi=170, metadata={"Title": "One padded peer can change attention on another row"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    make_figure(parser.parse_args().output)
