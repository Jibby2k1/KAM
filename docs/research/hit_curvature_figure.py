"""Draw the observed-curvature comparison from its verified public aggregate."""
from argparse import ArgumentParser
import json
from pathlib import Path

from receiver_figures import (Line2D, blue, gray, head, ink, note, np, plt, rust)

HERE = Path(__file__).resolve().parent
AGES = ("0", "8", "32", "128")
REFERENCES = (("full", blue, "o", "Compared with predictive Fisher"),
              ("sham_mean", rust, "D", "Compared with the mean of eight shuffled controls"))


def unpack(panel, key):
    result = panel["observed_gain_over"][key]
    estimate = 1e3 * result["mean"]
    interval = np.asarray(result["interval"], dtype=float) * 1e3
    by_seed = np.array(list(result["by_seed"].values())) * 1e3
    assert len(by_seed) == 3 and np.isfinite(by_seed).all()
    assert interval[0] <= estimate <= interval[1]
    assert np.isclose(by_seed.mean(), estimate, atol=1e-9)
    assert np.isclose(estimate, 1e3 * (panel["losses"][key]["nll"]
                      - panel["losses"]["observed"]["nll"]), atol=1e-9)
    return estimate, np.abs(interval - estimate), by_seed


def draw(data, output):
    primary = data["web"]["128"]
    publishers = [primary, data["descriptive"]["apnic"], data["descriptive"]["datacite"]]
    assert [d["groups"] for d in publishers] == [64, 44, 31]
    assert [d["targets"] for d in publishers] == [53999, 68510, 36896]
    checks = []
    for key, *_ in REFERENCES:
        assert primary["observed_gain_over"][key] == data["primary"][key]
        mean, err, seeds = unpack(primary, key)
        checks.append(min(seeds) >= .5 and mean > err[0])
    assert bool(all(checks)) == data["passes"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 6.1),
                                     gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=.084, right=.913, top=.68, bottom=.205, wspace=.49)
    head(fig, "An early gain over Fisher fades by step 128",
         "Only the curvature weights change. Positive values favor using actual memory hits. The target gain was 0.5 millinats per token.")
    handles = []
    left.set_title("FineWeb-Edu   /   four checkpoints", loc="left", fontsize=12, pad=14)
    left.axhline(0, color=ink, lw=1, alpha=.8)
    left.grid(axis="y", alpha=.22)
    left.set_ylabel("Gain in millinats per token")
    left.set_xlabel("Training step", labelpad=8)
    left.set_xticks(range(4), AGES)
    left.set_xlim(-.17, 3.23)

    right.set_title("Step 128   /   paired 95% intervals", loc="left", fontsize=12, pad=14)
    right.axvline(0, color=ink, lw=1.2, alpha=.8)
    right.grid(axis="x", alpha=.2)
    right.set_ylim(2.5, -.5)
    right.set_yticks(range(3), ["FineWeb-Edu", "APNIC", "DataCite"])
    right.set_xlabel("Gain in millinats per token", labelpad=8)
    right.axhline(.5, color=gray, lw=1, ls=(0, (2.5, 3.5)))

    for index, (key, color, marker, label) in enumerate(REFERENCES):
        handle = Line2D([], [], marker=marker, color=color, lw=2, markersize=6, label=label)
        handles.append(handle)
        steps = np.arange(4, dtype=float)
        steps[1:] += (index-.5) * .12
        series = [unpack(data["web"][age], key) for age in AGES]
        left.errorbar(steps, [s[0] for s in series],
                      yerr=np.stack([s[1] for s in series], axis=1),
                      fmt=marker + "-", color=color, lw=1.9, elinewidth=1.5, capsize=3, ms=6)
        for i, panel in enumerate(publishers):
            center, err, _ = unpack(panel, key)
            y = i + (index - .5) * .34
            right.errorbar(center, y, xerr=err[:, None], fmt=marker, color=color,
                           lw=2, capsize=4, ms=6.5)
            right.text(1.05, y, f"{center:+.3f}".replace("-", "−"),
                       transform=right.get_yaxis_transform(), ha="left", va="center",
                       color=color, weight="bold", fontsize=10.3)
    early = unpack(data["web"]["8"], "full")[0]
    assert early > 0 and abs(unpack(primary, "full")[0]) < early / 10
    left.annotate(f"{early:+.3f}", xy=(.94, early), xytext=(11, 5),
                  textcoords="offset points", color=blue, weight="bold")
    left.margins(y=.14)
    right.margins(x=.08)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .792), ncol=2,
               frameon=False, columnspacing=3.3, fontsize=11)
    note(fig, "Intervals resample 64 hosts, 44 APNIC dates or 31 DataCite dates with all three seeds together. Publisher checks are descriptive.")
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "HIT_CURVATURE_RESULTS.json")
    parser.add_argument("--output", type=Path, default=HERE.parent / "demo" / "hit-curvature.png")
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output)
