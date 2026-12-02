"""Verify and report the frozen E333 aggregate without any source rows or scores."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


PIN = "6511fc52614d62e3b704d839ca20791b913a460238512edf6fa0d99e6b058cd4"
MODES = {"full": "Both visible", "hide-background": "Background hidden",
         "hide-situation": "Situation hidden", "hide-both": "Both hidden"}
ARMS = {"untouched": "Untouched Llama", "dot": "Dot", "kam": "KAM"}
METRIC = {"exact_match": "exact_match_percent", "word_f1": "word_f1_percent"}


def close(x, y):
    if not isclose(x, y, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Aggregate arithmetic failed to reproduce")


def load(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Input differs from the approved safe aggregate")
    return json.loads(raw)


def verify(a):
    assert a["scopes"] == {"dev_components": 51, "dev_rows": 1688,
                           "source_clean_components": 7, "source_clean_rows": 447}
    assert a["full_replay_rows_all_seven_models"] == 7*1688
    assert a["model_mode_rows_scored"] == 7*4*1688
    assert a["full_replay_completed_before_gold_access"] and not a["native_test_accessed"]
    assert a["includes_no_raw_model_predictions_or_labels"]
    b = a["bootstrap_design"]
    assert b == {"draws": 8192, "paired_seeds": [731201, 731211, 731221],
                 "row_weighted_component_count": 51, "seed": 324197}
    r = a["results"]
    p = r["pooled_by_architecture"]
    for flag in ("full_e314_row_fields_exact", "official_per_item_independent_and_global_author_parity",
                 "full_e314_correctness_and_official_scores_exact_by_identical_rows"):
        assert r[flag] is True
    for arm in ARMS:
        per_model = [v for k, v in r["by_model"].items()
                     if k.endswith("-"+arm) or (arm == "untouched" and k.endswith("-pretrained"))]
        assert len(per_model) == (1 if arm == "untouched" else 3)
        for mode in MODES:
            for section, field in (
                ("evaluator_development", "official_development"),
                ("exact_source_clean_sensitivity", "prespecified_exact_clean_sensitivity"),
            ):
                for named in METRIC.values():
                    close(p[arm][mode][section][named], mean(v["modes"][mode][field][named] for v in per_model))
    for mode in MODES:
        for metric, col in METRIC.items():
            delta = r["paired_kam_minus_dot_by_mode"][mode][metric]
            observed = (p["kam"][mode]["evaluator_development"][col] -
                        p["dot"][mode]["evaluator_development"][col])
            close(delta["point_pp"], observed)
            close(delta["point_pp"], mean(delta["aggregate_by_seed_pp"].values()))
            assert delta["draws"] == 8192 and delta["components"] == 51
            clean = r["exact_clean_descriptive_paired_kam_minus_dot"][mode][metric]
            close(clean["point_pp"], p["kam"][mode]["exact_source_clean_sensitivity"][col] -
                  p["dot"][mode]["exact_source_clean_sensitivity"][col])
            assert clean["components"] == 7 and clean["native_rows"] == 447
            if mode != "full":
                g = r["paired_gain_full_minus_masked_by_mode"][mode][metric]
                f = r["paired_kam_minus_dot_by_mode"]["full"][metric]
                close(g["point_pp"], f["point_pp"] - delta["point_pp"])
                close(g["point_pp"], mean(g["aggregate_by_seed_pp"].values()))
                for seed in g["aggregate_by_seed_pp"]:
                    close(g["aggregate_by_seed_pp"][seed],
                          f["aggregate_by_seed_pp"][seed] - delta["aggregate_by_seed_pp"][seed])
    headline = r["registered_primary"]
    original = r["paired_gain_full_minus_masked_by_mode"]["hide-both"]["word_f1"]
    assert all(headline[k] == v for k, v in original.items())
    assert headline["positive_gate"] == (headline["crossed_paired_95_pp"][0] > 0 and
                                        headline["strictly_positive_seeds"] == 3) is False
    receipts = a["E324_reuse_or_E333_split_provenance"]
    assert len(receipts) == 7
    reused = [q["scopes"][0] for q in receipts.values() if q["execution"] == "reused-E324-complete"]
    split = [s for q in receipts.values() if q["execution"] == "split-E333-two-scopes" for s in q["scopes"]]
    assert len(reused) == 5 and len(split) == 4
    assert all(len(q["modes"]) == 4 for q in reused)
    assert all(len(q["modes"]) == 2 and q["timing_projection_s"] <= 900 for q in split)
    return r, reused, split


def signed(x):
    return ("%+.2f" % x).replace("-", "−")


def interval(xs):
    return f"[{signed(xs[0])}, {signed(xs[1])}]"


def estimate(row, limit="crossed_paired_95_pp"):
    return f'{signed(row["point_pp"])} {interval(row[limit])}'


def markdown(r, reused, split):
    p = r["pooled_by_architecture"]
    gaps = r["paired_kam_minus_dot_by_mode"]
    effects = r["paired_gain_full_minus_masked_by_mode"]
    h = r["registered_primary"]
    c = r["exact_clean_descriptive_interactions"]["hide-both"]
    d_seed = ", ".join(signed(x) for x in h["aggregate_by_seed_pp"].values())
    out = [
        "# ROPES field visibility",
        "",
        f'**The primary test missed its registered gate.** The KAM–dot word-F1 gap changed by '
        f'{signed(h["point_pp"])} percentage points from both hidden to both visible, with a crossed paired '
        f'95% interval of {interval(h["crossed_paired_95_pp"])}. The three seed effects were {d_seed} '
        f'points. The gate required a positive interval lower bound and positive effects in all three seeds.',
        "",
        "The test reused all 1,688 official development questions with the same frozen Llama readers and "
        "fixed prompt layout. Every reader could see the question. Masks hid only the named source fields "
        "while preserving physical token positions. The full-context runs exactly reproduced the 11,816 "
        "archived full response records, including text, stop reason and generated-token count, before "
        "grading. The author scorer and the independent scorer agreed.",
        "",
        "## Development scores",
        "",
        "Each cell shows exact match / word F1 as percentages. The fitted reader columns average three "
        "matched checkpoint seeds. The untouched column represents one fixed checkpoint.",
        "",
        "| Field visibility | Untouched Llama | Dot | KAM |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode, label in MODES.items():
        values = [p[k][mode]["evaluator_development"] for k in ARMS]
        cells = [f'{v["exact_match_percent"]:.2f} / {v["word_f1_percent"]:.2f}' for v in values]
        out.append("| " + label + " | " + " | ".join(cells) + " |")

    out += [
        "",
        "## Paired estimates",
        "",
        "The crossed paired 95% intervals use 8,192 draws over the three matched checkpoint pairs and "
        "51 source components of the full development set. Each resampled component contributes all "
        "its rows. The seed distribution is estimated from three paired fits.",
        "",
        "| Field visibility | KAM − dot exact match, pp | KAM − dot word F1, pp |",
        "| --- | ---: | ---: |",
    ]
    for mode, label in MODES.items():
        out.append(f'| {label} | {estimate(gaps[mode]["exact_match"])} | {estimate(gaps[mode]["word_f1"])} |')
    out += [
        "",
        "Each row below subtracts the masked-mode KAM–dot gap from the full-mode gap.",
        "",
        "| Masked mode | Change in exact-match gap, pp | Change in word-F1 gap, pp |",
        "| --- | ---: | ---: |",
    ]
    for mode in ("hide-both", "hide-situation", "hide-background"):
        e = effects[mode]
        out.append(f'| {MODES[mode]} | {estimate(e["exact_match"])} | {estimate(e["word_f1"])} |')
    loss = {k: p[k]["hide-situation"]["paired_full_minus_mode"]["word_f1"]["point_pp"] for k in ARMS}
    out += [
        "",
        f'Hiding the situation reduced word F1 by {loss["kam"]:.2f} points for KAM, {loss["dot"]:.2f} '
        f'for dot and {loss["untouched"]:.2f} for untouched Llama. The corresponding secondary '
        f'KAM–dot interaction was positive in all three paired seeds. The background-only view scored '
        f'below the question-only view for all three reader families.',
        "",
        "## Source sensitivity and timing",
        "",
        f'The prespecified exact-source-clean sensitivity includes 447 questions in seven components. '
        f'The primary F1 contrast there is {estimate(c["word_f1"], "component_leave_one_out_min_max_pp")} '
        f'points. Brackets here give the minimum and maximum after leaving one component out. This is '
        f'a descriptive sensitivity on the reused benchmark. Exact-source checks have limited coverage '
        f'of undocumented overlaps and pretraining history.',
        "",
        f'{len(reused)} readers used their complete E324 runs. Two KAM readers used {len(split)} two-mode '
        f'jobs under the frozen timing recovery rule. Original four-mode job scopes took '
        f'{min(t["application_s"] for t in reused):.1f}–{max(t["application_s"] for t in reused):.1f} s. '
        f'The separate two-mode scopes took '
        f'{min(t["application_s"] for t in split):.1f}–{max(t["application_s"] for t in split):.1f} s. '
        f'Each elapsed scope includes its own setup and amount of decode work. Mode-dependent output lengths '
        f'and termination make these operational figures unsuitable for estimating an architectural speedup.',
        "",
        "This is a fixed-input intervention on a previously evaluated development population. The resulting "
        "answer scores measure sensitivity to input visibility under the original prompting, masking and "
        "generation rules. The experiment leaves answer copying, format changes and other reasons for the "
        "score differences unresolved. The author test stays closed.",
        "",
        "## Reproduce",
        "",
        f'Approved aggregate SHA-256 `{PIN}`.',
        "Run `python3 reproduce_e333.py --aggregate PATH --output DIRECTORY` to verify the public-safe "
        "aggregate and regenerate this note. Add `--plot` with Matplotlib installed to regenerate the "
        "figure. Interval endpoints are transcribed from the sealed aggregate. The independent arithmetic "
        "verifies all pooled scores, seed means and paired point differences.",
        "",
    ]
    return "\n".join(out)


def plot(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    colors = {"untouched": "#525b66", "dot": "#24695a", "kam": "#17539a"}
    markers = {"untouched": "s", "dot": "o", "kam": "D"}
    fg, muted, grid = "#172533", "#425063", "#dbe2ea"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": fg, "axes.labelcolor": fg,
                         "axes.titlecolor": fg, "xtick.color": fg, "ytick.color": fg})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 5.55), gridspec_kw={"width_ratios":[1, 1.13]})
    fig.subplots_adjust(left=.145, right=.96, top=.69, bottom=.22, wspace=.50)
    fig.text(.056, .935, "What changes when ROPES evidence is hidden?", fontsize=22, weight="bold")
    fig.text(.057, .872, "1,688 official development questions. The question stays visible in every condition.", fontsize=10.5, color=muted)
    fig.text(.058, .815, "Untouched Llama and three paired KAM/dot fits", fontsize=9.8, color=muted)

    for col in (left, right):
        for spine in col.spines.values():
            spine.set_visible(False)
        col.spines["bottom"].set_visible(True)
        col.spines["bottom"].set_color(grid)
        col.tick_params(axis="both", length=0, pad=7, labelsize=9.4)
        col.grid(axis="x", color=grid, alpha=.9, linewidth=.8)
        col.set_axisbelow(True)

    left.set_title("A  Word F1 by visible context", loc="left", fontsize=12, weight="bold", pad=15)
    for index, arm in enumerate(ARMS):
        scores = [r["pooled_by_architecture"][arm][mode]["evaluator_development"]["word_f1_percent"]
                  for mode in MODES]
        left.scatter(scores, [j+.16*(index-1) for j in range(4)], label=ARMS[arm],
                     color=colors[arm], marker=markers[arm], s=52, zorder=3)
    left.set_yticks(range(4), MODES.values())
    left.set_ylim(3.50, -.49)
    left.set_xlim(0, 80)
    left.xaxis.set_major_locator(MultipleLocator(20))
    left.set_xlabel("Word F1 (%)", fontsize=10, labelpad=9)
    handles = [Line2D([0], [0], marker=markers[arm], linestyle="", markersize=6.5,
                      color=colors[arm], label=ARMS[arm]) for arm in ARMS]
    left.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.03, -.215),
                ncol=3, frameon=False, borderpad=0, handletextpad=.25,
                columnspacing=1.2, fontsize=9.0)

    right.set_title("B  How each mask changes the KAM–dot gap", loc="left", fontsize=12, weight="bold", pad=15)
    modes = ("hide-both", "hide-situation", "hide-background")
    effects = r["paired_gain_full_minus_masked_by_mode"]
    right.axvline(0, color="#7b8797", linestyle=(0,(4,3)), linewidth=1.0, zorder=1)
    right.axhspan(-.37, .37, color="#eef4fa", zorder=0)
    for y, mode in enumerate(modes):
        a = effects[mode]["word_f1"]
        x = a["point_pp"]
        lo, hi = a["crossed_paired_95_pp"]
        color = "#17539a" if y == 0 else "#334b64"
        right.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt="o", ms=5.8, color=color,
                       linewidth=1.45, capsize=3.2, zorder=3)
        right.annotate(signed(x), (hi, y), xytext=(5, 0), textcoords="offset points",
                       va="center", fontsize=9.5, color=color, weight="bold" if y == 0 else "normal")
    right.set_yticks(range(3), ["Both hidden\n(primary)", "Situation hidden", "Background hidden"])
    right.set_ylim(2.52, -.54)
    right.set_xlim(-20, 20)
    right.xaxis.set_major_locator(MultipleLocator(10))
    right.set_xlabel("Full-mode gap minus masked-mode gap (pp)", fontsize=10, labelpad=9)
    fig.text(.057, .033, "Intervals in B resample 51 source components and the three paired checkpoints (8,192 draws).",
             fontsize=9.0, color=muted)
    fig.savefig(out, dpi=180, facecolor="#ffffff", metadata={"Title": "ROPES field visibility"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    result, reused, split = verify(load(args.aggregate))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "FINDINGS_E333.md").write_text(markdown(result, reused, split), encoding="utf-8")
    if args.plot:
        plot(result, args.output / "ropes_visibility_e333.png")


if __name__ == "__main__":
    main()
