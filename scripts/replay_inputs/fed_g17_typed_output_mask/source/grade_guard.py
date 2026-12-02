"""Aggregate-only diagnostic from the sealed E197 development logits."""
from argparse import ArgumentParser
from math import exp, fsum
from pathlib import Path
from types import SimpleNamespace

from common import checked, key, plan, require, write
from grade import alignment, choice, committed_scores, valid_gold
from reader import source_receipt


SOURCE_PIN = "dc2acbb538a0f8be7f7c31f038ae01cd91dad7bedcf1625ddae40fa3b876a2fd"
SEAL_PIN = "2c5cfed4a89a00c38c2665de127c5dad107adae26e8cc029ff4c5376c74ad0a3"
DEV_PIN = "a43c023ddcc725d36455cd382a0f3af24c281ba89e9e5a465cc4909ca0c16090"
MODES = ("unrestricted", "eligible_edition", "target_row", "opposite_edition", "both_typed")
VIEWS = ("forward", "mirror", "pooled")


def prediction(logits, truth, groups, mode, typed_edition):
    if mode == "unrestricted":
        allowed = (0, 1, 2, 3)
    elif mode == "target_row":
        allowed = (0, 2)
    elif mode == "both_typed":
        allowed = (2 * typed_edition,)
    else:
        edition = typed_edition if mode == "eligible_edition" else 1 - typed_edition
        allowed = (2 * edition, 2 * edition + 1)
    scores = {cell: logits[cell] for cell in allowed}
    winner = choice(scores)
    maximum = max(scores.values())
    weights = {cell: exp(logit - maximum) for cell, logit in scores.items()}

    def marginal(by_cell):
        return choice({category: fsum(weight for cell, weight in weights.items() if by_cell[cell] == category)
                       for category in sorted({by_cell[cell] for cell in allowed})})

    return {"joint": int(winner == truth),
            "edition": int(marginal((0, 0, 1, 1)) == truth // 2),
            "value": int(marginal(groups) == groups[truth]),
            "joint_tie": int(winner is None)}


def predictions(raw, row):
    output = []
    for raw_pair, cutoff in zip(raw, row["cutoffs"], strict=True):
        side = [alignment(z, order) for z, order in zip(raw_pair, cutoff["slot_to_cell"], strict=True)]
        pooled = [(a + b) / 2 for a, b in zip(*side, strict=True)]
        typed = cutoff["baselines"]["typed_oracle"] // 2
        output.append({mode: {view: prediction(logits, cutoff["truth"], row["value_groups"], mode, typed)
                             for view, logits in zip(VIEWS, [*side, pooled], strict=True)}
                       for mode in MODES})
    return output


def reduce_choices(rows, indices):
    def sums(mode, cutoffs, view):
        values = [rows[i][q][mode][view] for i in indices for q in cutoffs]
        return {"n": len(values), **{k: sum(v[k] for v in values) for k in values[0]}}

    return {mode: {
        "complete_joint": sum(all(rows[i][q][mode][v]["joint"] for q in (0, 1) for v in VIEWS[:2])
                              for i in indices),
        "pooled": {name: sums(mode, offsets, "pooled")
                   for name, offsets in (("both", (0, 1)), ("before", (0,)), ("after", (1,)))},
    } for mode in MODES}


def select_main(result, mode):
    row = result[mode]["pooled"]["both"]
    return row["joint"] / row["n"]


def fixture():
    logits = [1, 3, 4, 2]
    groups = [0, 1, 0, 3]
    require(prediction(logits, 0, groups, "unrestricted", 0)["joint"] == 0, "bad unrestricted canary")
    opposite = prediction(logits, 0, groups, "opposite_edition", 0)
    require(opposite == {"joint": 0, "edition": 0, "value": 1, "joint_tie": 0}, "bad edition canary")
    require(prediction(logits, 0, groups, "both_typed", 0)["joint"] == 1, "bad typed canary")
    tied = prediction([3, 3, 4, 2], 0, groups, "eligible_edition", 0)
    require(tied == {"joint": 0, "edition": 1, "value": 0, "joint_tie": 1}, "bad tie canary")


def main(args):
    fixture()
    old = checked(args.dev_decision, DEV_PIN)
    require(old["role"] == "dev" and old["score_complete"] and not old["competence"]["passed"],
            "Original failed development decision is unavailable")
    cfg = plan()
    source = source_receipt(args.source, SOURCE_PIN, "dev", cfg)
    _, raw = committed_scores(SimpleNamespace(run=args.run, role="dev", seal=SEAL_PIN, source_sha=SOURCE_PIN),
                              cfg, source)
    labels = valid_gold(checked(args.gold, source["scorer_sha256"]), source)
    tag = key(cfg["checkpoints"][0])
    require(set(raw) == {tag}, "Expected one untouched development model")
    values = [predictions(logits, row) for logits, row in zip(raw[tag], labels, strict=True)]
    panels = {"all": list(range(len(labels)))}
    for kind in ("current_changed", "mature_unchanged"):
        panels[kind] = [i for i, row in enumerate(labels) if row["stratum"] == kind]
    results = {name: reduce_choices(values, i) for name, i in panels.items()}
    for name, result in results.items():
        counted = result["unrestricted"]
        original = old["by_checkpoint"][tag][name]
        require(counted["complete_joint"] == original["complete_joint"], "Original complete scores changed")
        require(all(all(value == original["times"][cutoff]["pooled"][k] for k, value in stats.items())
                    for cutoff, stats in counted["pooled"].items()), "Original pooled scores changed")
        require(result["both_typed"]["complete_joint"] == len(panels[name]) and
                select_main(result, "opposite_edition") == 0, "Exact typed control failed")
    parents = {row["parent"] for row in labels}
    omissions = [reduce_choices(values, [i for i, row in enumerate(labels) if row["parent"] != parent])
                 for parent in sorted(parents)]
    gains = {}
    for mode in MODES[1:]:
        def difference(result):
            return select_main(result, mode) - select_main(result, "unrestricted")

        others = [difference(result) for result in omissions]
        gains[mode] = {"point": difference(results["all"]), "omit_one_parent_range": [min(others), max(others)]}
    result = {"study": "kam-e203-fixed-scores-typed-edition-mask-v1", "score_seal_sha256": SEAL_PIN,
              "development_decision_sha256": DEV_PIN, "source_sha256": SOURCE_PIN,
              "native_role_access": "original development only", "held_opened": False,
              "original_exact_counts_reproduced": True, "industry_parent_count": len(parents),
              "pooled_joint_gain_descriptive": gains, "counts": results}
    print(write(args.output, result, sync=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "source", "gold", "dev-decision", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    main(parser.parse_args())
