"""Pool the owner-local oracle tapes by paired question families."""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("flash", "protected", "oracle", "sham", "dense_value_oracle", "dense_value_sham_same_route")
CONTRASTS = {
    "gold_address_over_stock": ("oracle", "protected"),
    "gold_address_over_sham": ("oracle", "sham"),
    "gold_value_over_oracle_address": ("dense_value_oracle", "oracle"),
    "gold_value_over_value_sham": ("dense_value_oracle", "dense_value_sham_same_route"),
}
METRICS = ("both_orders_correct", "signed_margin", "binary_nll")
MATCHED_DIAGNOSTICS = ("matched_value_head_rows", "unmatched_value_head_rows", "paired_value_blocks",
                       "changed_head_writes", "head_write_delta_l2_mean", "head_write_delta_l2_max",
                       "head_write_delta_linf_max", "head_writes_evaluated", "gold_hits_before",
                       "gold_insertions", "matched_foil_insertions")
SEEDS = (731201, 731211, 731221)
MINIMUM_QUESTIONS = 80
MINIMUM_FLASH = .5
PRACTICAL_GAIN = .05


def scores(margins):
    array = np.asarray(margins, dtype=np.float64)
    if array.shape[-1] != 2 or not np.isfinite(array).all():
        raise ValueError("both finite choice margins are required")
    return np.stack(((array > 0).all(axis=-1), array.mean(axis=-1),
                     np.logaddexp(0, -array).mean(axis=-1)), axis=-1)


def paired_interval(values, families, draw):
    totals = np.zeros((draw.shape[1], values.shape[1]))
    np.add.at(totals, families, values)
    sizes = np.bincount(families, minlength=draw.shape[1])
    bootstrap = totals[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None]
    return np.quantile(bootstrap, [.025, .975], axis=0).T.tolist()


def summarize(tapes, *, diagnostic=False):
    seed_order = tuple(tape["seed"] for tape in tapes)
    expected_seeds = (SEEDS[0],) if diagnostic else SEEDS
    if seed_order != expected_seeds:
        raise ValueError("unexpected frozen checkpoint seed roster")
    signature = {(tape["protocol"], tape["input_sha256"], tape["model"], tape["layer"], tape["cohort"],
                  tape["planned"]) for tape in tapes}
    if len(signature) != 1 or signature.pop()[-2] != ("pilot" if diagnostic else "held"):
        raise ValueError("inconsistent frozen source or evaluation cohort")
    indexed = []
    for tape in tapes:
        mapping = {item["id"]: item for item in tape["records"]}
        missing = set(tape["unavailable"])
        if (len(mapping) != len(tape["records"]) or len(missing) != len(tape["unavailable"])
                or set(mapping) & missing or len(mapping) + len(missing) != tape["planned"]):
            raise ValueError("unexpected question coverage")
        if indexed and set(mapping) | missing != roster:
            raise ValueError("each checkpoint must attempt the same planned question IDs")
        roster = set(mapping) | missing
        indexed.append(mapping)
    common = sorted(set.intersection(*(set(part) for part in indexed)))
    if not common:
        raise ValueError("no common eligible question")
    family = []
    for key in common:
        references = {(part[key]["family"], part[key]["linked"]) for part in indexed}
        if len(references) != 1:
            raise ValueError("inconsistent pairing metadata")
        family.append(references.pop()[0])
    names, family_idx = np.unique(family, return_inverse=True)
    draw = np.random.default_rng(782531).integers(len(names), size=(20_000, len(names)))

    tables = {}
    for arm in ARMS:
        tables[arm] = scores([[part[key]["margins"][arm] for key in common] for part in indexed])
    contrasts = {}
    for name, (target, control) in CONTRASTS.items():
        delta = tables[target] - tables[control]
        by_question = delta.mean(axis=0)
        contrasts[name] = {
            "mean": dict(zip(METRICS, by_question.mean(axis=0).tolist(), strict=True)),
            "paired_95_interval": dict(zip(METRICS, paired_interval(by_question, family_idx, draw), strict=True)),
            "per_seed_exact_gain": delta[:, :, 0].mean(axis=1).tolist(),
        }
    arm_means = {arm: dict(zip(METRICS, table.mean(axis=(0, 1)).tolist(), strict=True))
                 for arm, table in tables.items()}
    arm_by_seed = {arm: [dict(zip(METRICS, row, strict=True)) for row in table.mean(axis=1).tolist()]
                   for arm, table in tables.items()}
    diagnostics = {}
    for arm in ARMS[2:]:
        samples = [part[key]["audits"][arm] for part in indexed for key in common]
        diagnostics[arm] = {field: float(np.mean([item[field] for item in samples]))
                            for field in MATCHED_DIAGNOSTICS if all(field in item for item in samples)}
    value_controls = [contrasts[name] for name in ("gold_value_over_oracle_address", "gold_value_over_value_sham")]
    gold_dose = diagnostics["dense_value_oracle"]
    sham_dose = diagnostics["dense_value_sham_same_route"]
    paired_fields = ("matched_value_head_rows", "unmatched_value_head_rows", "paired_value_blocks")
    matching = all(part[key]["audits"]["dense_value_oracle"][field]
                   == part[key]["audits"]["dense_value_sham_same_route"][field]
                   for part in indexed for key in common for field in paired_fields)
    value_eligible = (matching and gold_dose["matched_value_head_rows"] > 0
                      and min(gold_dose["changed_head_writes"], sham_dose["changed_head_writes"]) > 0)
    gains_by_seed = zip(*(item["per_seed_exact_gain"] for item in value_controls), strict=True)
    consistent_seeds = [seed for seed, gains in zip(seed_order, gains_by_seed, strict=True)
                        if all(gain > 0 for gain in gains)]
    value_gate = (not diagnostic and len(common) >= MINIMUM_QUESTIONS
                  and arm_means["flash"]["both_orders_correct"] >= MINIMUM_FLASH and value_eligible
                  and len(consistent_seeds) >= 2
                  and all(item["mean"]["both_orders_correct"] >= PRACTICAL_GAIN
                          and item["paired_95_interval"]["both_orders_correct"][0] > 0
                          for item in value_controls))
    return {"study": tapes[0]["protocol"], "cohort": tapes[0]["cohort"], "input_sha256": tapes[0]["input_sha256"],
            "layer": tapes[0]["layer"], "model": tapes[0]["model"], "seeds": list(seed_order),
            "adapter_sha256_by_seed": {str(tape["seed"]): tape["adapter_sha256"] for tape in tapes},
            "jobs": [tape["job_id"] for tape in tapes], "planned_per_seed": tapes[0]["planned"],
            "eligible_by_seed": [len(part) for part in indexed], "common_questions": len(common),
            "common_families": len(names), "arm_means": arm_means, "arm_by_seed": arm_by_seed,
            "contrasts": contrasts, "seeds_positive_against_both_value_controls": consistent_seeds,
            "mean_intervention_diagnostics": diagnostics, "value_gate_pass": value_gate,
            "gate": {"minimum_common_questions": MINIMUM_QUESTIONS, "minimum_flash_both": MINIMUM_FLASH,
                     "minimum_both_gain": PRACTICAL_GAIN, "require_both_contrasts": True,
                     "minimum_positive_seeds": 2},
            "outcomes": "mirrored two-choice accuracy, signed logit margin, and two-option gold NLL",
            "intervals": "20,000 paired source-family resamples with the three measured seeds fixed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("inputs", nargs=3, type=Path)
    args = parser.parse_args()
    import os
    os.umask(0o077)
    if args.out.parent.stat().st_mode & 0o077:
        raise ValueError("refusing output in a nonprivate directory")
    tapes = [json.loads(path.read_text()) for path in args.inputs]
    result = summarize(tapes)
    with args.out.open("x") as file:
        json.dump(result, file, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
