"""Reduce archived native 2Wiki scores to aggregate site and connectivity views."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
import os
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

import native_contract as spec
import owner_admission as admission
from reduce_native_forward import admit_all_tapes, admit_handoffs, owner_masks, rank_words

CUTS = np.arange(81) / 40
EDGES = np.linspace(0, 1, 9)
BOOTSTRAP_DRAWS = 10_000
RANDOM_SEED = 740853
SUBSETS = 32


def profiles(tape, orientation, masks):
    offsets = tape["offsets"]
    rows = []
    for begin, end, (gold, _, null) in zip(offsets[:-1], offsets[1:], masks, strict=True):
        flat = tape["scores"][begin:end].reshape(end - begin, -1)
        rows.append([rank_words(flat[gold, slot:slot+1], flat[null, slot:slot+1])[0]
                     for slot in range(flat.shape[1])])
    values = np.asarray(rows).reshape(-1, 2, len(spec.LAYERS), spec.HEADS).mean(axis=1)
    raw = tape["logits"].astype(np.float64)
    margin = (raw[:, 1] - raw[:, 0]) * (2 * orientation - 1)
    return values, (margin.reshape(-1, 2) > 0).all(axis=1)


def tree_join(distances):
    return linkage(squareform(distances, checks=False), method="single")[:, 2]


def connectivity(values, reference, subsets):
    distances = squareform(pdist(values) / reference)
    joins = tree_join(distances)
    curve = (len(values) - np.searchsorted(joins, CUTS, side="right")) / len(values)
    subset_medians = [np.median(tree_join(distances[np.ix_(ids, ids)])) for ids in subsets]
    return {"components_per_family": curve.tolist(),
            "median_normalized_join": float(np.median(joins)),
            "subset_median_range": [float(min(subset_medians)), float(max(subset_medians))]}


def density(values):
    early = values[:, :2, :].mean(axis=(1, 2))
    late = values[:, 2:, :].mean(axis=(1, 2))
    histogram = np.histogram2d(early, late, bins=EDGES)[0].astype(int)
    return [[int(v) if v >= 5 else None for v in row] for row in histogram]


def evaluate(array, strict, cohorts, original):
    summaries = {}
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    for cohort in ("unlinked", "linked"):
        member = cohorts == cohort
        n = int(member.sum())
        baseline = original["statistics"][cohort]
        values = array[..., member, :, :]
        behavior = strict[..., member]
        spec.require(n == baseline["families"], "native held cohort changed")
        subsets = [np.sort(rng.choice(n, size=int(.8 * n), replace=False)) for _ in range(SUBSETS)]
        trajectories = {}
        for fit_index, seed in enumerate(spec.SEEDS):
            by_arm = {}
            reference = float(np.sqrt(np.mean(pdist(values[fit_index, 0, 0].reshape(n, -1)) ** 2)))
            spec.require(np.isfinite(reference) and reference > 0, "native reference distance degenerated")
            for arm_index, arm in enumerate(spec.ARMS):
                by_age = {}
                for age_index, age in enumerate(spec.AGES):
                    panel = values[fit_index, arm_index, age_index]
                    stock = baseline["trajectories"][str(seed)][arm][str(age)]
                    spec.require(abs(float(panel.mean()) - stock["gold_vs_null_auc"]) < 1e-13
                                 and int(behavior[fit_index, arm_index, age_index].sum())
                                 == stock["strict_both_order_correct_families"],
                                 "new head profiles do not reproduce the original released metrics")
                    by_age[str(age)] = {"site_mean": panel.mean(axis=0).tolist(),
                                       "connectivity": connectivity(panel.reshape(n, -1), reference, subsets)}
                    if fit_index == 0 and age_index in (0, len(spec.AGES) - 1):
                        by_age[str(age)]["density_counts_min_five"] = density(panel)
                by_arm[arm] = by_age
            trajectories[str(seed)] = {"rms_reference": reference, "arms": by_arm}
        change = (values[:, 1, -1] - values[:, 1, 0]) - (values[:, 0, -1] - values[:, 0, 0])
        pooled = change.mean(axis=0)
        draws = rng.integers(n, size=(BOOTSTRAP_DRAWS, n))
        samples = np.concatenate([pooled[block].mean(axis=1) for block in np.array_split(draws, 40)])
        limits = np.quantile(samples, [.025, .975], axis=0)
        summaries[cohort] = {"families": n, "trajectories": trajectories,
                             "endpoint_pair_change": {"mean": pooled.mean(axis=0).tolist(),
                                                      "pointwise_95": np.moveaxis(limits, 0, -1).tolist(),
                                                      "by_fixed_fit": change.mean(axis=1).tolist()}}
    return summaries


def run(args):
    for directory in (args.owner, args.scored, args.panels, args.out.parent):
        spec.owner_dir(directory)
    source = args.scored / "SOURCE.sha256"
    spec.signed(source, admission.NATIVE_SOURCE_SHA256, bytes_out=False)
    for name, pin in (("native_contract.py", admission.CONTRACT_SHA256),
                      ("reduce_native_forward.py", admission.REDUCER_SHA256)):
        spec.signed(args.owner / name, pin, bytes_out=False)
    authority = spec.fit_authority(args.owner / "fit-authority.json")
    spec.check_protocol(args.owner, args.owner / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    initial = spec.read_json(args.original, args.original_sha)
    assert initial["study"] == spec.RESULT and initial["private_rows_exported"] is False
    execution = spec.read_json(args.execution, args.execution_sha)
    assert execution["result_sha256"] == args.original_sha and execution["owner_records_exported"] is False
    asserted = admission.claims([(str(seed), execution["fits"][str(seed)]["job_id_raw"],
                                  execution["fits"][str(seed)]["terminal_sha256"]) for seed in spec.SEEDS])
    fit_args = []
    for fit, job, terminal, full, projected in admission.collect_jobs(args.scored, asserted):
        entry = execution["fits"][str(fit.seed)]
        assert (admission.pin(full), admission.pin(projected)) == (entry["exact_accounting_row_sha256"],
                                                                   entry["reducer_accounting_row_sha256"])
        path = args.out.parent / f"{fit.seed}.accounting.txt"
        admission.write_bytes(path, projected)
        fit_args.append((str(fit.seed), str(args.scored / f"twowiki-native-{fit.seed}"),
                         terminal, job, str(path), admission.pin(projected)))
    bundle, replica = args.panels / "run-1", args.panels / "run-2"
    handoff, wire, widths = admit_handoffs(bundle, replica, admission.HANDOFF_SHA256)
    tapes, _ = admit_all_tapes(fit_args, handoff, wire, widths, authority, spec.NATIVE_PROTOCOL_SHA256,
                               admission.NATIVE_SOURCE_SHA256)
    cohorts, orientation, masks = owner_masks(bundle, replica, handoff, wire)
    shape = (len(spec.SEEDS), len(spec.ARMS), len(spec.AGES), len(cohorts))
    scores = np.empty(shape + (len(spec.LAYERS), spec.HEADS))
    strict = np.empty(shape, dtype=bool)
    for f, seed in enumerate(spec.SEEDS):
        for a, arm in enumerate(spec.ARMS):
            for t, age in enumerate(spec.AGES):
                scores[f, a, t], strict[f, a, t] = profiles(tapes.pop((seed, arm, age)), orientation, masks)
    result = {"study": "kam-2wiki-native-head-geometry-v1", "original_result": args.original_sha,
              "original_execution": args.execution_sha, "private_rows_exported": False,
              "verified_stock_cells": int(np.prod(shape[:3])) * len(set(cohorts)),
              "seeds": spec.SEEDS, "arms": spec.ARMS, "ages": spec.AGES, "layers": spec.LAYERS,
              "radii": CUTS.tolist(), "density_edges": EDGES.tolist(),
              "bootstrap_draws": BOOTSTRAP_DRAWS, "seed": RANDOM_SEED, "subsets": SUBSETS,
              "cohorts": evaluate(scores, strict, cohorts, initial)}
    spec.write_once(args.out, result)
    with args.out.open("rb") as handle:
        print(file_digest(handle, "sha256").hexdigest())


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("out", "owner", "scored", "panels", "original", "execution"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("original-sha", "execution-sha"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
