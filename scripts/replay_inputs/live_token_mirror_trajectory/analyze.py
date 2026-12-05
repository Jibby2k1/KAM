"""Replay the order sensitivity of held HotpotQA answers across 48 adapters."""

from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

REFERENCE = "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf"
ARMS = ("soft-linear", "soft-silu", "top4-linear", "top4-silu")
SEEDS = (731201, 731211, 731221)
STEPS = (64, 128, 192, 256)
METRICS = ("strict", "center_correct", "positive_center_order_failure", "center", "order_gap", "worst")
BOOTSTRAP_DRAWS = 8192
BOOTSTRAP_SEED = 740699


def read_rows(rows):
    if len(rows) != 384:
        raise ValueError("expected 192 complete mirrored questions")
    roster, margins = [], []
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        if (first["id"] != second["id"] or first["cohort"] != second["cohort"]
                or (first["expected"], second["expected"]) != (0, 1)):
            raise ValueError("inconsistent mirror pair")
        row = (-first["margin"], second["margin"])
        if tuple(value > 0 for value in row) != (first["correct"], second["correct"]):
            raise ValueError("a signed margin does not reproduce its saved decision")
        roster.append((first["id"], first["cohort"]))
        margins.append(row)
    if len({key for key, _ in roster}) != 192:
        raise ValueError("duplicate mirrored question")
    result = np.asarray(margins, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite margin")
    return tuple(roster), result


def source(path):
    packed = path.read_bytes()
    if sha256(packed).hexdigest() != REFERENCE:
        raise ValueError("frozen historical outcome archive changed")
    raw = json.loads(gzip.decompress(packed))
    untouched = raw["eval-0-pretrained"]["checkpoints"]["0"]
    roster, stock = read_rows(untouched["retrieval"])
    arms = {}
    checked = set()
    pairing = {}
    expected_names = {f"{kind}-{seed}-{arm}" for kind in ("train", "eval") for seed in SEEDS for arm in ARMS}
    if set(raw) != expected_names | {"eval-0-pretrained"}:
        raise ValueError("historical fit or evaluation receipt missing")
    for arm in ARMS:
        arms[arm] = {}
        for step in STEPS:
            fits = []
            for seed in SEEDS:
                train = raw[f"train-{seed}-{arm}"]
                scored = raw[f"eval-{seed}-{arm}"]
                identity = train["identity"]
                if ((identity["seed"], identity["arm"], identity["parameters"]) != (seed, arm, 2170880)
                        or any(scored[key] != identity[key] for key in ("seed", "arm", "model", "revision", "gpu"))
                        or tuple(row["step"] for row in train["history"]) != STEPS
                        or set(scored["checkpoints"]) != set(map(str, STEPS))):
                    raise ValueError("trained adapter pairing or age changed")
                shared = {key: value for key, value in identity.items() if key != "arm"}
                if (pairing.setdefault(seed, shared) != shared or identity["tokens_per_step"] != 4096
                        or scored["input_manifest_sha256"] != raw["eval-0-pretrained"]["input_manifest_sha256"]):
                    raise ValueError("fits do not share initial state, exposure and held input")
                state = scored["checkpoints"][str(step)]
                pin = next(row["adapter_sha256"] for row in train["history"] if row["step"] == step)
                if state["adapter_sha256"] != pin or pin in checked:
                    raise ValueError("training and scoring checkpoint identity differ")
                checked.add(pin)
                paired, margins = read_rows(state["retrieval"])
                if paired != roster:
                    raise ValueError("held question cohort or order changed")
                fits.append(margins)
            arms[arm][step] = np.stack(fits)
    cohorts = np.asarray([cohort for _, cohort in roster])
    if set(cohorts) != {"linked", "unlinked"} or sum(cohorts == "linked") != 96:
        raise ValueError("historical 96/96 cohort split changed")
    return cohorts, stock[None], arms


def features(margins):
    left, right = np.moveaxis(margins, -1, 0)
    center, order = (left+right)/2, abs(left-right)/2
    strict = (left > 0) & (right > 0)
    center_correct = center > 0
    order_failure = center_correct & ~strict
    if not (np.array_equal(strict, center > order)
            and np.array_equal(strict, center_correct & ~order_failure)
            and np.array_equal(np.minimum(left, right), center-order)):
        raise ValueError("stored margins failed exact reflected-choice identities")
    return np.stack([strict, center_correct, order_failure, center, order, center-order], axis=-1)


def change_components(first, second):
    """Split a threshold change symmetrically over two arithmetic substitutions."""
    base, new = first[..., 0], second[..., 0]
    center_only = (second[..., 3] > first[..., 4]).astype(float)
    order_only = (first[..., 3] > second[..., 4]).astype(float)
    center = (center_only-base + new-order_only)/2
    order = (order_only-base + new-center_only)/2
    if not np.array_equal(center+order, new-base):
        raise ValueError("threshold bookkeeping failed exact recomposition")
    return np.stack((center, order), axis=-1)


def paired(values, sample, names):
    by_question = values.mean(axis=0)
    mean = by_question.mean(axis=0)
    draws = by_question[sample].mean(axis=1)
    bounds = np.quantile(draws, (.025, .975), axis=0)
    return {name: {"estimate": float(mean[i]), "ci95": bounds[:, i].tolist(),
                   "by_seed": values.mean(axis=1)[:, i].tolist()} for i, name in enumerate(names)}


def pool(stock, trajectories, select, seed):
    baseline = features(stock[:, select])
    fits = {arm: {step: features(scores[:, select]) for step, scores in ages.items()}
            for arm, ages in trajectories.items()}
    n = len(select)
    sample = np.random.Generator(np.random.PCG64(seed)).integers(n, size=(BOOTSTRAP_DRAWS, n))
    report = {"questions": n, "untouched": dict(zip(METRICS, baseline.mean(axis=(0, 1)).tolist(), strict=True)),
              "checkpoint_means": {}, "versus_untouched": {}, "late_minus_early": {}, "silu_minus_linear": {}}
    for arm, ages in fits.items():
        report["checkpoint_means"][arm] = {
            step: dict(zip(METRICS, values.mean(axis=(0, 1)).tolist(), strict=True)) for step, values in ages.items()
        }
        for target, first, second in (("versus_untouched", baseline, ages[256]),
                                      ("late_minus_early", ages[64], ages[256])):
            stats = np.concatenate((second-first, change_components(first, second)), axis=-1)
            report[target][arm] = paired(stats, sample, (*METRICS, "center_bookkeeping", "order_bookkeeping"))
    for policy in ("soft", "top4"):
        report["silu_minus_linear"][policy] = {
            step: paired(fits[f"{policy}-silu"][step] - fits[f"{policy}-linear"][step], sample, METRICS)
            for step in STEPS
        }
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    cohorts, stock, trajectory = source(args.archive)
    panels = {"all": np.arange(len(cohorts)), "linked": np.flatnonzero(cohorts == "linked"),
              "unlinked": np.flatnonzero(cohorts == "unlinked")}
    report = {"archive_sha256": REFERENCE, "study": "kam-live-token-mirror-trajectory-v1", "seeds": SEEDS,
              "steps": STEPS, "fixed_fit_question_bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
              "panels": {name: pool(stock, trajectory, select, BOOTSTRAP_SEED+i)
                         for i, (name, select) in enumerate(panels.items())}}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
