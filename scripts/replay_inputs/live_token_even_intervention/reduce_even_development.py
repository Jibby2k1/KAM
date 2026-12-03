"""Reduce the archived-input SiLU interventions to fixed-fit aggregates."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


SCHEMA = "kam-live-token-even-development-v1"
SEEDS = (731201, 731211, 731221)
AGES = (64, 256)
MODES = ("stock", "odd", "amplify")
DRAWS = 10_000


def scores(group):
    retrieval, pg19 = group["retrieval"], group["pg19"]
    if len(retrieval) != 384 or len(pg19) != 24 or any(len(book["nll"]) != 8 for book in pg19):
        raise ValueError("source question or book denominator changed")
    roster, margins, correct = [], [], []
    for first, second in zip(retrieval[::2], retrieval[1::2], strict=True):
        if ((first["id"], first["cohort"]) != (second["id"], second["cohort"])
                or (first["expected"], second["expected"]) != (0, 1)):
            raise ValueError("a source question lost its original mirrored pair")
        margin = [(2 * item["expected"] - 1) * item["margin"] for item in (first, second)]
        if any(item["correct"] != (value > 0) for item, value in zip((first, second), margin, strict=True)):
            raise ValueError("an archived retrieval flag differed from its signed margin")
        roster.append((first["id"], first["cohort"]))
        margins.append(sum(margin) / 2)
        correct.append(int(all(value > 0 for value in margin)))
    titles = tuple(book["id"] for book in pg19)
    if len(set(titles)) != 24 or len({row[0] for row in roster}) != 192:
        raise ValueError("source book or question duplicated")
    values = {"oriented_margin": np.array(margins), "strict_retrieval": np.array(correct),
              "book_nll": np.asarray([book["nll"] for book in pg19], dtype=np.float64).mean(axis=1)}
    if not all(np.isfinite(series).all() for series in values.values()):
        raise ValueError("nonfinite model score")
    return (tuple(roster), titles), values


def mean_interval(values, samples):
    by_source = values.mean(axis=0)
    interval = np.quantile(by_source[samples].mean(axis=1), (0.025, 0.975))
    return {"mean": float(by_source.mean()), "pointwise_95": interval.tolist(),
            "mean_by_seed": values.mean(axis=1).tolist()}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    stage = parser.parse_args().stage
    if stage.stat().st_mode & 0o777 != 0o700:
        raise ValueError("owner-only evaluation stage required")
    tapes, digests = [], []
    for seed in SEEDS:
        path = stage / f"even-{seed}.private.json"
        if path.is_symlink() or path.stat().st_mode & 0o777 != 0o600:
            raise ValueError("owner-only prediction tape required")
        raw = path.read_bytes()
        record = json.loads(raw)
        if (record["study"] != SCHEMA or record["arm"] != "top4-silu" or record["seed"] != seed
                or record["layer"] != 23 or record["stock_words_exact"] is not True
                or set(record["ages"]) != set(map(str, AGES)) or not str(record["job"]).isdecimal()):
            raise ValueError("native prediction tape did not match the fixed comparison")
        tapes.append(record)
        digests.append(sha256(raw).hexdigest())
    if len({tape["input_manifest_sha256"] for tape in tapes}) != 1:
        raise ValueError("fit input commitments differ")

    roster = None
    pairs, dose = {}, {}
    rng = np.random.default_rng(943016)
    samples = {count: rng.integers(count, size=(DRAWS, count)) for count in (24, 192)}
    deltas = {}
    for age in map(str, AGES):
        pairs[age], dose[age], deltas[age] = {}, {}, {}
        arrays = {}
        for mode in MODES:
            if any(set(tape["ages"][age]["modes"]) != set(MODES) for tape in tapes):
                raise ValueError("native intervention arm missing")
            rows = [tape["ages"][age]["modes"][mode] for tape in tapes]
            lists = {}
            for row in rows:
                sources, measures = scores(row["scores"])
                if roster is not None and sources != roster:
                    raise ValueError("native interventions used mismatched source components")
                roster = sources
                for name, values in measures.items():
                    lists.setdefault(name, []).append(values)
            arrays[mode] = {name: np.stack(values) for name, values in lists.items()}
            dose[age][mode] = [row["dose"] for row in rows]
        for mode in ("odd", "amplify"):
            deltas[age][mode] = {name: values - arrays["stock"][name] for name, values in arrays[mode].items()}
        for mode, values in arrays.items():
            pairs[age][mode] = {name: {"level": mean_interval(value, samples[value.shape[1]])}
                                for name, value in values.items()}
            if mode != "stock":
                for name, value in deltas[age][mode].items():
                    pairs[age][mode][name]["relative_to_stock"] = mean_interval(value, samples[value.shape[1]])

    early, late = map(str, AGES)
    interaction = {mode: {name: mean_interval(value - deltas[early][mode][name], samples[value.shape[1]])
                          for name, value in values.items()} for mode, values in deltas[late].items()}
    with (stage / "even-development.safe.json").open("x") as handle:
        json.dump({"study": SCHEMA, "seeds": SEEDS, "stock_words_exact": True, "jobs": [tape["job"] for tape in tapes],
                   "source_counts": {"questions": 192, "books": 24}, "age_results": pairs,
                   "late_minus_early_effect_from_stock": interaction, "dose_by_seed": dose,
                   "question_or_book_bootstrap_draws": DRAWS, "private_tape_sha256": digests},
                  handle, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
