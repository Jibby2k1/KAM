"""Calibrate same-article evidence rank using sealed archived scores and sparse masks."""

from argparse import ArgumentParser
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile

import numpy as np

import reduce_development_geometry as base


STUDY = "kam-hotpot-forward-development-same-article-null-calibration-v1"
MASK_STUDY = "kam-hotpot-forward-development-same-article-null-v1"
PROTOCOL_SHA256 = "6efd50094ebd9c75ecd7c320f5c388aae6e7d436974a1189e5c9b97957f1b00d"
BASE_REDUCER_SHA256 = "cbbc06886045ba856c60996aa3b5301b296ebdfd1c230e2af025d84f195e0d38"
ORIGINAL_SAFE_SHA256 = "2f563f6c34d0495e6d257c031623a6d16693fba2f8e2d97b8e0eb8c8ebf1dfb0"
ORIGINAL_MASK_SHA256 = "44c4eab4833256ffc2bbb7ca54983e229cc9a24a80a40bad37c8376819ed04bd"
NULL_CODE_SHA256 = "20ded91b2a366ea2d8eff32e56de7c7f00a61b32f58d89b0afafa098f6e75bae"
MEASURES = ("direct_gold_vs_null_auc", "gold_vs_common_foil_auc", "null_vs_common_foil_auc", "common_foil_auc_difference",
            "gold_shortlist_hit_fraction", "null_shortlist_hit_fraction", "shortlist_hit_difference")
SAFE, PRIVATE = "development-null.safe.json", "development-null.private.json"
TARGETS_PP = (.10, .25, .50)
EMPTY_MASK = (np.empty(0, dtype=np.int64),) * 2


def admit_null_rows(data, pairs, strata, old_masks, old_admitted, tape, summary):
    base.require(set(tape) == {"study", "records"} and tape["study"] == MASK_STUDY
                 and type(tape["records"]) is list and len(tape["records"]) == len(data), "wrong private null tape shape")
    masks = []
    for ordinal, (source, original, row) in enumerate(zip(data, old_masks, tape["records"], strict=True)):
        ids = source["ids"]
        base.require(set(row) == {"ordinal", "token_count", "token_sha256", "null"}
                     and type(row["ordinal"]) is int and row["ordinal"] == ordinal
                     and type(row["token_count"]) is int and row["token_count"] == len(ids)
                     and row["token_sha256"] == base.token_sha256(ids), "null ordinal or original token words changed")
        indices = row["null"]
        base.require(type(indices) is list and all(type(i) is int and 0 <= i < len(ids) - 1 for i in indices)
                     and indices == sorted(set(indices)) and (not indices or len(indices) >= base.MIN_TOKENS)
                     and all(set(indices).isdisjoint(item) for item in original), "null mask is invalid or overlaps original spans")
        masks.append(np.asarray(indices, dtype=np.int64))
    admitted = np.array([bool(masks[a].size) for a, _ in pairs])
    base.require(np.all(admitted <= old_admitted), "nulls were found outside the original span-admitted families")
    for (a, b), keep in zip(pairs, admitted, strict=True):
        base.require(keep == bool(masks[b].size), "null admission differs between original answer orders")
        base.require([data[a]["ids"][i] for i in masks[a]] == [data[b]["ids"][i] for i in masks[b]],
                     "null spans carry different represented token words between mirrored orders")
    scopes = {"all": np.ones(len(strata), dtype=bool), **{name: strata == name for name in base.STRATA}}
    base.require(set(summary) == set(scopes), "null source coverage omitted a fixed stratum")
    for name, scope in scopes.items():
        row = summary[name]
        n = int(np.count_nonzero(scope & admitted))
        n_old = int(np.count_nonzero(scope & old_admitted))
        base.require((row["families"], row["original_span_admitted"], row["matched_null"], row["no_matched_null"])
                     == (int(scope.sum()), n_old, n, n_old - n), "null source coverage disagrees with sealed indices")
        sizes = row["gaps"]["null_tokens"]
        if n:
            expected = np.mean([masks[i].size for i in pairs[scope & admitted, 0]])
            base.require(sizes["count"] == n and math.isclose(sizes["mean"], expected, abs_tol=1e-12),
                         "null length aggregate disagrees with sealed indices")
        else:
            base.require(sizes is None, "an empty null stratum acquired a length summary")
    return masks, admitted


def read_null_replicas(first, second, safe_pin, data, pairs, strata, old_masks, admitted):
    for directory in (first, second):
        base.owner_directory(directory)
    base.require(not first.samefile(second) and all(not (first / name).samefile(second / name) for name in (SAFE, PRIVATE)),
                 "independent null replays must use distinct owner roots and files")
    receipt = base.signed(first / SAFE, safe_pin)
    base.require(receipt == base.signed(second / SAFE, safe_pin), "null safe receipts differ between replicas")
    release = json.loads(receipt)
    identities = {"study": MASK_STUDY, "protocol_sha256": PROTOCOL_SHA256, "span_safe_sha256": ORIGINAL_SAFE_SHA256,
                  "span_mask_sha256": ORIGINAL_MASK_SHA256, "span_code_sha256": base.SPAN_CODE_SHA256,
                  "null_code_sha256": NULL_CODE_SHA256, "source_sha256": asdict(base.FROZEN),
                  "questions": len(pairs), "presentations": len(data), "minimum_clean_tokens_per_order": base.MIN_TOKENS,
                  "original_replicas_and_gold_foil_words_exact": True, "admitted_null_mirror_payloads_exact": True,
                  "reused_development_only": True, "held_input_opened": False, "model_scored": False}
    base.require(all(base.safe_equal(release.get(key), value) for key, value in identities.items()),
                 "null safe receipt differs from the frozen source, scope or method")
    private_pin = release["null_mask_sha256"]
    raw = base.signed(first / PRIVATE, private_pin, private=True)
    base.require(raw == base.signed(second / PRIVATE, private_pin, private=True), "private null mask words differ between replicas")
    return (*admit_null_rows(data, pairs, strata, old_masks, admitted, json.loads(raw), release["by_cohort"]), private_pin)


def rank_mean(flat, left, right):
    counts = [base.pair_rank(a, b) for a, b in zip(flat[left].T, flat[right].T, strict=True)]
    wins, ties, compared = np.sum(counts, axis=0)
    base.require(compared > 0, "a retained null observation lost a token comparison group")
    return (wins + .5 * ties) / compared


def view_values(score, top, old_mask, null):
    if not null.size:
        base.geometry_view(score, top, EMPTY_MASK)  # Still verify the represented native top four.
        return np.full(len(MEASURES), np.nan)
    gold, foil = old_mask
    archived = base.geometry_view(score, top, old_mask)
    flat = score.reshape(score.shape[0], -1)
    direct, null_foil = rank_mean(flat, gold, null), rank_mean(flat, null, foil)
    gold_foil, gold_hit = archived[0], archived[2]
    null_hit = np.isin(top, null).any(axis=-1).mean()
    return np.array((direct, gold_foil, null_foil, gold_foil - null_foil, gold_hit, null_hit, gold_hit - null_hit))


def family_values(arrays, widths, prior, pairs, old_masks, null_masks):
    offsets, _ = base.validate_arrays(arrays, widths, prior)
    views = np.stack([view_values(arrays["scores"][a:b], top, old, null) for a, b, top, old, null in
                      zip(offsets[:-1], offsets[1:], arrays["top"], old_masks, null_masks, strict=True)])
    return views[pairs].mean(axis=1)


def sample_sd(values):
    return float(values.std(ddof=1)) if len(values) >= 2 else None


def sample_size(sd):
    if sd is None or not math.isfinite(sd) or sd <= 0:
        return None
    norm = NormalDist()
    z = norm.inv_cdf(.975) + norm.inv_cdf(.80)
    return {f"{target:.2f}": math.ceil((z * sd / (target / 100)) ** 2) for target in TARGETS_PP}


def precision(values, strata, keep, statistics, *, n_draws=base.DRAW_COUNT):
    interaction = base.effect_arrays(values)["endpoint_interaction"][:, :, 0]
    family = interaction.mean(axis=0)
    arm_change = (values[:, :, -1, :, 0] - values[:, :, 0, :, 0]).mean(axis=0)
    draws = base.draw_indices(strata, keep, base.DRAW_SEED, n_draws)
    subsets = {"all": keep, **{label: keep & (strata == label) for label in base.STRATA}}
    result = {}
    for label, mask in subsets.items():
        n = int(mask.sum())
        cols = family[mask]
        if not n:
            result[label] = {"families": 0, "empirical_family_sd": None, "hypothetical_required_families": None}
            continue
        variance_sd = sample_sd(cols)
        effective_sd = variance_sd
        stratum_counts = {cohort: int(np.count_nonzero(mask & (strata == cohort))) for cohort in base.STRATA}
        if label == "all":
            per_stratum = [(int(np.count_nonzero(mask & (strata == cohort))) / n,
                            sample_sd(family[mask & (strata == cohort)])) for cohort in base.STRATA]
            effective_sd = (math.sqrt(sum(weight * sd**2 for weight, sd in per_stratum if weight))
                            if all(weight == 0 or sd is not None for weight, sd in per_stratum) else None)
        measured = statistics[label]["contrasts"]["endpoint_interaction"]
        sampled = np.concatenate([arm_change[:, batch].mean(axis=-1) for batch in np.array_split(draws[label], 40)
                                  if len(batch)], axis=1)
        intervals = np.quantile(sampled, (.025, .975), axis=1).T
        arm_intervals = {arm: {"mean": float(arm_change[i, mask].mean()),
                               "paired_family_95_interval": intervals[i].tolist()}
                         for i, arm in enumerate(base.ARMS)}
        result[label] = {"families": n, "counts_by_stratum": stratum_counts,
                         "empirical_family_sd": variance_sd, "empirical_family_variance": None if variance_sd is None else variance_sd**2,
                         "effective_family_sd_for_fixed_mix": effective_sd,
                         "hypothetical_required_families": sample_size(effective_sd),
                         "observed_pointwise_family_95": measured["paired_fits_mean"][MEASURES[0]],
                         "direct_rank_change_256_minus_64_by_arm": arm_intervals,
                         "per_fit_family_difference": {str(seed): {"mean_interaction": float(interaction[i, mask].mean()),
                                                                   "empirical_family_sd": sample_sd(interaction[i, mask])}
                                                       for i, seed in enumerate(base.SEEDS)}}
    return result


def reduce(args):
    base.signed(Path(base.__file__), BASE_REDUCER_SHA256)
    protocol, protocol_pin = args.protocol
    base.require(protocol_pin == PROTOCOL_SHA256, "wrong committed null calibration protocol")
    base.signed(Path(protocol), PROTOCOL_SHA256)
    manifest, manifest_pin = args.source_manifest
    base.signed(Path(manifest), manifest_pin)
    canary = json.loads(base.signed(args.canary, base.CANARY_SHA256))
    base.require(canary["job"] == base.CANARY_JOB and canary["inputs_sha256"] == base.FROZEN.inputs
                 and canary["raw_option_words_exact_off_on"] is True, "wrong frozen original native canary")
    data = json.loads(base.signed(args.inputs, base.FROZEN.inputs))["retrieval"]
    pairs, strata = base.roster(data)
    widths = [len(row["ids"]) for row in data]
    base.require(canary["canary_width_extremes"] == [min(widths), max(widths)], "canary widths differ from the original roster")
    span_dir, span_pin = args.span_bundle
    base.require(span_pin == ORIGINAL_SAFE_SHA256, "original span receipt differs from the registered authority")
    (masks, original_admitted), mask_pin = base.read_span_replicas(Path(span_dir), args.span_replay, span_pin, data, pairs, strata)
    base.require(mask_pin == ORIGINAL_MASK_SHA256 and int(original_admitted.sum()) == 188, "original span roster differs")
    null_dir, null_pin = args.null_bundle
    nulls, selected, private_pin = read_null_replicas(Path(null_dir), args.null_replay, null_pin, data, pairs, strata,
                                                    masks, original_admitted)
    archive = json.loads(gzip.decompress(base.signed(args.archive, base.ARCHIVE_SHA256)))
    references, jobs, tapes_by_fit = {}, {base.CANARY_JOB}, {}
    for seed_text, directory, stamp, job in args.fit:
        seed, path = int(seed_text), Path(directory)
        base.require(seed in base.SEEDS and seed not in references and job not in jobs
                     and path.name == f"forward-geometry-dev-{seed}", "expected all three distinct frozen fit receipts")
        base.owner_directory(path)
        receipt = json.loads(base.signed(path / "receipt.safe.json", stamp))
        tapes_by_fit[seed] = path, base.admit_report(receipt, seed, job, widths, canary["native_precision"], manifest_pin, data, archive)
        references[seed] = {"job": job, "sha256": stamp}
        jobs.add(job)
    base.require(set(references) == set(base.SEEDS), "all original archived fits must be present")
    values = np.empty((len(base.SEEDS), len(base.ARMS), len(base.AGES), len(pairs), len(MEASURES)), dtype=np.float64)
    for s, seed in enumerate(base.SEEDS):
        path, tapes = tapes_by_fit[seed]
        for a, arm in enumerate(base.ARMS):
            for t, age in enumerate(base.AGES):
                stamp, prior = tapes[arm, age]
                arrays = base.read_tape(path / f"{arm}-{age}.private.npz", stamp)
                values[s, a, t] = family_values(arrays, widths, prior, pairs, masks, nulls)
    base.require(np.array_equal(np.isfinite(values).all(axis=(0, 1, 2, 4)), selected), "null inclusion changed over fits or ages")
    statistics = base.stats(values, strata, selected, MEASURES)
    return {"study": STUDY, "protocol_sha256": PROTOCOL_SHA256, "archive_sha256": base.ARCHIVE_SHA256,
            "inputs_sha256": base.FROZEN.inputs, "source_manifest_sha256": manifest_pin,
            "span_safe_sha256": span_pin, "span_mask_sha256": mask_pin, "null_safe_sha256": null_pin,
            "null_mask_sha256": private_pin, "independent_null_replicas_exact": True, "original_archive_margin_words_exact": True,
            "original_native_top_four_exact": True, "native_canary_sha256": base.CANARY_SHA256, "fits": references,
            "ages": base.AGES, "arms": base.ARMS, "layer_indices": base.LAYERS, "head_count": base.HEADS,
            "registered_families": len(pairs), "original_span_admitted_families": int(original_admitted.sum()),
            "null_admitted_families": int(selected.sum()), "bootstrap": {"draws": base.DRAW_COUNT, "pcg64_seed": base.DRAW_SEED,
                "unit": "paired whole family at fixed linked and unlinked counts", "interval": "pointwise 95% percentile"},
            "variance_and_planning": {"estimand": "direct gold–null AUC: SiLU change 64–256 minus linear change 64–256",
                "units": "probability units except target effects in percentage points", "alpha_two_sided": .05, "power": .80,
                "target_effect_pp": TARGETS_PP, "scope": "normal approximation conditional on archived family variance and mix",
                "by_cohort": precision(values, strata, selected, statistics)},
            "statistics": statistics, "scope": "reused archived HotpotQA development only",
            "new_inference_run": False, "held_input_opened": False, "case_records_exported": False}


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("inputs", "archive", "canary", "span-replay", "null-replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, kind in (("span-bundle", "DIR"), ("null-bundle", "DIR"), ("source-manifest", "FILE"), ("protocol", "FILE")):
        parser.add_argument("--" + name, nargs=2, metavar=(kind, "SHA256"), required=True)
    parser.add_argument("--fit", nargs=4, metavar=("SEED", "DIR", "RECEIPT_SHA", "JOB"), action="append", required=True)
    args = parser.parse_args()
    try:
        result = reduce(args)
        with NamedTemporaryFile(dir=args.out.parent) as temp:
            temp.write(base.encode(result) + b"\n")
            temp.flush()
            os.link(temp.name, args.out)
    except base.VerificationError as error:
        parser.exit(1, f"Owner null calibration stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Owner null calibration stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
