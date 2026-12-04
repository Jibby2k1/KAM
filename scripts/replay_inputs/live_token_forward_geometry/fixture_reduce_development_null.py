"""Generated native null masks, ranks, tape integrity and precision fixtures."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import math
from pathlib import Path
from statistics import NormalDist, stdev
from tempfile import TemporaryDirectory

import numpy as np

import reduce_development_null as reducer


base = reducer.base


def rejected(run, phrase):
    try:
        run()
    except base.VerificationError as error:
        assert phrase in str(error), error
    else:
        raise AssertionError("generated malformed null data was admitted")


def case_data():
    data, original, records = [], [], []
    gold, null, foil = list(range(101, 105)), list(range(201, 205)), list(range(301, 305))
    for cohort in base.STRATA:
        for order in (0, 1):
            ids = [1, *((gold + null + foil) if order == 0 else (foil + gold + null)), 3]
            ordinal = len(data)
            data.append({"id": f"invented-{cohort}", "cohort": cohort, "expected": order, "ids": ids})
            start_g, start_foil, start_null = (1, 9, 5) if order == 0 else (5, 1, 9)
            original.append(tuple(np.arange(start, start + 4) for start in (start_g, start_foil)))
            records.append({"ordinal": ordinal, "token_count": len(ids), "token_sha256": base.token_sha256(ids),
                            "null": list(range(start_null, start_null + 4)) if cohort == "linked" else []})
    pairs, strata = base.roster(data, per_cohort=1)
    source = {"study": reducer.MASK_STUDY, "records": records}
    counts = {cohort: {"families": 2 if cohort == "all" else 1, "original_span_admitted": 2 if cohort == "all" else 1,
                       "matched_null": int(cohort != "unlinked"), "no_matched_null": int(cohort != "linked"),
                       "gaps": {"null_tokens": {"count": 1, "mean": 4.} if cohort != "unlinked" else None}}
              for cohort in ("all", *base.STRATA)}
    return data, pairs, strata, original, np.ones(2, dtype=bool), source, counts


def check_safe_replicas(root):
    data, pairs, strata, old, original_admitted, tape, counts = case_data()
    raw = base.encode(tape) + b"\n"
    private_pin = sha256(raw).hexdigest()
    safe = {"study": reducer.MASK_STUDY, "protocol_sha256": reducer.PROTOCOL_SHA256,
            "span_safe_sha256": reducer.ORIGINAL_SAFE_SHA256, "span_mask_sha256": reducer.ORIGINAL_MASK_SHA256,
            "span_code_sha256": base.SPAN_CODE_SHA256, "null_code_sha256": reducer.NULL_CODE_SHA256,
            "source_sha256": asdict(base.FROZEN), "questions": len(pairs), "presentations": len(data),
            "minimum_clean_tokens_per_order": base.MIN_TOKENS, "original_replicas_and_gold_foil_words_exact": True,
            "admitted_null_mirror_payloads_exact": True, "reused_development_only": True, "held_input_opened": False,
            "model_scored": False, "null_mask_sha256": private_pin, "by_cohort": counts}
    safe_bytes = base.encode(safe) + b"\n"
    safe_pin = sha256(safe_bytes).hexdigest()
    copies = [root / name for name in ("primary", "replica")]
    for directory in copies:
        directory.mkdir(mode=0o700)
        for name, payload in ((reducer.SAFE, safe_bytes), (reducer.PRIVATE, raw)):
            (directory / name).write_bytes(payload)
            (directory / name).chmod(0o600)
    null, selected, observed = reducer.read_null_replicas(*copies, safe_pin, data, pairs, strata, old, original_admitted)
    assert observed == private_pin and selected.tolist() == [True, False]
    rejected(lambda: reducer.read_null_replicas(copies[0], copies[0], safe_pin, data, pairs, strata, old, original_admitted),
             "distinct owner roots and files")
    bad = deepcopy(tape)
    bad["records"][1]["null"] = [8, 9, 10, 11]
    rejected(lambda: reducer.admit_null_rows(data, pairs, strata, old, original_admitted, bad, counts), "overlaps original spans")
    bad["records"][1]["null"] = [9, 10, 11, 12]
    bad["records"][1]["token_sha256"] = "0" * 64
    rejected(lambda: reducer.admit_null_rows(data, pairs, strata, old, original_admitted, bad, counts), "original token words")
    out_of_scope = np.array([False, True])
    rejected(lambda: reducer.admit_null_rows(data, pairs, strata, old, out_of_scope, tape, counts), "outside the original")
    (copies[1] / reducer.PRIVATE).write_bytes(raw + b" ")
    rejected(lambda: reducer.read_null_replicas(*copies, safe_pin, data, pairs, strata, old, original_admitted), "commitment")
    return data, pairs, old, null


def top_words(scores):
    return np.argsort(scores, axis=0)[-base.TOP_K:].transpose(1, 2, 0).astype(np.int16)


def check_ranks_and_native_tape(root, data, pairs, old, null):
    score = np.full((14, 4, 4), -4., dtype=np.float32)
    normal, swapped = score.copy(), score.copy()
    for view, item in enumerate((normal, swapped)):
        gold, foil = old[view]
        item[gold], item[null[view]] = 1., 0.
        item[foil] = np.asarray((-1., 0., 1., 2.), dtype=np.float32)[:, None, None]
    pref = np.array([-1., .75, 1., -.125], dtype=np.float64)
    stack = (normal, swapped, normal, swapped)
    arrays = {"offsets": np.arange(0, 57, 14, dtype=np.int32), "scores": np.concatenate(stack),
              "top": np.stack([top_words(row) for row in stack]),
              "logits": np.stack([np.zeros(4, dtype=np.float32), pref.astype(np.float32)], axis=1)}
    tape = root / "generated.private.npz"
    np.savez(tape, **arrays)
    tape.chmod(0o600)
    decoded = base.read_tape(tape, sha256(tape.read_bytes()).hexdigest())
    metrics = reducer.family_values(decoded, [len(source["ids"]) for source in data], pref, pairs, old, null)
    np.testing.assert_array_equal(metrics[0], [1., .625, .375, .25, 1., 0., 1.])
    assert np.isnan(metrics[1]).all()
    shifted = normal.copy()
    shifted[old[0][0]] += 3
    shifted[null[0]] += 3
    shifted_read = reducer.view_values(shifted, top_words(shifted), old[0], null[0])
    np.testing.assert_array_equal(shifted_read[:4], [1., 1., 1., 0.])
    rejected(lambda: reducer.family_values(decoded, [14] * 4, pref + .01, pairs, old, null), "archive")


def check_fixed_stratum_precision():
    strata = np.array(["linked"] * 2 + ["unlinked"] * 2)
    values = np.zeros((3, 2, 4, 4, len(reducer.MEASURES)))
    effects = np.array([.001, .002, .004, .007])
    values[:, 1, 3, :, 0] = effects + np.array([-.001, 0., .001])[:, None]
    selected = np.ones(4, dtype=bool)
    data = base.stats(values, strata, selected, reducer.MEASURES, n_draws=200)
    result = reducer.precision(values, strata, selected, data, n_draws=200)
    pooled = result["all"]
    expected_sd = stdev(effects)
    effective = math.sqrt((stdev(effects[:2]) ** 2 + stdev(effects[2:]) ** 2) / 2)
    assert math.isclose(pooled["empirical_family_sd"], expected_sd, abs_tol=1e-15)
    assert math.isclose(pooled["effective_family_sd_for_fixed_mix"], effective, abs_tol=1e-15)
    assert pooled["observed_pointwise_family_95"]["mean"] == effects.mean()
    assert pooled["direct_rank_change_256_minus_64_by_arm"]["top4-linear"] == {"mean": 0., "paired_family_95_interval": [0., 0.]}
    assert pooled["direct_rank_change_256_minus_64_by_arm"]["top4-silu"] == pooled["observed_pointwise_family_95"]
    assert math.isclose(pooled["per_fit_family_difference"]["731201"]["mean_interaction"], effects.mean() - .001, abs_tol=1e-15)
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.80)
    assert pooled["hypothetical_required_families"] == {f"{delta:.2f}": math.ceil((z * effective * 100 / delta) ** 2)
                                                        for delta in (.10, .25, .50)}
    assert reducer.sample_size(0.) is None
    assert reducer.sample_size(None) is None


if __name__ == "__main__":
    with TemporaryDirectory(prefix="kam-null-calibration-generated-") as folder:
        root = Path(folder)
        check_ranks_and_native_tape(root, *check_safe_replicas(root))
    check_fixed_stratum_precision()
    print("Generated owner replica, NPZ, tied ranks, article-shift scope, and stratified precision checks passed.")
