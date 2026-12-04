"""Exercise HotpotQA rank, source and uncertainty checks with generated words."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import reduce_development_geometry as reducer


def reject(action, match):
    try:
        action()
    except reducer.VerificationError as error:
        assert match in str(error), error
    else:
        raise AssertionError("generated verification failure was admitted")


def invented_source():
    data, records = [], []
    gold_ids, foil_ids = list(range(101, 105)), list(range(201, 205))
    for cohort in reducer.STRATA:
        for order in (0, 1):
            ordinal = len(data)
            first, second = (gold_ids, foil_ids) if order == 0 else (foil_ids, gold_ids)
            ids = [1, *first, *second, 9, 10, 11]
            data.append({"id": f"invented-{cohort}", "cohort": cohort, "expected": order, "ids": ids})
            gold, foil = (list(range(start, start + 4)) for start in ((1, 5) if order == 0 else (5, 1)))
            if cohort == "unlinked":
                gold, foil = [], []
            records.append({"ordinal": ordinal, "token_count": len(ids), "token_sha256": reducer.token_sha256(ids),
                            "gold": gold, "foil": foil})
    summary = {name: {"questions": 2 if name == "all" else 1, "accepted_both_orders": int(name != "unlinked"),
                      "by_role": {role: {"accepted_tokens_both_orders": 8 * int(name != "unlinked")}
                                  for role in reducer.SPAN_ROLES}} for name in ("all", *reducer.STRATA)}
    return data, {"study": reducer.SPAN_STUDY, "records": records}, summary


def check_mask_and_array_abi(root):
    data, mask, summary = invented_source()
    pairs, strata = reducer.roster(data, per_cohort=1)
    listed, admitted = reducer.admit_masks(data, pairs, strata, mask, summary)
    assert admitted.tolist() == [True, False] and pairs.tolist() == [[0, 1], [2, 3]]
    malformed = deepcopy(mask)
    malformed["records"][1]["gold"][-1] = 9
    reject(lambda: reducer.admit_masks(data, pairs, strata, malformed, summary), "masked mirror token words")
    malformed["records"][1]["token_sha256"] = "0" * 64
    reject(lambda: reducer.admit_masks(data, pairs, strata, malformed, summary), "ordinal or token identity")

    private = reducer.encode(mask) + b"\n"
    safe = {"study": reducer.SPAN_STUDY, "protocol_sha256": reducer.PROTOCOL_SHA256, "source_sha256": asdict(reducer.FROZEN),
            "span_code_sha256": reducer.SPAN_CODE_SHA256, "questions": 2, "presentations": 4,
            "min_clean_tokens_per_span_per_order": 4, "exact_all_archived_prompt_words": True,
            "admitted_mirror_span_payloads_exact": True, "reused_development_only": True,
            "held_input_opened": False, "model_scored": False, "mask_sha256": sha256(private).hexdigest(), "by_cohort": summary}
    public = reducer.encode(safe) + b"\n"
    branches = [root / label for label in ("original", "independent")]
    for branch in branches:
        branch.mkdir(mode=0o700)
        for name, payload in (("development-spans.safe.json", public), ("development-spans.private.json", private)):
            path = branch / name
            path.write_bytes(payload)
            path.chmod(0o600)
    safe_pin = sha256(public).hexdigest()
    (_, checked), private_pin = reducer.read_span_replicas(*branches, safe_pin, data, pairs, strata)
    assert np.array_equal(checked, admitted) and private_pin == sha256(private).hexdigest()
    reject(lambda: reducer.read_span_replicas(branches[0], branches[0], safe_pin, data, pairs, strata), "different owner roots")
    (branches[1] / "development-spans.private.json").write_bytes(private + b" ")
    reject(lambda: reducer.read_span_replicas(*branches, safe_pin, data, pairs, strata), "independent commitment")
    return data, listed, pairs, strata, admitted


def check_tied_geometry_and_behavior(data, listed, pairs):
    assert reducer.pair_rank(np.array([1., 2.]), np.array([0., 1., 2.])) == (3, 2, 6)
    score = np.full((12, 4, 4), 3, dtype=np.float32)
    normal = score.copy()
    normal[1:5] = 1
    normal[5:9] = np.asarray((1, 0, 2, 1), dtype=np.float32)[:, None, None]
    mirror = normal.copy()
    mirror[1:5], mirror[5:9] = normal[5:9], normal[1:5]
    top = np.broadcast_to(np.array([0, 9, 10, 11], dtype=np.int16), (4, 4, 4, 4)).copy()
    pref = np.array([-1., .75, -1., 0.], dtype=np.float64)
    arrays = {"offsets": np.arange(0, 49, 12, dtype=np.int32), "scores": np.concatenate([normal, mirror] * 2),
              "top": top, "logits": np.stack([np.zeros(4, dtype=np.float32), pref.astype(np.float32)], axis=1)}
    outcome = reducer.family_values(arrays, [12] * 4, pref, data, pairs, listed)
    np.testing.assert_array_equal(outcome["geometry"][0], [.50, .25, 0, .50, .25])
    assert np.isnan(outcome["geometry"][1]).all()
    np.testing.assert_array_equal(outcome["behavior"], [[1., .875], [0., .5]])
    invalid = arrays | {"scores": arrays["scores"].astype(np.float64)}
    reject(lambda: reducer.validate_arrays(invalid, [12] * 4, pref), "shape or dtype")
    reject(lambda: reducer.validate_arrays(arrays, [12] * 4, pref + .1), "margin words")
    invalid_top = top.copy()
    invalid_top[0, 0, 0, 3] = 1
    reject(lambda: reducer.family_values(arrays | {"top": invalid_top}, [12] * 4, pref, data, pairs, listed), "highest four")


def check_paired_bootstrap():
    strata = np.array(["linked", "linked", "unlinked", "unlinked"])
    values = np.zeros((3, 2, 4, 4, 1))
    values[:, 0, 3, :, 0] = .1
    values[:, 1, 3, :, 0] = np.array([.2, .3, .5, .8]) + np.arange(3)[:, None] * .1
    use = np.full(4, True)
    results = reducer.stats(values, strata, use, ("toy",), n_draws=1000)
    assert results == reducer.stats(values, strata, use, ("toy",), n_draws=1000)
    for cohort, mean in (("all", .45), ("linked", .25), ("unlinked", .65)):
        effect = results[cohort]["contrasts"]["endpoint_interaction"]["paired_fits_mean"]["toy"]
        assert abs(effect["mean"] - mean) < 1e-12
        lo, hi = effect["paired_family_95_interval"]
        assert lo <= mean <= hi
    assert reducer.stats(values, strata, strata == "linked", ("toy",), n_draws=50)["unlinked"]["families"] == 0


if __name__ == "__main__":
    with TemporaryDirectory(prefix="kam-forward-geometry-generated-") as tmp:
        data, listed, pairs, *_ = check_mask_and_array_abi(Path(tmp))
        check_tied_geometry_and_behavior(data, listed, pairs)
    check_paired_bootstrap()
    print("Generated paired span replicas, native shapes, ties, behavior and fixed-fit bootstraps passed.")
