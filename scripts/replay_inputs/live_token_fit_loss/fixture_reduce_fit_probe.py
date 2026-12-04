"""Check fit matching and verification branches on generated losses."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from reduce_fit_probe import (
    AGES, ARMS, AUTHORITY_SHA256, COMMON_PINS, DOMAINS, GPU, LAYOUT, MODEL, REVISION, ROLE_BATCHES, ROLES, SEEDS,
    WORKER, admit_layout, admit_worker, match_ages, pinned_json, summarize_fit, weighted,
)


def run_fixture():
    authority = pinned_json(Path(__file__).with_name("fit-authority.json"), AUTHORITY_SHA256)
    layout = {"study": LAYOUT, "retained_batches_per_role": ROLE_BATCHES, "model_scores_computed": False,
              "fit_pins": {str(seed): COMMON_PINS | {
                  "exposure_sha256": authority["fits"][str(seed)][ARMS[0]]["exposure_sha256"],
                  "role_tokens_sha256": {"choose": "f" * 64, "verify": "e" * 64}} for seed in SEEDS}}
    admit_layout(layout, authority)

    def cell(ce, kl):
        return {name: {"ce": ce + .1 * i, "kl": kl} for i, name in enumerate(DOMAINS)}

    def batch():
        return {"pretrained": cell(2.5, 0), ARMS[0]: {str(age): cell(ce, .06) for age, ce in
                zip(AGES, (2.5, 2.25, 2., 1.75), strict=True)}, ARMS[1]: {str(age): cell(ce, .05) for age, ce in
                zip(AGES, (2.25, 2., 1.875, 1.625), strict=True)}}

    seed = SEEDS[0]
    native = {"gpu": GPU, "torch": "2.8.0+cu128", "cuda": "12.8", "logit_dtype": "bfloat16", "score_dtype": "float32",
              "physical_batch_size": 8, "sequence_width": 512, "kl_position_start": 0, "kl_position_stride": 4,
              "float32_matmul_precision": "highest", "matmul_allow_tf32": False}
    report = {"study": WORKER, "phase": "full", "seed": seed, "job": "908", "pins": layout["fit_pins"][str(seed)],
              "model": MODEL, "revision": REVISION, "loss_words_exact": True, "adapter_weights_exact": True,
              "retained_batches_per_role": ROLE_BATCHES, "repeated_batch_indices": [0, 15], "native_precision": native,
              "checkpoint_sha256": {arm: authority["fits"][str(seed)][arm]["checkpoints"] for arm in ARMS},
              "roles": {role: [batch() for _ in range(ROLE_BATCHES)] for role in ROLES}}
    arrays = admit_worker(report, seed, "908", layout, authority, canary=False)
    indices = np.random.default_rng(5).integers(16, size=(128, 16))
    valid = summarize_fit(arrays, indices)
    assert np.allclose(weighted(arrays["choose"]["pretrained", 0])[:, 0], 2.575)
    assert valid["late_minus_early"]["verify"][ARMS[0]]["paired_batch_ce_95"] == [-.75, -.75]
    match = valid["equal_fit_match"]
    assert match["authorized"] and match["candidate_ages"] == {ARMS[0]: 192, ARMS[1]: 128}
    assert match["unequal_exposure"] and match["verify_paired_batch_95"] == [0, 0]
    altered = deepcopy(arrays)
    altered["verify"][ARMS[0], 192][:, :, 0] += .02
    assert match_ages(altered, indices)["status"] == "independent_role_miss"
    altered = deepcopy(arrays)
    altered["choose"][ARMS[0], 192][:, :, 0] += .02
    assert match_ages(altered, indices)["status"] == "checkpoint_grid_miss"
    altered = deepcopy(arrays)
    for age in AGES:
        altered["choose"][ARMS[0], age][:, :, 0] += 2
    assert match_ages(altered, indices)["status"] == "no_common_interior_range"

    report["roles"]["choose"][0]["pretrained"][DOMAINS[0]]["kl"] = .1
    try:
        admit_worker(report, seed, "908", layout, authority, canary=False)
    except ValueError as exc:
        assert "teacher reference" in str(exc)
    else:
        raise AssertionError("invalid teacher reference passed admission")
    print("Fixed probe receipt schema, token weighting and matching gates pass generated checks.")


if __name__ == "__main__":
    run_fixture()
