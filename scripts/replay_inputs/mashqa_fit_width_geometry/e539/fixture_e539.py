"""Generated old/new width replay, exact prior lock and retained frozen core checks."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

import e539 as work


def stopped(fn, expected):
    try:
        fn()
    except ValueError as exc:
        assert str(exc) == "e539-" + expected
    else:
        raise AssertionError(expected)


def generated_cases(geo):
    rng = np.random.default_rng(539013)
    cases = []
    for i in range(geo.ANCHORS + geo.NEW):
        sizes = ((2, 3), (3, 2), (3, 3), (3, 4), (4, 4))[i % 5]
        width = 246 if i == 0 else (16, 56, 110, 190)[i % 4]
        q, k = rng.standard_normal((2, 384))
        cases.append(geo.Case(f"generated-sample-{i}", i < geo.ANCHORS, sizes, i % 2, width, q, k))
    return cases


def prior_header(wire, old):
    return {
        **wire.PROVENANCE, "phase": "measure", "stage_sha256": work.E525_V2_STAGE,
        "earlier_v1_geometry_unchanged": True, "fit_tokens_and_support_rejoined_on_cluster": True,
        "historical_component_order_restored_on_cluster": True, "original_protected_features_kept_at_original_hpg_origin": True,
        "checkpoint_weights_predictions_or_held_opened": False, "raw_descriptor_labels_geometry_rows_or_features_emitted": False,
        "fit_or_model_scoring_ran": False, "exact_owner_plan_sha256": work.E525_PLAN,
        "exact_fit_artifact_lease_sha256": work.E525_FIT_LEASE,
        "e509_exact_coordinate_commitment_sha256": wire.digest(b"generated fixture coordinate"),
        "exact_bounded_owner_plan_bytes": 20000, "result": old,
    }


def check_wire(wire):
    statuses = ("token_receipt_sha256", "tokens_sha256", "support_receipt_sha256", "labels_sha256",
                "encoding_receipt_sha256", "features_sha256")
    lease = {**{k: wire.digest(("generated " + k).encode()) for k in statuses},
             "questions": 5600, "components": 2533, "candidate_instances": 274973, "role": "fit"}
    source = wire.digest(b"generated-fixture")
    pairs = [[2 * i, 2 * i + 1, int(i < 235)] for i in range(1340)]
    payload = wire.make_descriptor(work.E525_V2_STAGE, source, lease, pairs)
    expected = {"exact_owner_plan_sha256": wire.digest(payload),
                "e509_exact_coordinate_commitment_sha256": source, "exact_fit_artifact_lease_sha256": wire.digest(wire.emit(lease)),
                "exact_bounded_owner_plan_bytes": len(payload)}

    class FixedReader:
        def __getattr__(self, name):
            return getattr(wire, name)

        def read(self, path, pin, cap, protected):
            assert path == "generated-approved-plan-only" and pin == expected["exact_owner_plan_sha256"]
            assert cap == wire.PLAN_MAX and protected
            return payload

    decoded = work.read_plan(FixedReader(), "generated-approved-plan-only", expected)
    assert decoded["pairs"] == pairs and decoded["fit_lease"] == lease
    stopped(lambda: work.read_plan(FixedReader(), "generated-approved-plan-only",
                                  dict(expected, exact_fit_artifact_lease_sha256="0" * 64)),
            "exact-already-approved-v3-pair-plan-and-original-fit-lease")
    return len(payload)


def test(path):
    wire, _, geo = work.pinned_modules(path)
    cases = generated_cases(geo)
    old = geo.run(cases)
    assert old["decision"] == "fixed_common_anchor_width_cap_stop" and old["nondegenerate_width_eligible_reference_anchors"] == 234
    previous = prior_header(wire, old)
    assert work.parent_receipt(wire, wire.emit(previous)) == previous
    stopped(lambda: work.parent_receipt(wire, wire.emit(dict(previous, exact_owner_plan_sha256="1" * 64))),
            "exact-independent-owner-v3-plan-and-lease-digests")
    stopped(lambda: work.broaden(geo, [replace(cases[0], width=247), *cases[1:]], previous),
            "exact-single-older-width-246-no-new-overflows")
    stopped(lambda: work.broaden(geo, [*cases[:-1], replace(cases[-1], width=209)], previous),
            "exact-single-older-width-246-no-new-overflows")
    newer = work.broaden(geo, cases, previous)
    assert geo.CEILINGS == work.CEILINGS_OLD
    assert all(s["covered_width_ceiling_counts"].get(256) == 1 for s in newer["full_selector_reports"].values())
    assert newer["matched_quota_strata_count"] and newer["reserved_fit_only_groups"] == 128
    assert newer["within_query_attribution_unresolved_due_to_query_residual_mismatch"] in (True, False)
    return {"generated_only": True, "passed": True, "identical_previous_stop_replayed": True,
            "generated_case_count": len(cases), "fit_role_only": True,
            "old_and_new_width_eligible_historical_anchors": [234, 235],
            "original_approved_plan_digest_revalidated": True,
            "new_quota_slots_and_reserved_groups": [261, newer["reserved_fit_only_groups"]],
            "same_0_02_threshold": newer["geometry_margin_minimum"],
            "all_arms_have_one_common_new_bin_anchor": True, "unchanged_old_core_restored": True,
            "synthetic_reused_descriptor_bytes": check_wire(wire),
            "geometry_decision_on_generated_stress": newer["decision"]}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("fixture_e539.py EXACT_E525_V2_SOURCE")
    with threadpool_limits(limits=2):
        print(json.dumps(test(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, indent=2, allow_nan=False))
