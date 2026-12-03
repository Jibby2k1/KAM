"""E539 read-only HPG reuse of E525 with a single wider historical width bin."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys


STUDY = "kam-mashqa-e539-single-fit-width-bin-revision-v1"
HERE = Path(__file__).resolve().parent
E525_V2_STAGE = "11f1ed5144541c952bd9e81758a29070a39ff9858ed51f8a2b56a3acedead4b0"
E525_V3_SOURCE = "12513d32ffcd6f3be77a5f812f21c1defb535e9147407891afa9f31ffdb9317d"
E525_PLAN = "ed3d06f5d9fd8f98e3e5f0ec2bc0dd73f6d8f2f4e01e8e230e8d96ee351820bb"
E525_FIT_LEASE = "b2b5568ef7368f946cc6fc7e3d2aafbe281ab45e84541aa323a1134c4a67f700"
E525_V3_SAFE_OWNER = "f5acb9195a15f3ad691cdd66f49e71740b784ec24dc7080fe7fa30eb9477990d"
E525_SAFE_STOP = "98e7b4c6cf02b5f20d5f6238088549d3497f38a1d4f031d80e9cdfdf2f50a8af"
CEILINGS_OLD = (32, 64, 128, 208)
CEILINGS_NEW = (*CEILINGS_OLD, 256)
MANIFEST = "E539_STAGE.sha256"
ROSTER = {"PROSPECTIVE_E539.md", "README.md", "e539.py", "fixture_e539.py", "GENERATED_E539.safe.json"}


def require(condition, problem):
    if not condition:
        raise ValueError("e539-" + problem)


def digest(raw):
    return sha256(raw).hexdigest()


def manifest(place, name, sha, expected=None):
    require(place.is_absolute() and place == place.resolve(strict=True) and place.is_dir(), "canonical-source-directory")
    lock = place / name
    require(lock.is_file() and lock == lock.resolve(strict=True) and lock.stat().st_size <= 16_384, "canonical-source-lock")
    raw = lock.read_bytes()
    require(re.fullmatch(r"[0-9a-f]{64}", sha) is not None and digest(raw) == sha, "exact-source-manifest")
    pins = {}
    for line in raw.decode("ascii").splitlines():
        pin, member = line.split("  ", 1)
        item = place / member
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", member) is not None and member not in pins and
                item.is_file() and item == item.resolve(strict=True) and digest(item.read_bytes()) == pin, "exact-source-member")
        pins[member] = pin
    if expected is not None:
        require(pins.keys() == expected, "exact-source-roster")
    return pins


def pinned_modules(path):
    pins = manifest(path, "E525_V2_STAGE.sha256", E525_V2_STAGE)
    sys.path.insert(0, str(path))
    wire, measurement, geo = [import_module(name) for name in ("descriptor_e525_v2", "measure_e525_v2", "geometry_e525")]
    require(all(Path(m.__file__).resolve() == path / (m.__name__ + ".py") for m in (wire, measurement, geo)) and
            pins.keys() == wire.STAGE_ROSTER and pins["geometry_e525.py"] == wire.GEOMETRY_CORE,
            "unchanged-e525-v2-measurement-and-v1-geometry")
    wire.stage(E525_V2_STAGE)
    return wire, measurement, geo


def check_old_result(result):
    fixed = {
        "stage_source": "original-fit-only-mashqa", "decision": "fixed_common_anchor_width_cap_stop",
        "common_historical_structural_anchors": 235, "new_structural_groups": 1105,
        "nondegenerate_width_eligible_reference_anchors": 234, "new_groups_after_fixed_width_and_norm_filters": 1105,
        "maximum_original_bank_width": 246, "fixed_width_ceiling": 208,
        "learner_run": False, "fresh_evaluation_available": False, "geometry_manipulation_admitted": False,
    }
    require(all(type(result.get(k)) is type(v) and result[k] == v for k, v in fixed.items()) and
            "full_selector_reports" not in result and "reserved_fit_only_groups" not in result, "fixed-and-unselected-e525-width-stop")
    wanted = {f"{role}_{reason}": 0 for role in ("anchor", "new")
              for reason in ("any_degenerate_contrast", "key_below_norm_floor", "query_below_norm_floor", "width_above_fixed_maximum")}
    wanted["anchor_width_above_fixed_maximum"] = 1
    require(result["attrition"] == wanted, "exact-previous-width-and-norm-attrition")


def parent_receipt(wire, raw):
    old = json.loads(raw)
    fixed = {
        **wire.PROVENANCE, "phase": "measure", "stage_sha256": E525_V2_STAGE, "earlier_v1_geometry_unchanged": True,
        "fit_tokens_and_support_rejoined_on_cluster": True, "historical_component_order_restored_on_cluster": True,
        "original_protected_features_kept_at_original_hpg_origin": True,
        "checkpoint_weights_predictions_or_held_opened": False, "raw_descriptor_labels_geometry_rows_or_features_emitted": False,
        "fit_or_model_scoring_ran": False,
    }
    require(raw == wire.emit(old) and all(type(old.get(k)) is type(v) and old[k] == v for k, v in fixed.items()),
            "exact-previous-in-place-fit-role-stop-scope")
    require(old["exact_owner_plan_sha256"] == E525_PLAN and old["exact_fit_artifact_lease_sha256"] == E525_FIT_LEASE,
            "exact-independent-owner-v3-plan-and-lease-digests")
    for field in ("exact_owner_plan_sha256", "exact_fit_artifact_lease_sha256", "e509_exact_coordinate_commitment_sha256"):
        require(wire.hexpin(old[field]), "prior-safe-preserved-plan-and-lease-pins")
    require(type(old["exact_bounded_owner_plan_bytes"]) is int and 0 < old["exact_bounded_owner_plan_bytes"] <= wire.PLAN_MAX,
            "same-previously-approved-bounded-descriptor-shape")
    check_old_result(old["result"])
    return old


def read_plan(wire, path, old):
    raw = wire.read(path, old["exact_owner_plan_sha256"], wire.PLAN_MAX, protected=True)
    plan = wire.verify_descriptor(raw, E525_V2_STAGE)
    require(len(raw) == old["exact_bounded_owner_plan_bytes"] and
            plan["e509_exact_coordinate_commitment_sha256"] == old["e509_exact_coordinate_commitment_sha256"] and
            digest(wire.emit(plan["fit_lease"])) == old["exact_fit_artifact_lease_sha256"],
            "exact-already-approved-v3-pair-plan-and-original-fit-lease")
    return plan


def broaden(geo, cases, old):
    require(geo.CEILINGS == CEILINGS_OLD and (geo.ANCHORS, geo.NEW, geo.SLOTS, geo.RESERVE, geo.EFFECT) == (235, 1105, 261, 128, .02),
            "unchanged-all-e525-core-settings-except-next-width")
    require([c.width for c in cases if c.historical and c.width > CEILINGS_OLD[-1]] == [246] and
            all(c.width <= CEILINGS_OLD[-1] for c in cases if not c.historical), "exact-single-older-width-246-no-new-overflows")
    replay = geo.run(cases)
    check_old_result(replay)
    stable = lambda values: {key: val for key, val in values.items() if key != "geometry_seconds"}
    require(stable(replay) == stable(old["result"]), "unchanged-prior-safe-width-stop-replay")

    geo.CEILINGS = CEILINGS_NEW
    try:
        result = geo.run(cases)
    finally:
        geo.CEILINGS = CEILINGS_OLD
    require(result["maximum_original_bank_width"] == 246 and result["fixed_width_ceiling"] == 256 and
            result["common_historical_structural_anchors"] == result["nondegenerate_width_eligible_reference_anchors"] == 235 and
            result["new_structural_groups"] == result["new_groups_after_fixed_width_and_norm_filters"] == 1105 and
            not any(result["attrition"].values()) and result["learner_run"] is False and
            result["fresh_evaluation_available"] is False, "new-width-only-historical-admission-and-unchanged-fit-scope")
    if "full_selector_reports" in result:
        require(result["reserved_fit_only_groups"] == 128 and result["geometry_margin_minimum"] == .02 and
                result["identical_exact_ordered_stratum_quota_verified"] is True and
                all(summary["covered_width_ceiling_counts"].get(256) == 1 and
                    summary["total_structural_groups_with_anchors"] == 496 and summary["total_endpoints"] == 992
                    for summary in result["full_selector_reports"].values()), "new-common-bin-and-original-quota-and-reserve-lock")
    return result


def execute(a):
    pins = manifest(HERE, MANIFEST, a.stage_sha256, ROSTER)
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "2"
    wire, previous, geometry = pinned_modules(a.e525_v2_source)
    old = parent_receipt(wire, wire.read(a.e525_safe_stop, E525_SAFE_STOP, 128 * 1024))
    plan = read_plan(wire, a.existing_approved_plan, old)
    custody = previous.bind_original_source(wire.HPG_ROOT)
    from threadpoolctl import threadpool_info, threadpool_limits

    with threadpool_limits(limits=2):
        qref, q, bank, joined = previous.read_original_fit(custody, wire.HPG_ROOT, plan)
        cases = previous.feature_cases(qref, q, bank, joined, geometry)
        pools = threadpool_info()
        require(pools and all(type(x["num_threads"]) is int and 0 < x["num_threads"] <= 2 for x in pools),
                "verified-two-thread-fit-only-reuse")
        final = broaden(geometry, cases, old)
    receipt = {
        "study": STUDY, "role": "fit", "stage_sha256": a.stage_sha256, "protocol_sha256": pins["PROSPECTIVE_E539.md"],
        "e525_v2_stage_sha256": E525_V2_STAGE, "e525_v3_owner_source_stage_sha256": E525_V3_SOURCE,
        "e525_immutable_independent_safe_stop_sha256": E525_SAFE_STOP, "v1_geometry_code_sha256": wire.GEOMETRY_CORE,
        "registered_e525_v3_owner_reconciliation_safe_receipt_sha256": E525_V3_SAFE_OWNER,
        "e525_original_private_descriptor_sha256": old["exact_owner_plan_sha256"],
        "same_e525_in_place_fit_artifact_lease_sha256": old["exact_fit_artifact_lease_sha256"],
        "previous_exact_cap_stop_reproduced": True, "previous_ceiling_sequence": CEILINGS_OLD,
        "new_ceiling_sequence": CEILINGS_NEW, "single_common_historical_width_newly_admitted": 246,
        "no_new_candidate_or_role_data": True, "no_fit_learner_weights_or_prediction_read": True,
        "no_additional_private_movement_or_row_export": True, "no_held_tuning_or_evaluation": True,
        "known_math_threads": [x["num_threads"] for x in pools], "result": final,
    }
    print(wire.write_new(a.output, wire.emit(receipt)))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("e525-v2-source", "e525-safe-stop", "existing-approved-plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    try:
        execute(parser.parse_args())
    except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, IndexError) as exc:
        code = str(exc)
        raise SystemExit(code if re.fullmatch(r"e(?:525v2|525|539)-[A-Za-z0-9_-]+", code)
                         else "e539-authenticated-in-place-stop") from None


if __name__ == "__main__":
    main()
