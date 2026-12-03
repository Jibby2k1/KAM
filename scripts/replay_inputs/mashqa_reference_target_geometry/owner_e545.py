"""Owner-only E545 in-place reference geometry. No source acquisition or training."""

from argparse import ArgumentParser
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import selector_e545 as selector


STUDY = "kam-mashqa-e545-fit-reference-target-selection-v1"
HERE = Path(__file__).resolve().parent
E539_STAGE = "b4cb06808b916660e380fd3b859ea3c4b013913872dd22f015a120ab6fc64d79"
E539_AGGREGATE = "70cfa6b88f36b43e4781907da3e731c81322a093d849a615d1d238bbdc980bd7"
MANIFEST = "E545_STAGE.sha256"
ROSTER = {"PROSPECTIVE_E545.md", "README.md", "selector_e545.py", "owner_e545.py", "fixture_e545.py", "GENERATED_E545.safe.json"}


def require(ok, problem):
    if not ok:
        raise ValueError("e545-" + problem)


def e539_source(folder):
    from hashlib import sha256

    root = folder.resolve(strict=True)
    require(root == folder and root.is_absolute() and root.is_dir(), "canonical-parent-source")
    m = root / "E539_STAGE.sha256"
    require(m.resolve(strict=True) == m and m.is_file() and m.stat().st_size <= 16_384 and
            sha256(m.read_bytes()).hexdigest() == E539_STAGE, "pinned-e539-source-manifest")
    pins = {}
    for row in m.read_text("ascii").splitlines():
        pin, name = row.split("  ", 1)
        path = root / name
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in pins and
                path.is_file() and path == path.resolve(strict=True) and sha256(path.read_bytes()).hexdigest() == pin,
                "pinned-e539-source-members")
        pins[name] = pin
    require("e539.py" in pins, "pinned-e539-source-kernel")
    sys.path.insert(0, str(root))
    obj = import_module("e539")
    require(Path(obj.__file__).resolve() == root / "e539.py" and pins.keys() == obj.ROSTER,
            "exact-e539-single-bin-source-import")
    return obj


def verify_e539(wire, parent, prior):
    fixed = {
        "study": parent.STUDY, "role": "fit", "stage_sha256": E539_STAGE,
        "e525_v2_stage_sha256": parent.E525_V2_STAGE,
        "e525_immutable_independent_safe_stop_sha256": parent.E525_SAFE_STOP,
        "v1_geometry_code_sha256": wire.GEOMETRY_CORE, "e525_original_private_descriptor_sha256": parent.E525_PLAN,
        "same_e525_in_place_fit_artifact_lease_sha256": parent.E525_FIT_LEASE,
        "previous_exact_cap_stop_reproduced": True, "previous_ceiling_sequence": list(parent.CEILINGS_OLD),
        "new_ceiling_sequence": list(parent.CEILINGS_NEW), "single_common_historical_width_newly_admitted": 246,
        "no_new_candidate_or_role_data": True, "no_fit_learner_weights_or_prediction_read": True,
        "no_additional_private_movement_or_row_export": True, "no_held_tuning_or_evaluation": True,
    }
    require(all(prior.get(k) == v for k, v in fixed.items()), "same-original-e539-in-place-fit-study")
    result = prior["result"]
    # Do not read the archived selector scores or historical outcome table.
    census = {
        "common_historical_structural_anchors": 235, "new_structural_groups": 1105,
        "nondegenerate_width_eligible_reference_anchors": 235, "new_groups_after_fixed_width_and_norm_filters": 1105,
        "reserved_fit_only_groups": 128, "fixed_width_ceiling": 256, "maximum_original_bank_width": 246,
        "learner_run": False, "fresh_evaluation_available": False,
    }
    require(all(result.get(k) == value for k, value in census.items()) and not any(result["attrition"].values())
            and wire.hexpin(result["reserved_fit_group_commitment_sha256"]), "identical-e539-source-frame-and-audit-order")
    return result["reserved_fit_group_commitment_sha256"]


def one_case(join, qref, q, keys, geo):
    import numpy as np

    who, a, b, historical, refs, positives, rivals, only_a, only_b = join
    qcontrast = q[qref[a]].astype(np.float64) - q[qref[b]].astype(np.float64)
    kcontrast = keys[refs[only_a]].astype(np.float64).mean(axis=0) - keys[refs[only_b]].astype(np.float64).mean(axis=0)
    for axis in (0, 64, 191, 383):
        independent = (sum(float(keys[refs[j], axis]) for j in only_a) / len(only_a) -
                       sum(float(keys[refs[j], axis]) for j in only_b) / len(only_b))
        require(abs(independent - kcontrast[axis]) < 1e-12, "same-sealed-ordinal-key-centroid-geometry")
    return geo.Case(who, bool(historical), (len(positives), len(rivals)), len(positives & rivals), len(refs),
                    qcontrast, kcontrast)


def measure(geo, joined, reserve_pin, materialize):
    require([len(it[4]) for it in joined if it[3] and len(it[4]) > 208] == [246] and
            all(len(it[4]) <= 208 for it in joined if not it[3]), "same-e539-one-width246-and-new-candidate-geometry")
    deadline = perf_counter() + geo.DEADLINE_S
    by_component = {item[0]: item for item in joined}
    roles = selector.freeze_roles([(x[0], bool(x[3])) for x in joined], geo, reserve_pin)
    frozen_roles = {"reference_sha256": geo.commitment(roles.reference),
                    "reduced_pool_sha256": geo.commitment(roles.candidates),
                    "same_original_128_audit_sha256": reserve_pin}
    before = [materialize(by_component[c]) for c in roles.anchor + roles.reference + roles.candidates]
    state, wait = selector.select(geo, roles, before)
    if state is None:
        return {**frozen_roles, **wait}
    geo.limited(deadline)
    # Exactly the sealed original fit reserve. Never materialize it for the selector.
    exact_audit = [materialize(by_component[c]) for c in roles.audit]
    audited = selector.evaluate(geo, roles, before, exact_audit, state, wait)
    geo.limited(deadline)
    return {**frozen_roles, **audited}


def execute(a):
    started = perf_counter()
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "2"
    parent = e539_source(a.e539_source)
    pins = parent.manifest(HERE, MANIFEST, a.stage_sha256, ROSTER)
    wire, prev, geo = parent.pinned_modules(a.e525_v2_source)
    old = parent.parent_receipt(wire, wire.read(a.e525_safe_stop, parent.E525_SAFE_STOP, 128 * 1024))
    plan = parent.read_plan(wire, a.existing_approved_plan, old)
    exact_e539 = json.loads(wire.read(a.e539_safe, E539_AGGREGATE, 256 * 1024))
    expected_reserve = verify_e539(wire, parent, exact_e539)
    del exact_e539
    require((geo.RIDGE, geo.RESERVE, geo.SLOTS, geo.EFFECT, geo.RELATIVE_RANK, geo.CUT) ==
            (2.**-10, 128, 261, .02, 2.**-15, 2.**-20) and geo.CEILINGS == parent.CEILINGS_OLD and
            selector.CEILINGS == parent.CEILINGS_NEW, "unchanged-numerical-scope-and-fixed-controls")
    orig = prev.bind_original_source(wire.HPG_ROOT)
    from threadpoolctl import threadpool_info, threadpool_limits
    with threadpool_limits(limits=2):
        qref, q, key, joined = prev.read_original_fit(orig, wire.HPG_ROOT, plan)
        thread = threadpool_info()
        require(thread and all(type(x["num_threads"]) is int and 0 < x["num_threads"] <= 2 for x in thread),
                "two-math-thread-in-place-fit-process")
        result = measure(geo, joined, expected_reserve, lambda item: one_case(item, qref, q, key, geo))
    receipt = {
        "study": STUDY, "role": "fit", "stage_sha256": a.stage_sha256, "protocol_sha256": pins["PROSPECTIVE_E545.md"],
        "e539_stage_sha256": E539_STAGE, "e539_exact_aggregate_sha256": E539_AGGREGATE,
        "e525_source_stage_sha256": parent.E525_V2_STAGE, "e525_exact_prior_stop_sha256": parent.E525_SAFE_STOP,
        "e525_v3_owner_reconciliation_receipt_sha256": parent.E525_V3_SAFE_OWNER,
        "e525_v3_owner_source_stage_sha256": parent.E525_V3_SOURCE,
        "same_audited_original_fit_descriptor_sha256": parent.E525_PLAN, "same_original_fit_lease_sha256": parent.E525_FIT_LEASE,
        "previous_audit_reserve_exact_sha256": expected_reserve, "additional_fit_history_reference_count": 128,
        "original_fit_features_kept_in_place": True, "no_native_artifact_moved": True, "no_weights_predictions_or_held_opened": True,
        "no_learner_training_or_held_role_scoring": True, "known_math_threads": [x["num_threads"] for x in thread],
        "seconds": perf_counter() - started, "result": result,
    }
    print(wire.write_new(a.output, wire.emit(receipt)))


def main():
    p = ArgumentParser(description=__doc__)
    for key in ("e539-source", "e539-safe", "e525-v2-source", "e525-safe-stop", "existing-approved-plan", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage-sha256", required=True)
    try:
        execute(p.parse_args())
    except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, IndexError) as error:
        code = str(error)
        raise SystemExit(code if re.fullmatch(r"e(?:545|539|525v2|525)-[A-Za-z0-9_-]+", code) else
                         "e545-authenticated-in-place-fit-source-stop") from None


if __name__ == "__main__":
    main()
