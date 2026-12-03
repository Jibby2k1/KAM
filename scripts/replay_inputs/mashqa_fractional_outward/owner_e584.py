"""Owner-only E584 enclosure over the exact inherited E545/E569 fit geometry."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
STUDY = "kam-mashqa-e584-fractional-quota-dual-enclosure-v1"
E569_STAGE = "e7a4e1358c261ebd7f8c281162a5e4389606d6382ba6d4a680ed81f76db98e80"
E569_SAFE = "7d448b8877e644ab677ab497246a4089154105fc87287e8cbca378b8a0ba55cd"
E569_OWNER = "18f1f6674c8a9fe2b1e4db751429e660792fe34a833fa6ce662d201fcc14bd80"
E569_NUMERICAL = "3eb652b6e12def0b0474f77019a3e8ef942385064297d95a8738a560999ec96e"
E577_STAGE = "24e1e9c77ce487f2df846f25ffa15e6d93aae675479beb031c6960a3c67d3494"
MATCH = ("reference", "audit")
STAGE_ROSTER = {"PROSPECTIVE_E584.md", "README.md", "outward.py", "witness.py", "owner_e584.py",
                "fixture_e584.py", "generated.safe.json", "check.sh"}
OPTIMIZER_TIME_PER_MOMENT = 120.0


def need(ok, reason):
    if not ok:
        raise ValueError("e584-" + reason)


def pinned_source(root, name, expected, members=None):
    need(root.is_absolute() and root.resolve(strict=True) == root and root.is_dir(), "canonical-source-root")
    path = root / name
    need(path.is_file() and path.resolve(strict=True) == path and path.stat().st_size <= 16384,
         "bounded-exact-source-manifest")
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, "exact-source-manifest")
    pins = {}
    for row in raw.decode("ascii").splitlines():
        pin, member = row.split("  ", 1)
        item = root / member
        need(re.fullmatch(r"[A-Za-z0-9_.-]+", member) and member not in pins and item.is_file() and
             item.resolve(strict=True) == item and item.stat().st_size <= 2 * 1024 * 1024 and
             sha256(item.read_bytes()).hexdigest() == pin, "exact-source-member")
        pins[member] = pin
    need(members is None or set(pins) == members, "complete-exact-stage-roster")
    return pins


def bind_e569(root):
    pins = pinned_source(root, "E569_STAGE.sha256", E569_STAGE)
    need(pins["owner_e569.py"] == E569_OWNER and pins["numerical_e569.py"] == E569_NUMERICAL,
         "exact-e569-python-sources")
    sys.path.insert(0, str(root))
    parent = import_module("owner_e569")
    numerical = import_module("numerical_e569")
    need(all(Path(module.__file__).resolve() == root / (module.__name__ + ".py")
             for module in (parent, numerical)) and set(pins) == parent.ROSTER, "e569-module-origin")
    return parent, numerical


def previous_census(doc, parent):
    fixed = {
        "study": parent.STUDY, "role": "existing-fit-history", "stage_sha256": E569_STAGE,
        "e545_exact_safe_aggregate_sha256": parent.E545_AGGREGATE,
        "e545_source_manifest_sha256": parent.E545_STAGE,
        "e545_original_decision_preserved": "matched_fit_reserve_manipulation_missed",
        "registered_comparison_threshold": 0.02, "archive_hash_baseline_from_safe_aggregate_only": True,
        "exact_archived_role_and_quota_commitments_replayed": True,
        "candidate_selection_or_training_reran": False, "selected_identities_opened_or_emitted": False,
        "weights_predictions_held_or_new_source_opened": False,
    }
    need(all(type(doc.get(k)) is type(v) and doc[k] == v for k, v in fixed.items()),
         "immutable-e569-role-and-baseline")
    summary = doc["common_pool"]
    need((summary["anchors"], summary["candidates"], summary["exact_quota_slots"],
          summary["nonzero_quota_strata"], summary["ridge"]) == (235, 849, 261, 117, 2.0**-10) and
         set(doc["moments"]) == set(MATCH) and
         all(doc["moments"][r]["target_rows"] == 128 for r in MATCH), "immutable-e569-census")


def bound_all(parent, legacy, geo, selector, joined, reserve, history, prior, materialize):
    import numpy as np
    from outward import raw_tensor_gram, schur_enclosure
    from witness import analyze_moment

    need([len(r[4]) for r in joined if r[3] and len(r[4]) > 208] == [246] and
         all(len(r[4]) <= 208 for r in joined if not r[3]), "same-e569-width-frame")
    records = {item[0]: item for item in joined}
    roles = selector.freeze_roles([(row[0], bool(row[3])) for row in joined], geo, reserve)
    need(geo.commitment(roles.reference) == history["reference_sha256"] and
         geo.commitment(roles.candidates) == history["reduced_pool_sha256"] and
         geo.commitment(roles.audit) == history["same_original_128_audit_sha256"], "same-e569-role-streams")
    archived_hash = parent.baseline_summaries(history)
    need(all(prior["moments"][r]["historical_hash_gain"] == archived_hash[r]["gain"] and
             prior["moments"][r]["historical_hash_residual"] == archived_hash[r]["end_mean"] for r in MATCH),
         "same-archived-hash-scalars-on-both-moments")
    before = [materialize(records[c]) for c in roles.anchor + roles.reference + roles.candidates]
    x, y, basis, anchors, pool, ref, strata, quota = parent.prepare_frame(geo, selector, roles, before, history)
    need((len(anchors), len(pool), len(ref), sum(quota.values()), len(quota)) == (235, 849, 128, 261, 117),
         "same-e569-exact-quotas")
    _, early_gram = selector.grams(x, y, basis)
    audit_rows = [materialize(records[c]) for c in roles.audit]
    need(tuple(case.component for case in audit_rows) == roles.audit and
         not any(case.historical for case in audit_rows), "lock-matched-audit-geometry")
    ax, ay = selector.features(audit_rows, geo)
    all_x, all_y = np.vstack((x, ax)), np.vstack((y, ay))
    _, gram = selector.grams(all_x, all_y, basis)
    prefix_error = float(np.max(np.abs(gram[:len(x), :len(x)] - early_gram)))
    need(prefix_error <= 1e-13, "same-e569-before-audit-feature-gram")
    audit = list(range(len(before), len(before) + len(audit_rows)))
    scope = {"reference": ref, "audit": audit}
    p_common, p_by_role = legacy.calculate(geo.conditional, gram, anchors, pool, scope,
                                           strata, quota, geo.RIDGE, archived_hash)
    need(all(abs(p_by_role[r][k] - prior["moments"][r][k]) <= legacy.TOL for r in MATCH for k in
             ("pool_gain_cholesky", "top_energy_quota_mass", "replayed_anchor_only_mean_residual"))
         and abs(p_common["rounded_conditional_min_eigenvalue"] -
                 prior["common_pool"]["rounded_conditional_min_eigenvalue"]) <= legacy.TOL,
         "archived-e569-numeric-operator-replay")
    order = anchors + pool + ref + audit
    projected = (all_x @ basis.T)[order]
    keys = all_y[order]
    archived_lift = gram[np.ix_(order, order)]
    schur, rounding = schur_enclosure(archived_lift, raw_tensor_gram(projected, keys), len(anchors), geo.RIDGE)
    condensed = geo.conditional(gram, anchors, pool + ref + audit)
    n = len(pool)
    block = condensed[:n, :n]
    K_nominal = (block + block.T) * 0.5
    results = {}
    for j, role in enumerate(MATCH):
        sl = slice(n + 128 * j, n + 128 * (j + 1))
        cross = condensed[sl, :n].T.copy()
        K_bounds = tuple(side[:n, :n] for side in schur)
        cross_bounds = tuple(side[sl, :n].T for side in schur)
        results[role] = analyze_moment(K_nominal, cross, K_bounds, cross_bounds,
                                       strata, quota, geo.RIDGE, archived_hash[role]["gain"],
                                       deadline=perf_counter() + OPTIMIZER_TIME_PER_MOMENT)
    return rounding | {"same_e569_prefix_gram_max_difference": prefix_error,
                       "anchor_count": 235, "candidate_count": 849,
                       "fixed_integer_quota_slots": 261, "nonzero_quota_strata": 117}, results


def execute(args):
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    pins = pinned_source(HERE, "E584_STAGE.sha256", args.stage_sha256, STAGE_ROSTER)
    parent, legacy = bind_e569(args.e569_source)
    e545 = parent.pinned_e545(args.e545_source)
    e539 = e545.e539_source(args.e539_source)
    wire, previous, geo = e539.pinned_modules(args.e525_v2_source)
    own_prior = json.loads(wire.read(args.e569_safe, E569_SAFE, 256 * 1024))
    previous_census(own_prior, parent)
    before = e539.parent_receipt(wire, wire.read(args.e525_safe_stop, e539.E525_SAFE_STOP, 128 * 1024))
    plan = e539.read_plan(wire, args.existing_approved_plan, before)
    prior = json.loads(wire.read(args.e539_safe, e545.E539_AGGREGATE, 256 * 1024))
    reserve = e545.verify_e539(wire, e539, prior)
    doc = json.loads(wire.read(args.e545_safe, parent.E545_AGGREGATE, 256 * 1024))
    history = parent.verify_original_receipt(doc, e539, e545, reserve)
    need(e545.selector.COUNTS == parent.SCOPE and
         (geo.RIDGE, geo.RESERVE, geo.SLOTS, geo.RELATIVE_RANK, geo.CUT) ==
         (2.0**-10, 128, 261, 2.0**-15, 2.0**-20) and e545.selector.CEILINGS == e539.CEILINGS_NEW,
         "same-e569-numerical-source-contract")
    source = previous.bind_original_source(wire.HPG_ROOT)
    import numpy as np
    import scipy
    import_module("witness")  # Initialize both math libraries before verifying the thread cap.
    from threadpoolctl import threadpool_info, threadpool_limits
    started = perf_counter()
    with threadpool_limits(limits=2):
        qref, q, keys, joined = previous.read_original_fit(source, wire.HPG_ROOT, plan)
        pools = threadpool_info()
        need(pools and all(type(item["num_threads"]) is int and 0 < item["num_threads"] <= 2 for item in pools),
             "verified-math-threads")
        common, moments = bound_all(parent, legacy, geo, e545.selector, joined, reserve, history, own_prior,
                                    lambda item: e545.one_case(item, qref, q, keys, geo))
    answer = {
        "study": STUDY, "stage_sha256": args.stage_sha256, "protocol_sha256": pins["PROSPECTIVE_E584.md"],
        "e569_stage_sha256": E569_STAGE, "e569_exact_safe_sha256": E569_SAFE, "e577_stage_sha256": E577_STAGE,
        "role": "existing-fit-history", "geometry": "exact real Gram of reproduced binary64 projected features",
        "rounded_anchor_basis_error_enclosed_to_an_unrounded_geometry": False,
        "archived_ideal_hash_error_bound_available": False,
        "new_selector_or_learner": False, "design_weights_trial_values_or_ids_emitted": False,
        "no_held_or_new_source_opened": True, "sample_confidence_interval": None,
        "immutable_e545_original_decision": history["decision"], "operator": common,
        "moments": moments, "verified_math_threads": [v["num_threads"] for v in pools],
        "stack_numpy": np.__version__, "stack_scipy": scipy.__version__,
        "seconds": perf_counter() - started,
    }
    print(wire.write_new(args.output, wire.emit(answer)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--stage-sha256", required=True)
    for path in ("e569-source", "e569-safe", "e545-source", "e545-safe", "e539-source", "e539-safe",
                 "e525-v2-source", "e525-safe-stop", "existing-approved-plan", "output"):
        cli.add_argument("--" + path, type=Path, required=True)
    try:
        execute(cli.parse_args())
    except (AttributeError, KeyError, TypeError, ValueError, OSError, RuntimeError, ImportError, IndexError) as error:
        message = str(error)
        controlled = re.fullmatch(r"(?:e(?:584|569|545|539|525v2|525)|fractional-dual)-[A-Za-z0-9_-]+", message)
        raise SystemExit(message if controlled else "e584-authenticated-owner-replay-stop") from None


if __name__ == "__main__":
    main()
