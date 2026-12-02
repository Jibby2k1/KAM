"""Owner-only ContractNLI grade for the sealed CPU rank-truncation diagnostic."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
import math
import os
from pathlib import Path
import stat

import numpy as np

from e424_io import stage_lock
import supplement_e433 as inherited
from metrics_supplement_e433 import PairClusters


ROOT = Path(__file__).resolve().parent
STUDY = "kam-contractnli-owner-rank-truncation-e445-v1"
SCORE_STUDY = "kam-contractnli-rank-truncation-e445-v1"
PROTOCOL = "4920a227a482968fa4b383b8a9797e6c53c4cb5a73eaab5b333bf77ea1474a1e"
MANIFEST = "E445_OWNER_GRADE.sha256"
INHERITED_FILES = {
    'grade_e430.py': '09989e440048c7c8eabe574d295fbea38080294d73302ac1dcf1a8dfdb2e8892',
    'metrics_e430.py': 'bfdb49ba182ed0fa4bb6d22d1d87bbf133bb7ed8ddd09343363f5309b71070de',
    'e424_io.py': 'd0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841',
    'supplement_e433.py': 'c2a5b59e747b00fa562e6e5a50e5e6418ef05bea31c0251f53d8a8c6700f9566',
    'metrics_supplement_e433.py': 'f78353a0dad7f1da2831298d351c402ae42d873dd91c9ac4d80df984d5ed5df1',
    'fixture_supplement_e433.py': '5797061eb3eb5a2ee5b99a4de8afaa1be9b221a91f3a8275850cef8a944aca89',
}
FILES = set(INHERITED_FILES) | {"PROSPECTIVE_E445.md", "grade_e445.py", "fixture_grade_e445.py",
                               "GENERATED_GRADE_E445.safe.json", "GRADE_HANDOFF_E445.md"}
SCORE_FIELDS = {
    "study", "protocol_sha256", "stage_sha256", "role", "parent_e433_selection_sha256",
    "parent_e433_rank_sha256", "parent_e430_rank_sha256", "encoding_sha256", "token_receipt_sha256",
    "candidate_occurrences", "endpoints", "known_endpoints", "widths", "seeds", "score_data_sha256",
    "diagnostics_by_seed", "portability", "no_gold_opened",
}
DIAGNOSTIC_FIELDS = {"seed", "minimum_singular_value", "singular_values_descending", "width_diagnostics"}
WIDTH_DIAGNOSTIC = {"frobenius_residual_relative_to_full", "max_row_l2_shift", "score_change_bound_for_unit_keys",
                    "observed_max_abs_logit_change", "observed_changes_within_normalized_bound"}
PORTABILITY_FIELDS = {"max_abs_score_error", "query_seed_total", "exact_full_rank_lists", "exact_top5_rank_lists",
                      "portable_rank_gate_passed"}
PATH_FIELDS = {"source_aggregate", "source_verifier", "e430_rank_receipt", "e430_rank_data", "e433_rank_receipt",
               "e433_rank_data", "held_token_receipt", "held_tokens", "owner_offsets", "owner_key", "score_dir"}
PIN_FIELDS = {"e433_rank_sha256", "encoding_sha256", "score_receipt_sha256"}
WIDTHS = (17, 16, 8, 4)
ROLES = ("dev", "test")
DRAWS = 20_000
BOOTSTRAP = {"dev": 445191, "test": 445091}
MARGIN_PP = -3.
TWIN_METRICS = ("strict_exclusive_reversal", "joint_strict_and_both_complete@5")
ENDPOINT_METRICS = ("complete@5", "macro_average_precision")
PRIMARY = ("strict_exclusive_reversal", "complete@5", "joint_strict_and_both_complete@5")
original = inherited.original
metrics = inherited.parent
need = original.need


def verify_stage(expected):
    names = stage_lock(ROOT, MANIFEST, expected, FILES)
    need(names["PROSPECTIVE_E445.md"] == PROTOCOL
         and all(names[name] == pin for name, pin in INHERITED_FILES.items()), "e445-locked-owner-source")


def role_inputs(path, pin, role):
    obj = original.read_doc(path, pin, maximum=32_768, private=True)
    need(set(obj) == PATH_FIELDS | PIN_FIELDS | {"role"} and obj["role"] == role
         and all(original.is_pin(obj[key]) for key in PIN_FIELDS)
         and all(type(obj[key]) is str and Path(obj[key]).is_absolute() for key in PATH_FIELDS),
         "e445-exact-role-input-pack")
    return {**obj, **{key: Path(obj[key]) for key in PATH_FIELDS}}


def pass_99(numerator, denominator):
    return denominator > 0 and 100 * numerator >= 99 * denominator


def recompute_portability(new, old, new_order, old_order, offsets):
    spans = list(zip(offsets[:-1], offsets[1:], strict=True))
    full = sum(np.array_equal(a[lo:hi], b[lo:hi]) for a, b in zip(new_order, old_order, strict=True)
               for lo, hi in spans)
    top = sum(np.array_equal(a[lo:min(hi, lo+5)], b[lo:min(hi, lo+5)])
              for a, b in zip(new_order, old_order, strict=True) for lo, hi in spans)
    maximum = float(np.max(np.abs(new - old)))
    total = len(new) * len(spans)
    return {"max_abs_score_error": maximum, "query_seed_total": total, "exact_full_rank_lists": full,
            "exact_top5_rank_lists": top, "portable_rank_gate_passed": pass_99(top, total) and maximum <= .002}


def audit_header(doc, args, role, paths, scope, rows, candidates, old_rank_pin, token_pin):
    want = {"study": SCORE_STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.score_stage_sha256,
            "role": scope["prefix"], "parent_e433_selection_sha256": args.e433_selection_sha256,
            "parent_e433_rank_sha256": paths["e433_rank_sha256"], "parent_e430_rank_sha256": old_rank_pin,
            "encoding_sha256": paths["encoding_sha256"], "token_receipt_sha256": token_pin,
            "candidate_occurrences": candidates, "endpoints": rows, "known_endpoints": rows,
            "widths": list(WIDTHS), "seeds": list(metrics.SEEDS), "no_gold_opened": True}
    need(role == paths["role"] and set(doc) == SCORE_FIELDS and original.is_pin(doc["score_data_sha256"])
         and all(type(doc[k]) is type(v) and doc[k] == v for k, v in want.items()),
         "e445-score-identity-or-frozen-roster")
    note = doc["portability"]
    need(type(note) is dict and set(note) == PORTABILITY_FIELDS and type(note["portable_rank_gate_passed"]) is bool
         and all(type(note[key]) is int for key in ("query_seed_total", "exact_full_rank_lists", "exact_top5_rank_lists"))
         and inherited.numeric_metric(note["max_abs_score_error"], 0, math.inf), "e445-portability-header-shape")


def sealed_scores(raw, offsets):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        need(len(z.files) == 3 and set(z.files) == {"scores", "candidate_indptr", "ranked_ordinals"},
             "e445-score-array-roster")
        x, p, r = (z[key] for key in ("scores", "candidate_indptr", "ranked_ordinals"))
    need(x.shape == r.shape == (len(WIDTHS), len(metrics.SEEDS), int(offsets[-1]))
         and x.dtype == np.float64 and r.dtype == np.int32 and p.dtype == np.int64
         and np.array_equal(p, offsets) and np.isfinite(x).all(), "e445-exact-score-geometry")
    for field, order in zip(x, r, strict=True):
        need(np.array_equal(metrics.exact_ranks(field, offsets), order), "e445-stable-rank-array-parity")
    return x, r


def audit_diagnostics(notes, scores):
    number = inherited.numeric_metric
    need(type(notes) is list and len(notes) == len(metrics.SEEDS), "e445-svd-seed-roster")
    for j, (seed, note) in enumerate(zip(metrics.SEEDS, notes, strict=True)):
        need(type(note) is dict and set(note) == DIAGNOSTIC_FIELDS and type(note["seed"]) is int
             and note["seed"] == seed, "e445-svd-seed-identity")
        singular = note["singular_values_descending"]
        need(type(singular) is list and len(singular) == WIDTHS[0]
             and all(number(x, 0., math.inf) for x in singular)
             and all(a >= b for a, b in zip(singular[:-1], singular[1:], strict=True))
             and singular[0] > 0 and note["minimum_singular_value"] == singular[-1],
             "e445-svd-singular-spectrum")
        rows = note["width_diagnostics"]
        need(type(rows) is dict and set(rows) == {str(k) for k in WIDTHS}, "e445-svd-width-roster")
        denominator = math.hypot(*singular)
        for i, width in enumerate(WIDTHS):
            row = rows[str(width)]
            need(type(row) is dict and set(row) == WIDTH_DIAGNOSTIC
                 and row["observed_changes_within_normalized_bound"] is True
                 and all(number(row[k], 0., math.inf) for k in WIDTH_DIAGNOSTIC
                         if k != "observed_changes_within_normalized_bound"), "e445-svd-width-fields")
            expected_residual = math.hypot(*singular[width:]) / denominator
            observed = float(np.max(np.abs(scores[i, j] - scores[0, j])))
            bound = row["score_change_bound_for_unit_keys"]
            need(math.isclose(row["frobenius_residual_relative_to_full"], expected_residual,
                              abs_tol=1e-10, rel_tol=1e-8)
                 and bound == 20. * row["max_row_l2_shift"]
                 and observed == row["observed_max_abs_logit_change"]
                 and observed <= bound * (1. + 2e-6) + 1e-10, "e445-svd-or-observed-score-displacement")


def blind_role(args, role, paths, parent_fit):
    scope = original.SOURCE[role]
    old_pin, arrays_pin = inherited.PARENT_SCORE[role]
    provenance = original.read_doc(paths["source_aggregate"], scope["aggregate"])
    source_verifier = original.read_doc(paths["source_verifier"], scope["verifier"])
    candidates = original.verify_source(scope, role, provenance, source_verifier)
    ancestor, direct_fit, train_keys = parent_fit
    old_rank = original.read_doc(paths["e430_rank_receipt"], old_pin, private=True)
    original.verify_release(old_rank, ancestor, inherited.PARENT_STAGE, inherited.PARENT_SELECTION,
                            scope, provenance, candidates)
    need(old_rank["ranking_sha256"] == arrays_pin, "e445-e430-exact-array-pin")
    direct = original.read_doc(paths["e433_rank_receipt"], paths["e433_rank_sha256"], private=True)
    inherited.verify_direct_release(direct, direct_fit, args.e433_selection_sha256, old_rank, old_pin)
    rows = old_rank["rows"]
    historic, offsets, _ = original.load_ranks(original.read(paths["e430_rank_data"], arrays_pin,
                                                               original.MAX_BINARY, private=True), rows, candidates)
    old_scores, old_order = inherited.read_direct_scores(
        original.read(paths["e433_rank_data"], direct["ranking_sha256"], original.MAX_BINARY, private=True),
        rows, candidates, offsets)

    token_pin = old_rank["blind_artifacts"]["token_receipt_sha256"]
    token = original.read_doc(paths["held_token_receipt"], token_pin, private=True)
    original.verify_token_receipt(token, scope, provenance, old_rank)
    tokens = original.read(paths["held_tokens"], token["tokens_sha256"], original.MAX_BINARY, private=True)
    original.verify_references(tokens, token, offsets)
    _, held_keys = inherited.template_keys(tokens, token)
    audit = inherited.score_audit(old_scores, old_order, offsets, historic, held_keys, train_keys, direct)
    need(audit["all_assessed_endpoints_seen_during_fit"] is True and audit["known_endpoints"] == rows,
         "e445-exact-known-template-roster")

    score_dir = paths["score_dir"]
    inherited.strict_directory(score_dir, {"rank.safe.json", "ranking.private.npz"})
    directory = score_dir.stat(follow_symlinks=False)
    need(score_dir == score_dir.resolve() and directory.st_uid == os.geteuid()
         and stat.S_IMODE(directory.st_mode) == 0o700, "e445-private-score-directory-custody")
    report = original.read_doc(score_dir / "rank.safe.json", paths["score_receipt_sha256"], private=True)
    audit_header(report, args, role, paths, scope, rows, candidates, old_pin, token_pin)
    cpu, cpu_order = sealed_scores(original.read(score_dir / "ranking.private.npz", report["score_data_sha256"],
                                               original.MAX_BINARY, private=True), offsets)
    audit_diagnostics(report["diagnostics_by_seed"], cpu)
    comparison = recompute_portability(cpu[0], old_scores, cpu_order[0], old_order, offsets)
    need(comparison == report["portability"], "e445-recomputed-numeric-portability")
    metadata = original.read_doc(paths["owner_offsets"], token["owner_offset_geometry_sha256"],
                                 48_000_000, private=True)
    identifiers = original.verify_row_coordinates(metadata, scope, provenance, offsets)
    return {"scope": scope, "provenance": provenance, "report": report, "ids": identifiers, "keys": held_keys,
            "score_receipt_sha256": paths["score_receipt_sha256"], "offsets": offsets, "scores": cpu,
            "order": cpu_order, "old_scores": old_scores, "old_order": old_order, "portability": comparison,
            "seen_template_audit": audit}


def observations(scores, order, offsets, twins):
    # All lanes use inherited exact E430 score comparisons and stable ordinal ranks.
    n_axis = scores.shape[0]
    raw = {name: [] for name in TWIN_METRICS + ENDPOINT_METRICS}
    ties = []
    need(len(offsets) == 2 * len(twins) + 1, "e445-exact-twin-endpoint-roster")
    for i, twin in enumerate(twins):
        lo, middle, hi = offsets[2*i:2*i+3]
        aa, bb = scores[:, lo:middle], scores[:, middle:hi]
        own, rival = sorted(set(twin.support_a) - set(twin.support_b)), sorted(set(twin.support_b) - set(twin.support_a))
        need(middle - lo == hi - middle and own and rival, "e445-exact-exclusive-geometry")
        a, _ = metrics.endpoint(aa, order[:, lo:middle], twin.support_a)
        b, _ = metrics.endpoint(bb, order[:, middle:hi], twin.support_b)
        strict_a, ties_a = metrics.trait(aa, own, rival)
        strict_b, ties_b = metrics.trait(bb, rival, own)
        strict = strict_a & strict_b
        raw[TWIN_METRICS[0]].append(strict)
        raw[TWIN_METRICS[1]].append(strict & a["complete@5"] & b["complete@5"])
        for name in ENDPOINT_METRICS:
            raw[name].extend((a[name], b[name]))
        ties.append(ties_a + ties_b)
    need(n_axis > 0 and all(values for values in raw.values()), "e445-nonempty-assessment")
    return {key: np.stack(value, axis=1) for key, value in raw.items()}, np.stack(ties, axis=1)


def tallies(cpu, original_values):
    result = {}
    for key in PRIMARY:
        eq = cpu[key] == original_values[key]
        result[key] = {"agreements": int(eq.sum()), "trials": int(eq.size),
                       "agreements_by_seed": eq.sum(axis=1).tolist(),
                       "agreement_fraction": float(eq.mean()),
                       "at_least_99_percent": pass_99(int(eq.sum()), int(eq.size))}
    return result


def assess_role(role, blind, owner_key, *, draws=DRAWS):
    scope, provenance, offsets = (blind[k] for k in ("scope", "provenance", "offsets"))
    twins = original.verify_key(owner_key, scope, provenance, blind["ids"], offsets)
    pair_keys = inherited.authorized_template_pairs(owner_key, blind["keys"], scope["template_pairs"])
    clusters = PairClusters(pair_keys, BOOTSTRAP[role], draws)
    # Flatten width and seed only for endpoint bookkeeping. Keep exact seed pairing for changes.
    shape = (len(WIDTHS) * len(metrics.SEEDS), int(offsets[-1]))
    all_raw, ties = observations(blind["scores"].reshape(shape), blind["order"].reshape(shape), offsets, twins)
    old, _ = observations(blind["old_scores"], blind["old_order"], offsets, twins)
    width_raw = {w: {key: value[i*len(metrics.SEEDS):(i+1)*len(metrics.SEEDS)]
                     for key, value in all_raw.items()} for i, w in enumerate(WIDTHS)}
    out = {}
    for key in TWIN_METRICS + ENDPOINT_METRICS:
        outcome = {}
        for w in WIDTHS:
            value = width_raw[w][key]
            row = {"pooled": float(value.mean()), "by_seed": value.mean(axis=1).tolist(),
                   "raw_sums_by_seed": value.sum(axis=1, dtype=np.float64).tolist()}
            if w != WIDTHS[0]:
                delta = value.astype(np.float64) - width_raw[WIDTHS[0]][key]
                # Each contract has exactly two endpoints. A mean preserves endpoint weights.
                if key in ENDPOINT_METRICS:
                    delta = delta.reshape(len(metrics.SEEDS), len(twins), 2).mean(axis=2)
                row["paired_width_minus_17"] = clusters.interval(delta)
            outcome[str(w)] = row
        out[key] = {"unit": "twin" if key in TWIN_METRICS else "endpoint",
                    "rows": width_raw[17][key].shape[1], "widths": outcome}
    lower = {key: out[key]["widths"]["16"]["paired_width_minus_17"]
             ["crossed_template_pair_seed_one_sided_lower95_pp"] for key in PRIMARY}
    return {"twins": len(twins), "endpoints": 2 * len(twins), "unordered_template_pair_clusters": len(clusters.counts),
            "largest_template_pair_cluster_twins": int(clusters.counts.max()),
            "bootstrap": {"draws": draws, "template_pair_seed": BOOTSTRAP[role],
                          "paired_training_seed_resample_seed": BOOTSTRAP[role] + 1,
                          "estimand": "equal native twin or endpoint weights"},
            "metrics": out,
            "strict_exact_tie_comparisons_by_width_and_seed":
                ties.reshape(len(WIDTHS), len(metrics.SEEDS), len(twins)).sum(axis=2).tolist(),
            "rank16_registered_lower95_pp": lower if role == "test" else None,
            "rank16_registered_endpoint_margin_pass": {k: x > MARGIN_PP for k, x in lower.items()}
                if role == "test" else None,
            "decision_portability": tallies(width_raw[17], old)}


def joint_portability(blind, reductions):
    total = sum(blind[role]["portability"]["query_seed_total"] for role in ROLES)
    top = sum(blind[role]["portability"]["exact_top5_rank_lists"] for role in ROLES)
    full = sum(blind[role]["portability"]["exact_full_rank_lists"] for role in ROLES)
    error = max(blind[role]["portability"]["max_abs_score_error"] for role in ROLES)
    matching = {}
    for key in PRIMARY:
        n = sum(reductions[role]["decision_portability"][key]["agreements"] for role in ROLES)
        d = sum(reductions[role]["decision_portability"][key]["trials"] for role in ROLES)
        matching[key] = {"agreements": n, "trials": d, "agreement_fraction": n / d,
                         "at_least_99_percent": pass_99(n, d)}
    return {"max_abs_score_error": error, "query_seed_total": total, "exact_full_rank_lists": full,
            "exact_top5_rank_lists": top, "exact_top5_rank_fraction": top / total,
            "max_logit_error_passed": error <= .002, "top5_rank_agreement_passed": pass_99(top, total),
            "decisions": matching,
            "portable_reproduction_passed": error <= .002 and pass_99(top, total)
                and all(matching[key]["at_least_99_percent"] for key in ("complete@5", "strict_exclusive_reversal"))}


def owner(args, *, draws=DRAWS):
    verify_stage(args.stage_sha256)
    need(all(map(original.is_pin, (args.score_stage_sha256, args.e433_selection_sha256))),
         "e445-exact-stage-and-selection-pins")
    prior = original.read_doc(args.e430_selection, inherited.PARENT_SELECTION, private=True)
    direct, known = inherited.audit_fit(args.e433_selection_dir, args.e433_selection_sha256, prior)
    inherited.validate_fit_templates(args.fit_token_receipt, args.fit_tokens, prior, known)
    bound = {role: role_inputs(getattr(args, role + "_inputs"), getattr(args, role + "_inputs_sha256"), role)
             for role in ROLES}
    need(all(bound["dev"][key] != bound["test"][key] for key in PATH_FIELDS | PIN_FIELDS),
         "e445-role-custody-collision")
    blind = {role: blind_role(args, role, bound[role], (prior, direct, known)) for role in ROLES}

    # Do not open either owner key until both roles' score seals and occurrence orders have passed.
    reductions = {}
    for role in ROLES:
        source = blind[role]["provenance"]
        key = original.read_doc(bound[role]["owner_key"], source["owner_key_sha256"], 8_000_000, private=True)
        reductions[role] = assess_role(role, blind[role], key, draws=draws)
    portable = joint_portability(blind, reductions)
    cpu_width_gate = all(reductions["test"]["rank16_registered_endpoint_margin_pass"].values())
    output_roles = {}
    for role in ROLES:
        verified = blind[role]
        report = verified["report"]
        output_roles[role] = {"source_aggregate_sha256": verified["scope"]["aggregate"],
                              "candidate_occurrences": report["candidate_occurrences"],
                              "rank_receipt_sha256": verified["score_receipt_sha256"],
                              "e433_rank_sha256": report["parent_e433_rank_sha256"],
                              "e430_rank_sha256": report["parent_e430_rank_sha256"],
                              "numerical_portability": verified["portability"],
                              "known_template_audit": verified["seen_template_audit"],
                              "score_displacement_by_seed": report["diagnostics_by_seed"], **reductions[role]}
    return original.write_output(args.output, {
        "study": STUDY, "protocol_sha256": PROTOCOL, "stage_sha256": args.stage_sha256,
        "score_stage_sha256": args.score_stage_sha256, "parent_e433_selection_sha256": args.e433_selection_sha256,
        "safe_aggregate_only": True, "both_score_releases_validated_before_owner_keys": True,
        "widths": list(WIDTHS), "seeds": list(metrics.SEEDS), "roles": output_roles,
        "portability_across_both_roles": portable, "registered_role": "test", "margin_pp": MARGIN_PP,
        "rank16_cpu_width_margin_passed": cpu_width_gate,
        "rank16_registered_portable_retention_passed": cpu_width_gate and portable["portable_reproduction_passed"],
        "width8_width4_descriptive_only": True, "previous_study_decisions_changed": False,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for k in ("e430-selection", "e433-selection-dir", "fit-token-receipt", "fit-tokens", "dev-inputs",
              "test-inputs", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("stage-sha256", "score-stage-sha256", "e433-selection-sha256", "dev-inputs-sha256",
              "test-inputs-sha256"):
        parser.add_argument("--" + k, required=True)
    try:
        print(owner(parser.parse_args()))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, OverflowError) as error:
        message = str(error)
        if type(error) is ValueError and message.startswith(("e445-", "e433-", "owner-", "input-", "authorized-",
                                                             "blind-", "joint-", "sealed-", "held-", "stage-")):
            raise SystemExit(message) from None
        raise SystemExit("e445-owner-input-custody-or-schema") from None


if __name__ == "__main__":
    main()
