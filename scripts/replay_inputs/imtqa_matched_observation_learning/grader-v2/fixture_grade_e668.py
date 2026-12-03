"""Generated assessment geometry, exact paired intervals, and owner custody checks."""

from hashlib import sha256
from fractions import Fraction as F
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys

import numpy as np

import metrics_e668 as metrics
import grade_e668 as owner_grade

ROOT = Path(__file__).resolve().parent.parent
SOURCE_V2 = ROOT / "source_project_v2"
RANKER_V2 = ROOT / "ranker-v2"
for path in (SOURCE_V2, RANKER_V2):
    sys.path.insert(0, str(path))
import project_e668 as real_source
import run_e668 as actual_publisher


def opaque(domain, i):
    return sha256(f"e668-generated-fixture|{domain}|{i}".encode("ascii")).hexdigest()


def packet_fixture(effect):
    table_names = sorted(opaque("bank", i) for i in range(74))
    banks, atoms, requests, labels, scores = [], [], [], [], {}
    next_atom = 0
    request_count = 0
    for t, table in enumerate(table_names):
        width = 45 if 4 <= t < 13 else 44
        generated = list(range(next_atom, next_atom + width - 1))
        encoded = tuple([*generated, generated[-1]])
        passage = [real_source.doc_text([f"synthetic {i}", "r", "c"]) for i in encoded]
        banks.append({"bank": table, "passages": passage})
        atoms.append(encoded)
        next_atom += width - 1
        component = opaque("component", t//2 if t < 44 else t - 22)
        for _ in range(3 if t < 4 else 2):
            request = opaque("request", request_count)
            request_count += 1
            requests.append({"request": request, "bank": table, "query": "query: 生成"})
            labels.append({"request": request, "component": component, "target": 0,
                           "row_rivals": [1, 3], "column_rivals": [2, 4]})
            score = np.zeros((4, width), dtype="<f8")
            score[:, 0] = 1.
            score[:, 1:5] = 0.75
            if effect:
                score[1, 2] = 1.25  # the row-trained arm loses in the column lane
                score[2, 1] = 1.25
                score[3, [1, 2]] = 1.  # tied rivals fail strict, yet stable top1 succeeds
            scores[request] = score
    requests.sort(key=lambda r: r["request"])
    labels.sort(key=lambda r: r["request"])
    rows = tuple(scores[r["request"]] for r in requests)
    candidates = {"banks": banks, "requests": requests}
    return candidates, labels, tuple(atoms), rows


def geometry_and_science():
    output = {}
    for effect in (False, True):
        carriers, keys, atoms, scores = packet_fixture(effect)
        packed = metrics.expand_score_fields(scores, carriers, atoms)
        grade = metrics.analyze(carriers, packed, keys, atoms)
        answer = "positive" if effect else "no_effect"
        primary = grade["primary"]
        expected = "2" if effect else "0"
        assert primary["exact"] == expected and primary["paired_95_exact"] == [expected, expected]
        assert primary["positive"] is effect and grade["components"] == 52
        assert grade["arm_outcomes"]["base"]["strict_both_lanes"]["questions_successful"] == 152
        assert grade["encoding_collision_census"]["queries_with_an_encoded_duplicate_anywhere"] == 152
        assert not grade["encoding_collision_census"]["queries_with_gold_encoded_alias_anywhere"]
        if effect:
            arm = grade["arm_outcomes"]["mixed"]
            assert arm["strict_both_lanes"]["questions_successful"] == 0
            assert arm["stable_complete_bank_top1"]["questions_successful"] == 152
            assert arm["row_rivals_worst_margin"]["worst_margin_exact_zero"] == 152
            assert grade["paired_lane_contrasts"]["row_matching_minus_anchor_in_row_lane"]["exact"] == "0"
        output[answer] = {"primary_exact": expected, "primary_ci_exact": primary["paired_95_exact"],
                          "practical_positive": primary["positive"], "retained_rows": grade["rows_retained"]}
    return output


def independent_aggregation():
    table = ((F(2), F(1)), (F(1, 3), F(-1, 9)), (F(1, 2), F(1, 4)),
             (F(-1), F(-1)), (F(1, 3), F(1, 20)))
    groups = ["a", "a", "b", "c", "c"]
    draws = 241
    result, sensitivity = metrics.paired_component_statistics(table, groups, draws=draws)
    sample = np.random.default_rng(metrics.SEED).integers(3, size=(draws, 3))
    mapping = ((0, 1), (2,), (3, 4))
    for coordinate, row in enumerate(result):
        brute = []
        for draw in sample:
            selected = [i for g in draw for i in mapping[g]]
            brute.append(sum(table[i][coordinate] for i in selected) / len(selected))
        brute.sort()

        def percentage(q):
            position = q * 240
            lower = int(position)
            return brute[lower] + (position - lower)*(brute[lower+1] - brute[lower])

        assert row == (sum(t[coordinate] for t in table) / len(table),
                       percentage(F(1, 40)), percentage(F(39, 40)))
    assert sensitivity["minimum_resampled_table_instances"] == 3
    assert sensitivity["maximum_resampled_table_instances"] == 6
    # Strict orders and stable earlier ordinal are distinct at a true represented tie.
    endpoint, margins, rivals = metrics.pack_question(np.array([1., 1., 0.75], dtype="<f8"), 1, [0], [2])
    assert endpoint == (0, 1, 0, 0, 1) and margins[0] == 0 and rivals == (1, 0)
    return {"independent_unequal_component_draws": draws, "tie_is_strict_failure": True,
            "stable_tie_winner_is_native_earliest": True}


def pin(name):
    return opaque("sealed-generated-commitment", name)


def write_json(path, item):
    return actual_publisher.write(path, actual_publisher.wire(item))


def generated_rank_arrays(candidates, atoms, scores):
    table_atoms = {b["bank"]: atom for b, atom in zip(candidates["banks"], atoms, strict=True)}
    ptr = np.concatenate(([0], np.cumsum([r.shape[1] for r in scores], dtype=np.int64))).astype("<i8")
    raw = np.concatenate(scores, axis=1)
    ranks = np.empty(raw.shape, dtype="<i4")
    for lo, hi in zip(ptr[:-1], ptr[1:], strict=True):
        for i in range(4):
            ranks[i, lo:hi] = np.lexsort((np.arange(hi-lo), -raw[i, lo:hi]))
    ids = np.array([a for q in candidates["requests"] for a in table_atoms[q["bank"]]], dtype="<i4")
    return {"scores": raw, "ranked_ordinals": ranks, "candidate_indptr": ptr, "atom_ref": ids}


def feature_card(geometry, encoder_spec, arrays=None):
    e5 = dict(encoder_spec)
    assets = {}
    for name, details in e5["assets"].items():
        assets[name] = {"bytes": details["bytes"], "sha256": pin(name),
                        "git_blob_sha1": pin("git-" + name)[:40]} | details
    e5["assets"] = assets
    e5["canary"] = {"fixed_shape_repeat_exact": True, "duplicate_token_row_exact": True,
                    "distinct_generated_row_differs": True}
    result = {
        "queries": geometry["requests"], "banks": geometry["banks"],
        "candidate_occurrences": geometry["candidate_occurrences"], "unique_token_rows": 3600 if arrays else 16,
        "maximum_tokens_without_truncation": 28, "unique_token_rows_by_padded_width": {"32": 3600 if arrays else 16},
        "encoder": e5, "numeric_features_sha256": pin("invented feature matrix"),
        "candidate_indptr_sha256": pin("sample CSR"), "atom_ref_sha256": pin("sample atoms"),
        "base_sha256": pin("sample base"),
    }
    if arrays:
        for key, array in (("candidate_indptr_sha256", arrays["candidate_indptr"]),
                           ("atom_ref_sha256", arrays["atom_ref"]), ("base_sha256", arrays["scores"][0])):
            result[key] = owner_grade.numeric_pin(array)
    return result


def fits_fixture():
    report = {
        "status": "admitted-fit", "admitted": True, "iterations_each": 8192,
        "step": float(np.nextafter(0.95, -np.inf)), "shared_loss_smoothness_upper": 1.,
        "projection_radius_inner": float(np.nextafter((1. - 2.**-40)*.25, -np.inf)),
        "pairwise_realized_fit_rms_qualified": True,
        "pairwise_realized_fit_rms_relative_spread_upper": 0.,
        "matched_supervised_edges_per_arm": 248, "complete_fit_candidate_occurrences": 10082,
        "unweighted_row_minus_column_meandiag_dyad_norm": [.4, .4],
        "unweighted_row_minus_column_mean_chart_dyad_norm": [.4, .4],
        "weighted_zero_gradient_row_minus_column_norm": [.2, .2],
        "chart": {"source_feature_width": 384, "supported_count": 2, "chart_width": 2,
                  "boundary_block_removed_retained_columns": 0, "eig_orthogonality_error_upper": 1e-12,
                  "independent_weyl_eigen_error_bound_upper": 1e-12, "retained_eigen_last_lower": 1.,
                  "fit_centered_baseline_rms": [1., 1.], "fit_radius": [.25, .25],
                  "centered_whitening_deviation_row_sum_upper": 1e-12},
    }
    value = report["projection_radius_inner"]
    outcomes = {
        "charted_norm": [value, value], "feasible_exact_against_radius_lower": True,
        "boundary_qualified": True, "realized_centered_fit_rms_matches_radius": True,
        "realized_fit_centered_rms": [value, value], "realized_fit_raw_rms": [value, value],
        "certified_loss_gap_upper": 1e-9, "charted_linearization_gap_upper": 0.,
        "served_loss_transport_bound_upper": 1e-10, "gap_qualified": True,
        "returned_supervised_pair_loss": [.5, .5], "actual_weighted_zero_gradient_norm": [.2, .2],
    }
    report["arms"] = dict.fromkeys(owner_grade.FIT_ARMS, outcomes)
    tune = {
        "technical_pass": True, "selection_performed": False, "rows": 68, "candidate_occurrences": 2350,
        "counts": dict.fromkeys(metrics.SCORE_ROLES, dict.fromkeys(
            ("strict_row", "strict_column", "joint_strict", "top_one", "complete_at_five"), 0)),
        "mean_worst_lane_margin": dict.fromkeys(metrics.SCORE_ROLES, {"row": .2, "column": -.7}),
        "scheduled_pair_losses": dict.fromkeys(metrics.SCORE_ROLES, dict.fromkeys(owner_grade.FIT_ARMS, [1., 1.])),
        "centered_score_change_rms": dict.fromkeys(metrics.SCORE_ROLES, [.2, .2]),
    }
    basis = np.eye(384, 2, dtype="<f8")
    u = np.array([[value, 0], [0, value], [0, -value]], dtype="<f8")
    return report, tune, {"basis": basis, "u": u, "w": u @ basis.T}


def filesystem_fixture(root, encoder_spec):
    for name in ("project", "fit", "score"):
        (root / name).mkdir(mode=0o700)
    args = SimpleNamespace(
        project_dir=root / "project", fit_dir=root / "fit", score_dir=root / "score",
        grader_stage_sha256=pin("grade"), ranker_stage_sha256=owner_grade.RANKER_STAGE,
        source_stage_sha256=actual_publisher.SOURCE,
    )
    args.project_dir.joinpath("worker").mkdir(mode=0o700)
    args.project_dir.joinpath("owner").mkdir(mode=0o700)
    args.project_dir.joinpath("owner", "assessment").mkdir(mode=0o700)
    source_bindings = owner_grade.source_ancestry(args) | {"authorization_sha256": pin("owner authorization")}
    candidates, keys, atoms, scores = packet_fixture(True)
    prior, candidate_pins = {}, {}
    for role, g in owner_grade.FROZEN_ROLES.items():
        directory = args.project_dir / "worker" / role
        directory.mkdir(mode=0o700)
        raw = candidates if role == "assessment" else {"mock_not_real_fit_candidates": role}
        carrier = write_json(directory / real_source.CANDIDATES, raw)
        labels = None
        if role != "assessment":
            labels = write_json(directory / "supervision.private.json", {"mock_not_real_fit_labels": role})
            candidate_pins[role] = carrier["sha256"]
        card = source_bindings | {
            "status": "sealed-owner-local-role", "role": role, "geometry": g,
            "candidates": carrier, "supervision": labels, "owner_key_in_worker": False,
            "held_truth_in_worker": False,
        }
        pin_card = write_json(directory / "role.safe.json", card)["sha256"]
        prior[role] = pin_card
        if role == "assessment":
            worker = card
    args.assessment_worker_sha256 = prior["assessment"]
    held = args.project_dir / "owner" / "assessment"
    keys_blob = write_json(held / "key.private.json", keys)
    terms = source_bindings | {"status": "sealed-owner-only-assessment-key", "role": "assessment",
                              "geometry": metrics.GEOMETRY, "assessment_worker_receipt_sha256": prior["assessment"],
                              "assessment_candidates_sha256": worker["candidates"]["sha256"],
                              "assessment_components": 52, "grade_key": keys_blob, "allowed_worker_input": False}
    args.assessment_owner_sha256 = write_json(held / "key.safe.json", terms)["sha256"]
    qualified = source_bindings | {
        "status": "sealed-e668-owner-local-projection", "held_owner_key_receipt_sha256": args.assessment_owner_sha256,
        "authentic_e666_full_audit_replayed": True, "all_original_candidate_banks_preserved": True,
        "all_worker_arm_marginals_exact": True, "held_key_separate": True,
        "any_role_transferred_externally": False, "model_executed": False, "role_receipt_sha256": prior,
        "owner_secret_sha256": pin("generated owner's nonce"),
        "native_reference_file": {"file": "native-reference.private.json", "sha256": pin("mock unopened crosswalk"),
                                  "bytes": 1},
    }
    args.projection_sha256 = write_json(args.project_dir / "projection.safe.json", qualified)["sha256"]
    report, tune, state = fits_fixture()
    fit_state = actual_publisher.write(args.fit_dir / "fit.private.npz", actual_publisher.packed(state, 262_144))
    fit = actual_publisher.common(args.ranker_stage_sha256) | {
        "status": "fit-tune-locked", "role_receipt_sha256": {k: prior[k] for k in ("fit", "tune")},
        "role_candidates_sha256": candidate_pins,
        "feature_receipts": {key: feature_card(owner_grade.FROZEN_ROLES[key], encoder_spec) for key in ("fit", "tune")},
        "fit_report": report, "tune_report": tune, "fit_state": fit_state, "assessment_roles_opened": False,
        "held_owner_key_opened": False, "score_arms": list(metrics.SCORE_ROLES),
    }
    args.fit_lock_sha256 = write_json(args.fit_dir / "fit.lock.safe.json", fit)["sha256"]
    arrays = generated_rank_arrays(candidates, atoms, scores)
    score = actual_publisher.common(args.ranker_stage_sha256) | {
        "status": "complete-keyless-assessment", "fit_lock_sha256": args.fit_lock_sha256,
        "assessment_role_receipt_sha256": args.assessment_worker_sha256,
        "assessment_candidates_sha256": worker["candidates"]["sha256"],
        "assessment_authorization_sha256": worker["authorization_sha256"], "rows": 152,
        "candidate_occurrences": 6706, "arms": list(metrics.SCORE_ROLES),
        "scoring": actual_publisher.SCORING, "feature_receipt": feature_card(metrics.GEOMETRY, encoder_spec, arrays),
        "held_owner_key_opened": False,
    }
    return args, fit, score, arrays


def write_scores(args, score, arrays):
    claim = actual_publisher.write(args.score_dir / "scores.private.npz", actual_publisher.packed(arrays, 524_288))
    args.rank_sha256 = write_json(args.score_dir / "rank.safe.json", score | {"compact": claim})["sha256"]
    args.compact_sha256 = claim["sha256"]


def sealed_custody_fixture():
    lock_path = SOURCE_V2 / "parents" / "e665" / "SOURCE_LOCK_E665.json"
    encoder = json.loads(lock_path.read_bytes())["encoder"]
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        tests = {}
        for case in ("valid", "changed_candidate_bytes", "changed_score_bytes", "re-sealed_wrong_rank",
                     "re-sealed_changed_base"):
            dest = root / case
            dest.mkdir(mode=0o700)
            args, _, sealed, arrays = filesystem_fixture(dest, encoder)
            if case == "re-sealed_wrong_rank":
                arrays["ranked_ordinals"][1, :2] = arrays["ranked_ordinals"][1, :2][::-1]
            if case == "re-sealed_changed_base":
                arrays["scores"][0, 1] = -.125  # remains below gold, but base provenance is now wrong.
            write_scores(args, sealed, arrays)
            if case == "changed_candidate_bytes":
                p = args.project_dir / "worker" / "assessment" / "candidates.private.json"
                p.write_bytes(p.read_bytes() + b" ")
            if case == "changed_score_bytes":
                p = args.score_dir / "scores.private.npz"
                p.write_bytes(p.read_bytes() + b" ")
            called = []

            def local_key(*params):
                called.append("authorized_generated_owner_key")
                return real_source.load_held_owner(*params)

            source = SimpleNamespace(load_held_owner=local_key, load_worker=real_source.load_worker)
            if case == "valid":
                grade = owner_grade.grade(args, source, encoder)
                assert len(called) == 1 and grade["primary"]["exact"] == "2"
                assert grade["complete_score_and_fit_custody_validated_before_held_key"]
                assert grade["held_rows_ranks_and_labels_emitted"] is False
                assert grade["bootstrap"]["draws"] == 20_000
            else:
                try:
                    owner_grade.grade(args, source, encoder)
                except (ValueError, real_source.g.ScopeStop) as error:
                    expected = {"changed_candidate_bytes": "input-byte-cap",
                                "changed_score_bytes": "e668-bounded-regular-artifact",
                                "re-sealed_wrong_rank": "e668-all-four-stable-full-ranks-exact",
                                "re-sealed_changed_base": "e668-score-return-exactly-bound-to-held-encoder-output"}
                    assert str(error) == expected[case] and not called
                else:
                    raise AssertionError("altered artifact reached grading")
            tests[case] = bool(called) if case == "valid" else not called
        return tests


def actual_ranker_certificate_check():
    path = RANKER_V2 / "generated-full.fixed.json"
    card = json.loads(path.read_bytes())
    assert card["generated_only"] is True and type(card["native_data_and_models_read"]) is int and card["native_data_and_models_read"] == 0
    assert actual_publisher.SOURCE == owner_grade.SOURCE_STAGE
    width = owner_grade.check_fit_report(card["fit_report_generated"])
    return {"ranker_native_shape_generated_chart_width": width,
            "independent_fit_receipt_admission_pass": width == 64}


if __name__ == "__main__":
    print(json.dumps({"generated_only": True, "synthetic_geometry": geometry_and_science(),
                      "independent_aggregation": independent_aggregation(),
                      "actual_ranker_generated_fit_check": actual_ranker_certificate_check(),
                      "sealed_score_and_source_custody": sealed_custody_fixture()},
                     indent=2, sort_keys=True, allow_nan=False))
