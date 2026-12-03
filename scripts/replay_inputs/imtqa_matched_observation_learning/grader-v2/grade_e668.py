"""Owner-local E668 grade. Complete blind custody checks precede the key loader."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import importlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from zipfile import ZIP_STORED, ZipFile

import numpy as np

import metrics_e668 as metrics


HERE = Path(__file__).resolve().parent
STUDY = "kam-e668-imtqa-native-learning-grader-v1"
RANKER = "kam-e668-imtqa-native-learning-ranker-v1"
SOURCE = "kam-e668-imtqa-native-learning-projection-v1"
SOURCE_STAGE = "33375de13057ec97062ee7eefccc0e2b52e7a138dac4d8a3ae13c32a96801e6c"
RANKER_STAGE = "054a2ddce433cb8fa34a371bb814d405143a5d062d7ac52ed92af9a4677ac7cd"
PROTOCOL = "84bedd690112f1233bcbc0731832fe1da28f7cd6ca10bb41e73c720957d3ef55"
E665 = "6812e86bcf27282e4e1aa0cdc9e065b65808bed2115bef3fef7467f1f7a3656f"
E665_LOCK = "d7ef6a2c398fec04da03cb21480a129705031390a15afac07944bccc3f71484e"
E666 = "96b82937624ac59125cdc02ee50038c9fc3dd93d231077e008c2ff6ae0ca12e8"
CAPACITY = "a9d8ee3e80539ced4a859fd53162cd290680da22c4e3e1513fb9d88a1212666b"
FROZEN_ROLES = {
    "fit": {"banks": 119, "requests": 248, "candidate_occurrences": 10082, "gadgets": 124},
    "tune": {"banks": 34, "requests": 68, "candidate_occurrences": 2350, "gadgets": 34},
    "assessment": metrics.GEOMETRY,
}
FIT_ARMS = ("row-rival-only", "column-rival-only", "mixed")
SCORING = "e665-fsum-cosine-plus-fsum-diagonal-fp64-v1"
LIMIT = 262_144
NPZ_LIMIT = 524_288
CLAIM = {"file", "sha256", "bytes"}
GRADE_FILES = {"grade_e668.py", "metrics_e668.py", "fixture_grade_e668.py", "GRADE_ABI_E668.md",
               "generated-grader.safe.json"}
FEATURE_FIELDS = {
    "queries", "banks", "candidate_occurrences", "unique_token_rows", "maximum_tokens_without_truncation",
    "unique_token_rows_by_padded_width", "encoder", "candidate_indptr_sha256", "atom_ref_sha256",
    "base_sha256", "numeric_features_sha256",
}
ARM_FIELDS = {
    "charted_norm", "feasible_exact_against_radius_lower", "boundary_qualified",
    "realized_centered_fit_rms_matches_radius", "realized_fit_centered_rms", "realized_fit_raw_rms",
    "certified_loss_gap_upper", "charted_linearization_gap_upper", "served_loss_transport_bound_upper",
    "gap_qualified", "returned_supervised_pair_loss", "actual_weighted_zero_gradient_norm",
}
FIT_CHECK_FIELDS = {
    "status", "admitted", "iterations_each", "step", "shared_loss_smoothness_upper",
    "projection_radius_inner", "chart", "pairwise_realized_fit_rms_qualified",
    "pairwise_realized_fit_rms_relative_spread_upper", "matched_supervised_edges_per_arm",
    "complete_fit_candidate_occurrences", "arms", "unweighted_row_minus_column_meandiag_dyad_norm",
    "unweighted_row_minus_column_mean_chart_dyad_norm", "weighted_zero_gradient_row_minus_column_norm",
}
FIT_CARD_FIELDS = {
    "study", "status", "protocol_sha256", "ranker_stage_sha256", "source_stage_sha256", "e665_stage_sha256",
    "role_receipt_sha256", "role_candidates_sha256", "feature_receipts", "fit_report", "tune_report",
    "fit_state", "score_arms", "assessment_roles_opened", "held_owner_key_opened",
}
RANK_CARD_FIELDS = {
    "study", "status", "protocol_sha256", "ranker_stage_sha256", "source_stage_sha256", "e665_stage_sha256",
    "fit_lock_sha256", "assessment_role_receipt_sha256", "assessment_candidates_sha256",
    "assessment_authorization_sha256", "rows", "candidate_occurrences", "arms", "scoring",
    "feature_receipt", "compact", "held_owner_key_opened",
}
need, pin = metrics.require, metrics.is_pin


def sha(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def same(a, b, reason):
    need(canonical(a) == canonical(b), reason)


def read(path, digest, cap, *, private=True):
    need(pin(digest) and path.is_absolute() and path.parent.resolve(strict=True) == path.parent,
         "canonical-externally-pinned-artifact")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        need(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= cap, "bounded-regular-artifact")
        if private:
            need(stat.S_IMODE(before.st_mode) == 0o600 and before.st_uid == os.geteuid(), "private-owner-artifact")
        data = handle.read(cap + 1)
        end = os.fstat(handle.fileno())
    need(len(data) == before.st_size == end.st_size and before.st_mtime_ns == end.st_mtime_ns
         and sha(data) == digest, "unchanged-artifact-bytes-and-exact-digest")
    return data


def duplicate_free(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "no-duplicate-json-fields")
    return obj


def parse_doc(raw):
    def invalid(_):
        raise metrics.GradeError("e668-nonfinite-json-number")

    value = json.loads(raw, object_pairs_hook=duplicate_free, parse_constant=invalid)
    need(type(value) is dict, "expected-exact-json-object")
    return value


def document(path, digest, cap=LIMIT, *, private=True):
    return parse_doc(read(path, digest, cap, private=private))


def require_directory(path, only=None):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir()
         and stat.S_IMODE(path.stat().st_mode) == 0o700 and path.stat().st_uid == os.geteuid(),
         "canonical-owner-only-directory")
    if only is not None:
        need({p.name for p in path.iterdir()} == only, "closed-exact-owner-directory")


def artifact(directory, expected_name, claim, cap):
    need(type(claim) is dict and set(claim) == CLAIM and claim["file"] == expected_name
         and type(claim["bytes"]) is int and 0 < claim["bytes"] <= cap and pin(claim["sha256"]),
         "complete-exact-file-byte-and-hash-claim")
    data = read(directory / expected_name, claim["sha256"], claim["bytes"])
    need(len(data) == claim["bytes"], "exact-claimed-file-length")
    return data


def compact(directory, name, claim, schema):
    data = artifact(directory, name, claim, NPZ_LIMIT)
    output = {}
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        need([item.filename for item in entries] == [k + ".npy" for k in schema],
             "canonical-private-npz-membership-and-order")
        for (key, (dtype, shape)), item in zip(schema.items(), entries, strict=True):
            length = math.prod(shape) * np.dtype(dtype).itemsize
            need(item.compress_type == ZIP_STORED and not item.flag_bits & 1
                 and item.file_size == item.compress_size and length < item.file_size <= length + 1024,
                 "bounded-raw-npy-member")
            buffer = BytesIO(archive.read(item))
            need(np.lib.format.read_magic(buffer) == (1, 0), "exact-npy-version")
            actual, fortran, dtype_obj = np.lib.format.read_array_header_1_0(buffer, max_header_size=1024)
            need(actual == shape and not fortran and dtype_obj.str == dtype, "exact-finite-array-layout")
            body = buffer.read(length + 1)
            need(len(body) == length and buffer.tell() == item.file_size, "complete-array-data")
            array = np.frombuffer(body, dtype=dtype).reshape(shape)
            need(np.isfinite(array).all(), "finite-sealed-score-or-fit-array")
            output[key] = array
    return output


def numeric_pin(array):
    array = np.ascontiguousarray(array)
    return sha(f"{array.dtype.str}|{array.shape}\n".encode("ascii") + array.tobytes())


def common(args):
    return {"study": RANKER, "protocol_sha256": PROTOCOL, "ranker_stage_sha256": args.ranker_stage_sha256,
            "source_stage_sha256": args.source_stage_sha256, "e665_stage_sha256": E665}


def check_feature(receipt, role, e665_encoder):
    g = FROZEN_ROLES[role]
    need(type(receipt) is dict and set(receipt) == FEATURE_FIELDS, "complete-encoded-feature-safe-roster")
    same({k: receipt[k] for k in ("queries", "banks", "candidate_occurrences")},
         {"queries": g["requests"], "banks": g["banks"], "candidate_occurrences": g["candidate_occurrences"]},
         "feature-role-exact-roster")
    size = receipt["unique_token_rows"]
    max_tokens = receipt["maximum_tokens_without_truncation"]
    need(type(size) is int and 0 < size <= g["requests"] + g["candidate_occurrences"]
         and type(max_tokens) is int and 0 < max_tokens <= max(e665_encoder["padded_widths"]),
         "bounded-complete-untruncated-feature-shape")
    bins = receipt["unique_token_rows_by_padded_width"]
    keys = set(map(str, e665_encoder["padded_widths"]))
    need(type(bins) is dict and set(bins) <= keys and bool(bins)
         and all(type(n) is int and n >= 0 for n in bins.values())
         and sum(bins.values()) == size, "complete-no-truncation-by-fixed-padding-bucket")
    used = {int(k) for k, n in bins.items() if n}
    need(max(used) == min(w for w in e665_encoder["padded_widths"] if w >= max_tokens),
         "maximum-untruncated-token-and-padding-agree")
    for k in ("candidate_indptr_sha256", "atom_ref_sha256", "base_sha256", "numeric_features_sha256"):
        need(pin(receipt[k]), "all-feature-derived-commitments-present")
    enc = receipt["encoder"]
    need(type(enc) is dict and set(enc) == set(e665_encoder) | {"canary"}, "complete-pinned-e665-encoder-runtime")
    same({k: enc[k] for k in e665_encoder if k != "assets"},
         {k: v for k, v in e665_encoder.items() if k != "assets"}, "exact-e665-license-release-geometry-and-runtime")
    same(enc["canary"], {"fixed_shape_repeat_exact": True, "duplicate_token_row_exact": True,
                         "distinct_generated_row_differs": True}, "exact-frozen-encoder-canaries")
    need(type(enc["assets"]) is dict and set(enc["assets"]) == set(e665_encoder["assets"]),
         "six-exact-e665-asset-identities")
    for name, expected in e665_encoder["assets"].items():
        found = enc["assets"][name]
        need(type(found) is dict and set(found) == {"bytes", "sha256", "git_blob_sha1"}
             and all(found[k] == v for k, v in expected.items()) and type(found["bytes"]) is int
             and pin(found["sha256"]) and type(found["git_blob_sha1"]) is str
             and bool(re.fullmatch(r"[0-9a-f]{40}", found["git_blob_sha1"])),
             "actual-e665-file-hash-contract")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def interval(value, reason):
    need(type(value) is list and len(value) == 2 and all(finite(x) for x in value)
         and 0 <= value[0] <= value[1], reason)
    return value


def check_fit_report(report):
    need(type(report) is dict and set(report) == FIT_CHECK_FIELDS, "exact-fit-certificate-fields")
    same({k: report[k] for k in ("status", "admitted", "iterations_each", "matched_supervised_edges_per_arm",
                                 "complete_fit_candidate_occurrences", "pairwise_realized_fit_rms_qualified")},
         {"status": "admitted-fit", "admitted": True, "iterations_each": 8192,
          "matched_supervised_edges_per_arm": 248, "complete_fit_candidate_occurrences": 10082,
          "pairwise_realized_fit_rms_qualified": True}, "complete-converged-and-dose-matched-fit")
    chart = report["chart"]
    need(type(chart) is dict and set(chart) == {
        "source_feature_width", "supported_count", "chart_width", "boundary_block_removed_retained_columns",
        "eig_orthogonality_error_upper", "independent_weyl_eigen_error_bound_upper",
        "retained_eigen_last_lower", "fit_centered_baseline_rms", "fit_radius",
        "centered_whitening_deviation_row_sum_upper",
    }, "exact-fit-chart-certificate-fields")
    width, supported, removed = (chart[k] for k in (
        "chart_width", "supported_count", "boundary_block_removed_retained_columns"))
    need(type(width) is type(supported) is type(removed) is int and 1 <= width <= min(64, supported)
         and min(64, supported) == width + removed and supported <= chart["source_feature_width"] == 384,
         "exact-admitted-common-chart-width")
    for key in ("eig_orthogonality_error_upper", "independent_weyl_eigen_error_bound_upper",
                "centered_whitening_deviation_row_sum_upper"):
        need(finite(chart[key]) and 0 <= chart[key], "finite-chart-error-certificate")
    need(finite(chart["retained_eigen_last_lower"]) and chart["retained_eigen_last_lower"] > 0,
         "positive-supported-chart-boundary")
    radius_lo, radius_hi = interval(chart["fit_radius"], "exact-registered-fit-radius")
    rms_lo, rms_hi = interval(chart["fit_centered_baseline_rms"], "exact-fit-anchor-centered-rms")
    lower, upper = map(Fraction, (radius_lo, radius_hi))
    need(0 < lower <= Fraction(rms_lo) / 4 and upper >= Fraction(rms_hi) / 4,
         "radius-bounds-the-registered-quarter-dose")
    own = report["projection_radius_inner"]
    step, smoothing = report["step"], report["shared_loss_smoothness_upper"]
    spread = report["pairwise_realized_fit_rms_relative_spread_upper"]
    need(all(finite(v) for v in (own, step, smoothing, spread)) and
         0 < own <= radius_lo and 0 < step and 0 < smoothing and 0 <= spread <= 1e-6,
         "positive-common-step-radius-and-pairwise-dose-tolerance")
    need(step == float(np.nextafter(0.95 / smoothing, -np.inf))
         and own == float(np.nextafter((1.0 - 2.0**-40) * radius_lo, -np.inf)),
         "exact-common-rounded-step-and-projection-schedule")
    arms = report["arms"]
    need(type(arms) is dict and set(arms) == set(FIT_ARMS), "exact-original-three-fit-arm-seals")
    for item in arms.values():
        need(type(item) is dict and set(item) == ARM_FIELDS, "full-independent-arm-fit-certificate-fields")
        flags = ("feasible_exact_against_radius_lower", "boundary_qualified", "gap_qualified",
                 "realized_centered_fit_rms_matches_radius")
        need(all(item[k] is True for k in flags), "complete-arm-fit-technical-admission")
        for field in ("charted_norm", "realized_fit_centered_rms", "realized_fit_raw_rms",
                      "returned_supervised_pair_loss", "actual_weighted_zero_gradient_norm"):
            interval(item[field], "finite-nonnegative-fit-arm-enclosure")
        need(all(finite(item[k]) and 0 <= item[k] <= 1e-7 for k in
                 ("certified_loss_gap_upper", "charted_linearization_gap_upper", "served_loss_transport_bound_upper")),
             "independent-max-registered-fit-gap")
        for field in ("charted_norm", "realized_fit_centered_rms"):
            need(item[field][0] >= radius_hi*(1 - 1e-6), "positive-near-boundary-actual-fit")
        need(item["realized_fit_centered_rms"][1] <= radius_lo*(1 + 1e-6), "upper-fit-dose-tolerance")
    for item in ("unweighted_row_minus_column_meandiag_dyad_norm",
                 "unweighted_row_minus_column_mean_chart_dyad_norm",
                 "weighted_zero_gradient_row_minus_column_norm"):
        interval(report[item], "finite-zero-state-observation-geometry")
    return width


def check_fit_state(arrays, report):
    bound = Fraction(report["chart"]["fit_radius"][0])**2
    for i, arm in enumerate(FIT_ARMS):
        u = [metrics.to_fraction(x) for x in arrays["u"][i]]
        squared = sum(x*x for x in u)
        lo, hi = map(Fraction, report["arms"][arm]["charted_norm"])
        need(lo**2 <= squared <= hi**2 and squared <= bound, "sealed-coefficient-norm-within-exact-registered-ball")
    # Model coefficients are a finite rounded dot product of sealed basis and u.
    # A 2r-product/addition error envelope is valid for ordinary binary64 arithmetic.
    basis, parameters, expected = arrays["basis"], arrays["u"], arrays["w"]
    depth = basis.shape[1]
    ulp = Fraction(1, 2**53)
    gamma = (2*depth*ulp)/(1 - 2*depth*ulp)
    underflow = Fraction(4*depth, 2**1074)
    for k in range(len(FIT_ARMS)):
        u = [metrics.to_fraction(x) for x in parameters[k]]
        for j, coordinate in enumerate(basis):
            terms = [metrics.to_fraction(x)*y for x, y in zip(coordinate, u, strict=True)]
            exact = sum(terms)
            allowance = gamma * sum(map(abs, terms)) + underflow
            need(abs(metrics.to_fraction(expected[k, j]) - exact) <= allowance,
                 "sealed-served-diagonal-coefficients-match-rounded-fit-chart")


def verify_rank_packet(arrays, candidate, feature):
    expected = metrics.GEOMETRY
    n = expected["candidate_occurrences"]
    q = expected["requests"]
    score, ranked, indptr, atoms = (arrays[k] for k in ("scores", "ranked_ordinals", "candidate_indptr", "atom_ref"))
    need(indptr[0] == 0 and indptr[-1] == n and np.all(indptr[1:] > indptr[:-1])
         and 0 <= int(atoms.min()) <= int(atoms.max()) < n
         and np.array_equal(np.unique(atoms), np.arange(int(atoms.max()) + 1, dtype="<i4")),
         "exact-role-csr-and-gap-free-atom-index")
    for key, array in (("atom_ref_sha256", atoms), ("candidate_indptr_sha256", indptr), ("base_sha256", score[0])):
        need(numeric_pin(array) == feature[key], "score-return-exactly-bound-to-held-encoder-output")
    need(len(candidate["requests"]) == q and len(candidate["banks"]) == expected["banks"]
         and len(np.unique(atoms)) <= feature["unique_token_rows"], "exact-blind-frozen-carrier-count")
    bank_to_width = {b["bank"]: len(b["passages"]) for b in candidate["banks"]}
    atom_sets, passage_to_atom, score_list = {}, {}, []
    bank_to_text = {b["bank"]: b["passages"] for b in candidate["banks"]}
    for i, req in enumerate(candidate["requests"]):
        lo, hi = map(int, indptr[i:i+2])
        width = bank_to_width[req["bank"]]
        need(hi-lo == width, "score-packet-preserves-every-original-ordinal-bank")
        scores = score[:, lo:hi]
        for j in range(4):
            order = sorted(range(width), key=lambda r: (-float(scores[j, r]), r))
            need(np.array_equal(ranked[j, lo:hi], order), "all-four-stable-full-ranks-exact")
        occurrence = tuple(map(int, atoms[lo:hi]))
        need(atom_sets.setdefault(req["bank"], occurrence) == occurrence, "exact-identical-atom-ordinals-across-table-queries")
        for text, atom in zip(bank_to_text[req["bank"]], occurrence, strict=True):
            need(passage_to_atom.setdefault(text, atom) == atom, "identical-exact-renderings-have-identical-encoded-atoms")
        score_list.append(scores)
    encoded = tuple(atom_sets[b["bank"]] for b in candidate["banks"])
    return metrics.expand_score_fields(tuple(score_list), candidate, encoded), encoded


def check_tune(tune):
    need(type(tune) is dict and set(tune) == {
        "technical_pass", "selection_performed", "rows", "candidate_occurrences", "counts",
        "mean_worst_lane_margin", "scheduled_pair_losses", "centered_score_change_rms",
    }, "exact-independent-fixed-tune-certificate")
    same({k: tune[k] for k in ("technical_pass", "selection_performed", "rows", "candidate_occurrences")},
         {"technical_pass": True, "selection_performed": False, "rows": 68, "candidate_occurrences": 2350},
         "complete-tune-roster-and-no-adaptive-selection")
    for field in ("counts", "mean_worst_lane_margin", "scheduled_pair_losses", "centered_score_change_rms"):
        need(type(tune[field]) is dict and set(tune[field]) == set(metrics.SCORE_ROLES), "all-tune-arms-retained")
    for name in metrics.SCORE_ROLES:
        counts = tune["counts"][name]
        need(type(counts) is dict and set(counts) == {
            "strict_row", "strict_column", "joint_strict", "top_one", "complete_at_five",
        } and all(type(x) is int and 0 <= x <= 68 for x in counts.values())
             and counts["joint_strict"] <= min(counts["strict_row"], counts["strict_column"])
             and counts["top_one"] <= counts["complete_at_five"], "exact-bounded-fixed-tune-outcomes")
        worst = tune["mean_worst_lane_margin"][name]
        need(type(worst) is dict and set(worst) == {"row", "column"}
             and all(finite(x) for x in worst.values()), "finite-tune-worst-lane-margins")
        pair = tune["scheduled_pair_losses"][name]
        need(type(pair) is dict and set(pair) == set(FIT_ARMS), "exact-declared-tune-pair-loss-schedules")
        for item in pair.values():
            interval(item, "finite-tune-true-objective-enclosure")
        interval(tune["centered_score_change_rms"][name], "bounded-tune-centered-dose")


def validate_fit_lock(args, receipt, e665_encoder, role_pins, role_assets):
    need(type(receipt) is dict and set(receipt) == FIT_CARD_FIELDS, "exact-closed-fit-lock-schema")
    binding = common(args) | {
        "status": "fit-tune-locked", "role_receipt_sha256": role_pins, "role_candidates_sha256": role_assets,
        "score_arms": list(metrics.SCORE_ROLES), "assessment_roles_opened": False, "held_owner_key_opened": False,
    }
    same({k: receipt[k] for k in binding}, binding, "independently-bound-fit-tune-no-held-lock")
    features = receipt["feature_receipts"]
    need(type(features) is dict and set(features) == {"fit", "tune"}, "two-preregistered-role-feature-seals")
    for role in features:
        check_feature(features[role], role, e665_encoder)
    same(features["fit"]["encoder"], features["tune"]["encoder"], "identical-fit-and-tune-encoder-weights")
    width = check_fit_report(receipt["fit_report"])
    check_tune(receipt["tune_report"])
    return width


def validate_rank_lock(args, score, worker, e665_encoder, fit):
    need(type(score) is dict and set(score) == RANK_CARD_FIELDS, "exact-keyless-held-score-lock-schema")
    expected = common(args) | {
        "status": "complete-keyless-assessment", "fit_lock_sha256": args.fit_lock_sha256,
        "assessment_role_receipt_sha256": args.assessment_worker_sha256,
        "assessment_candidates_sha256": worker["candidates"]["sha256"],
        "assessment_authorization_sha256": worker["authorization_sha256"], "rows": 152,
        "candidate_occurrences": 6706, "arms": list(metrics.SCORE_ROLES),
        "scoring": SCORING, "held_owner_key_opened": False,
    }
    same({k: score[k] for k in expected}, expected, "binding-identical-held-carrier-fit-lock-and-frozen-score")
    need(score["compact"]["sha256"] == args.compact_sha256, "external-compact-score-pin")
    feature = score["feature_receipt"]
    check_feature(feature, "assessment", e665_encoder)
    same(feature["encoder"], fit["feature_receipts"]["fit"]["encoder"], "same-fit-tune-assessment-encoder-and-assets")


def rank_schema():
    n = metrics.GEOMETRY["candidate_occurrences"]
    q = metrics.GEOMETRY["requests"]
    return {"scores": ("<f8", (4, n)), "ranked_ordinals": ("<i4", (4, n)),
            "candidate_indptr": ("<i8", (q + 1,)), "atom_ref": ("<i4", (n,))}


def fit_schema(width):
    return {"basis": ("<f8", (384, width)), "u": ("<f8", (3, width)), "w": ("<f8", (3, 384))}


def source_ancestry(args):
    return {"study": SOURCE, "source_stage_sha256": args.source_stage_sha256, "protocol_sha256": PROTOCOL,
            "e666_stage_sha256": E666, "e666_capacity_sha256": CAPACITY, "e665_stage_sha256": E665}


def read_projection(args):
    receipt = document(args.project_dir / "projection.safe.json", args.projection_sha256)
    expected = source_ancestry(args) | {
        "status": "sealed-e668-owner-local-projection", "held_owner_key_receipt_sha256": args.assessment_owner_sha256,
        "authentic_e666_full_audit_replayed": True, "all_original_candidate_banks_preserved": True,
        "all_worker_arm_marginals_exact": True, "held_key_separate": True,
        "any_role_transferred_externally": False, "model_executed": False,
    }
    same({k: receipt.get(k) for k in expected}, expected, "exact-projection-ancestry-no-model-and-separate-held-key")
    required = set(expected) | {"authorization_sha256", "role_receipt_sha256", "owner_secret_sha256",
                                "native_reference_file"}
    claim = receipt.get("native_reference_file")
    need(set(receipt) == required and pin(receipt.get("owner_secret_sha256"))
         and type(claim) is dict and set(claim) == CLAIM and claim["file"] == "native-reference.private.json"
         and pin(claim["sha256"]) and type(claim["bytes"]) is int and 0 < claim["bytes"] <= 8*1024*1024,
         "exact-projection-receipt-and-unopened-private-reference-commitment")
    pins = receipt.get("role_receipt_sha256")
    need(type(pins) is dict and set(pins) == set(FROZEN_ROLES) and all(pin(p) for p in pins.values())
         and len(set(pins.values())) == 3 and pins["assessment"] == args.assessment_worker_sha256
         and pin(receipt.get("authorization_sha256")), "same-complete-three-role-project-custody")
    return receipt


def checked_role_receipt(args, project, role):
    directory = args.project_dir / "worker" / role
    require_directory(directory, {"role.safe.json", "candidates.private.json"} |
                      ({"supervision.private.json"} if role != "assessment" else set()))
    card = document(directory / "role.safe.json", project["role_receipt_sha256"][role], 16_384)
    unchanged = source_ancestry(args) | {
        "status": "sealed-owner-local-role", "role": role, "geometry": FROZEN_ROLES[role],
        "authorization_sha256": project["authorization_sha256"], "owner_key_in_worker": False,
        "held_truth_in_worker": False,
    }
    same({k: card.get(k) for k in unchanged}, unchanged, "exact-source-metadata-and-fixed-role-counts")
    for field, filename in (("candidates", "candidates.private.json"), ("supervision", "supervision.private.json")):
        item = card[field]
        if role == "assessment" and field == "supervision":
            need(item is None, "held-worker-contains-no-supervision")
        else:
            need(type(item) is dict and set(item) == CLAIM and item["file"] == filename
                 and pin(item["sha256"]) and type(item["bytes"]) is int and 0 < item["bytes"] <= 8*1024*1024,
                 "bounded-source-role-content-pins")
    return card


def authenticate_blind(args, source, e665_encoder):
    require_directory(args.project_dir)
    require_directory(args.fit_dir, {"fit.lock.safe.json", "fit.private.npz"})
    require_directory(args.score_dir, {"rank.safe.json", "scores.private.npz"})
    project = read_projection(args)
    prior_pins, source_candidate_pins = {}, {}
    for role in ("fit", "tune"):
        card = checked_role_receipt(args, project, role)
        prior_pins[role] = project["role_receipt_sha256"][role]
        source_candidate_pins[role] = card["candidates"]["sha256"]
    need(len(set(source_candidate_pins.values())) == 2, "distinct-fit-tune-candidate-commitments")
    fit = document(args.fit_dir / "fit.lock.safe.json", args.fit_lock_sha256)
    width = validate_fit_lock(args, fit, e665_encoder, prior_pins, source_candidate_pins)
    fit_arrays = compact(args.fit_dir, "fit.private.npz", fit["fit_state"], fit_schema(width))
    check_fit_state(fit_arrays, fit["fit_report"])
    assessment_dir = args.project_dir / "worker" / "assessment"
    sealed = checked_role_receipt(args, project, "assessment")
    worker, candidate, not_truth = source.load_worker(
        assessment_dir, args.assessment_worker_sha256, role="assessment",
        source_stage_sha256=args.source_stage_sha256, protocol_sha256=PROTOCOL,
    )
    same(sealed, worker, "identical-independently-and-source-verified-blind-worker-receipt")
    need(not_truth is None and worker["candidates"]["sha256"] not in source_candidate_pins.values(),
         "no-duplicate-role-carrier-or-held-supervision")
    score = document(args.score_dir / "rank.safe.json", args.rank_sha256)
    validate_rank_lock(args, score, worker, e665_encoder, fit)
    arrays = compact(args.score_dir, "scores.private.npz", score["compact"], rank_schema())
    rows, atoms = verify_rank_packet(arrays, candidate, score["feature_receipt"])
    return worker, candidate, rows, atoms, fit


def grade(args, source, e665_encoder):
    worker, candidate, rows, atoms, fit = authenticate_blind(args, source, e665_encoder)
    # Only the preauthenticated score path can reach this call.
    owner, keys = source.load_held_owner(
        args.project_dir / "owner" / "assessment", args.assessment_owner_sha256,
        worker, args.assessment_worker_sha256, candidate,
    )
    need(owner.get("assessment_worker_receipt_sha256") == args.assessment_worker_sha256
         and owner.get("assessment_candidates_sha256") == worker["candidates"]["sha256"]
         and type(owner.get("assessment_components")) is int and owner["assessment_components"] == metrics.COMPONENTS
         and owner.get("allowed_worker_input") is False, "exact-sealed-local-owner-key-bindings")
    effects = metrics.analyze(candidate, rows, keys, atoms)
    return {
        "study": STUDY, "status": "complete-owner-local-assessment-aggregate", "role": "assessment",
        "protocol_sha256": PROTOCOL, "grader_stage_sha256": args.grader_stage_sha256,
        "ranker_stage_sha256": args.ranker_stage_sha256, "source_stage_sha256": args.source_stage_sha256,
        "e666_stage_sha256": E666, "e666_capacity_sha256": CAPACITY, "e665_stage_sha256": E665,
        "projection_sha256": args.projection_sha256, "fit_lock_sha256": args.fit_lock_sha256,
        "held_role_receipt_sha256": args.assessment_worker_sha256,
        "held_owner_receipt_sha256": args.assessment_owner_sha256, "rank_sha256": args.rank_sha256,
        "compact_sha256": args.compact_sha256, "candidate_carrier_sha256": worker["candidates"]["sha256"],
        "complete_score_and_fit_custody_validated_before_held_key": True, "held_owner_key_stayed_local": True,
        "held_rows_ranks_and_labels_emitted": False, "model_executed_by_grader": False,
        "fit_tune_census": {role: FROZEN_ROLES[role] for role in ("fit", "tune")},
        "fit_tune_attrition": {"fit_candidate_occurrences_lost": 0, "fit_requests_lost": 0,
                               "tune_candidate_occurrences_lost": 0, "tune_requests_lost": 0},
        "fit_geometry": {"common_chart_width": fit["fit_report"]["chart"]["chart_width"],
                         "centered_fit_radius": fit["fit_report"]["chart"]["fit_radius"],
                         "actual_fit_scores_matched_relative_upper":
                             fit["fit_report"]["pairwise_realized_fit_rms_relative_spread_upper"],
                         "maximum_certified_fit_loss_gap_upper":
                             max(x["certified_loss_gap_upper"] for x in fit["fit_report"]["arms"].values()),
                         "zero_state_weighted_gradient_difference_norm":
                             fit["fit_report"]["weighted_zero_gradient_row_minus_column_norm"],
                         "zero_state_unweighted_diagonal_dyad_difference_norm":
                             fit["fit_report"]["unweighted_row_minus_column_meandiag_dyad_norm"]},
        "tuning_selected_any_parameter_or_arm": False,
        "scope": "fixed_supplied_structural_carrier_and_matched_rival_assignment",
    } | effects


def manifest(directory, name, digest, members, *, exact=False):
    raw = read(directory / name, digest, 32_768, private=False)
    entries = {}
    for line in raw.decode("ascii").splitlines():
        h, word = line.split("  ", 1)
        path = Path(word)
        need(pin(h) and not path.is_absolute() and path.as_posix() == word and ".." not in path.parts
             and word not in entries, "exact-bounded-stage-manifest-member-name")
        item = directory / word
        need(item.resolve(strict=True) == item, "pinned-stage-file-kept-local")
        read(item, h, NPZ_LIMIT, private=False)
        entries[word] = h
    need(members <= entries.keys() and (not exact or members == entries.keys()), "exact-required-stage-roster")
    return entries


def authenticate_stage(args):
    manifest(HERE, "E668_GRADE_STAGE.sha256", args.grader_stage_sha256, GRADE_FILES, exact=True)
    source = args.source_stage
    rank = args.ranker_stage
    need(args.source_stage_sha256 == SOURCE_STAGE, "exact-agreed-e668-source-stage")
    manifest(source, "E668_SOURCE_STAGE.sha256", args.source_stage_sha256,
             {"project_e668.py", "SOURCE_LOCK_E668.json"})
    need(args.ranker_stage_sha256 == RANKER_STAGE, "exact-repinned-e668-ranker-stage")
    rank_seal = manifest(rank, "E668_RANKER_STAGE.sha256", args.ranker_stage_sha256,
                         {"ranker_e668.py", "interval_e668.py", "run_e668.py", "PROSPECTIVE_E668.md"})
    need(rank_seal["PROSPECTIVE_E668.md"] == PROTOCOL, "same-exact-locked-e668-prospect")
    e665 = source / "parents" / "e665"
    identity = manifest(e665, "E665_STAGE.sha256", E665, {"SOURCE_LOCK_E665.json", "rank_e665.py"})
    need(identity["SOURCE_LOCK_E665.json"] == E665_LOCK, "exact-ancestor-e665-encoder-lock")
    encoder = document(e665 / "SOURCE_LOCK_E665.json", E665_LOCK, 16_384, private=False)["encoder"]
    sys.path.insert(0, str(source))
    module = importlib.import_module("project_e668")
    need(Path(module.__file__).resolve() == source / "project_e668.py"
         and module.verify_stage(args.source_stage_sha256)["e666_capacity_sha256"] == CAPACITY,
         "verified-original-source-stage-import-and-capacity")
    return module, encoder


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("project-dir", "fit-dir", "score-dir", "source-stage", "ranker-stage", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("source-stage", "ranker-stage", "grader-stage", "projection", "fit-lock", "assessment-worker",
                 "assessment-owner", "rank", "compact"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    try:
        require_directory(args.output.parent)
        need(args.output.is_absolute() and not args.output.exists() and not args.output.is_symlink(),
             "fresh-owner-only-aggregate-output")
        source, encoder = authenticate_stage(args)
        payload = canonical(grade(args, source, encoder))
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as out:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        print(sha(payload))
    except Exception as error:
        text = str(error)
        if re.fullmatch(r"e668-[a-z0-9-]+", text) is None:
            text = "e668-bounded-owner-grade-stop"
        parser.exit(2, text + "\n")


if __name__ == "__main__":
    main()
