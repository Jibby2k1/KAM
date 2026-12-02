"""Independently audit E433 membership and grade its immutable E430 supplement."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import math
import stat

import numpy as np

import grade_e430 as original
import metrics_e430 as parent
from e424_io import digest, encode, pin, stage_lock
from metrics_supplement_e433 import METRICS, supplement

HERE = Path(__file__).resolve().parent
MANIFEST = "E433_OWNER_SUPPLEMENT.sha256"
FILES = {"PROSPECTIVE_SUPPLEMENT_E433.md", "PROSPECTIVE_E433.md", "PROSPECTIVE_GRADE_E430.md",
         "grade_e430.py", "metrics_e430.py", "e424_io.py", "supplement_e433.py", "metrics_supplement_e433.py",
         "fixture_supplement_e433.py", "GENERATED_SUPPLEMENT_E433.safe.json", "HANDOFF_SUPPLEMENT_E433.md"}
PROTOCOL = "6ba8da1652ac452aa609a0a554b109a765aa9fe80ea494563befcc862b64086a"
DIRECT_PROTOCOL = "4008375ba7f14821e4bb9b051e12723303244267f8ab2a95f7cbd77da0d6c0f8"
DIRECT_STAGE = "c31fe8d92ddc5ab0904b07f56bb7e7b8cdeaaaec207853b4a396133b440a27c6"
DIRECT_STUDY = "kam-contractnli-direct-template-head-e433-v1"
PARENT_STAGE = "5f9222b6fc1d9b78e104a9a6bef89e82ba24663247e6d4f945b84822f72284f7"
PARENT_SELECTION = "c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247"
PARENT_SCORE = {
    "dev": ("21f93948727ff5710e29c34df5b05152557566c8da2cad3065fe32dc6933ac59",
            "3be1c7a2f41559dd56b24d4c68374fac09a88065b6a8cedf229947196ada94b6"),
    "test": ("a0cf03dee226445a61e19202be6d93bd37dc7c821f3dbe3f7a0d2fc279cb3e61",
             "28f8ad0ade7231a2787ff2611f177683531ffd552ffd9c8d750e3a790c5e22c8"),
}
STUDY = "kam-contractnli-owner-direct-supplement-e433-v1"
DIRECT_ARM = [{"arm": "template_direct", "seed": seed} for seed in parent.SEEDS]
DIRECT_RANK_FIELDS = {"study", "protocol_sha256", "stage_sha256", "role", "rows", "candidates",
                      "source_safe_sha256", "blind_artifacts", "selection_sha256", "parent_e430_selection_sha256",
                      "parent_e430_rank_receipt_sha256", "ranking_sha256", "arms", "runtime", "fitted_runtime",
                      "known_query_rows", "unknown_query_rows", "unknown_distinct_token_templates",
                      "native_gold_opened", "temperature_order_checks", "original_parent_score_arrays_opened",
                      "rank_application_s"}
FIT_FIELDS = {"selected_ridge", "rate", "age", "templates", "dimension", "trained_scalars",
              "template_set_sha256", "matched_exposure", "tuning_grid", "fit_tune_feature_displacement",
              "selected_bounded_independent_gradient", "tuning_template_temperature_diagnostic", "study",
              "protocol_sha256", "stage_sha256", "parent_e430_stage_sha256", "parent_e430_selection_sha256",
              "fit", "tuning", "runtime", "template_private_sha256", "checkpoints", "application_s",
              "e430_parent_total_suite_fitting_s", "held_inputs_or_grades_opened"}
POWERS = (-2, -1, 0, 1, 2)
RIDGES = (.001, .01, .1)
FIT_TEMPLATE_COUNT = 17


def verify_stage(expected):
    files = stage_lock(HERE, MANIFEST, expected, FILES)
    original.need(files["PROSPECTIVE_SUPPLEMENT_E433.md"] == PROTOCOL and files["PROSPECTIVE_E433.md"] == DIRECT_PROTOCOL
                  and files["grade_e430.py"] == "09989e440048c7c8eabe574d295fbea38080294d73302ac1dcf1a8dfdb2e8892"
                  and files["metrics_e430.py"] == "bfdb49ba182ed0fa4bb6d22d1d87bbf133bb7ed8ddd09343363f5309b71070de",
                  "e433-locked-prospective-and-parent-owner-source")


def strict_directory(path, roster):
    info = path.stat(follow_symlinks=False)
    original.need(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
                  and {child.name for child in path.iterdir()} == roster,
                  "e433-supplement-owner-seal-roster")


def numeric_metric(value, lower, upper):
    return type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper


def audit_choice(selection, parent_selection):
    fields = {"ridge", "seed", "map", "complete3", "complete5", "recall3", "recall5", "positive_nll",
              "selected_fit_wall_s", "full_fit_wall_s"}
    coords = [(reg, seed) for reg in RIDGES for seed in parent.SEEDS]
    rows = selection["tuning_grid"]
    original.need(type(rows) is list and len(rows) == len(coords), "e433-supplement-registered-tuning-sized")
    grid = {}
    for (reg, seed), row in zip(coords, rows, strict=True):
        original.need(set(row) == fields and (row["ridge"], row["seed"]) == (reg, seed)
                      and all(numeric_metric(row[k], 0., 1.) for k in ("map", "complete3", "complete5", "recall3", "recall5"))
                      and numeric_metric(row["positive_nll"], -1e-12, math.inf)
                      and numeric_metric(row["full_fit_wall_s"], 0., math.inf)
                      and numeric_metric(row["selected_fit_wall_s"], 0., row["full_fit_wall_s"]),
                      "e433-supplement-registered-tuning-grid")
        grid[reg, seed] = row
    rank = []
    for reg in RIDGES:
        rs = [grid[reg, seed] for seed in parent.SEEDS]
        rank.append((-math.fsum(r["map"] for r in rs), -math.fsum(r["complete5"] for r in rs),
                     math.fsum(r["positive_nll"] for r in rs), -reg))
    expected = -min(rank)[-1]
    original.need(selection["selected_ridge"] == expected, "e433-supplement-selected-tuning-lambda")
    for s, a, b in zip(parent.SEEDS, parent_selection["matched_exposure"], selection["matched_exposure"], strict=True):
        original.need(a["seed"] == b["seed"] == s
                      and a["update_tape_sha256"] == b["parent_full_tape_sha256"]
                      and a["updates"] == b["updates_executed_per_trial"] == 256
                      and a["queries_exposed"] == b["query_exposures_executed_per_trial"]
                      and b["selected_updates"] == selection["age"] and pin(b["selected_tape_sha256"]),
                      "e433-supplement-identical-parent-exposure")


def audit_fit(path, selection_pin, parent_selection):
    strict_directory(path, {"selection.safe.json", "template-keys.private.npz", "checkpoints"})
    doc = original.read_doc(path / "selection.safe.json", selection_pin, private=True)
    original.need(set(doc) == FIT_FIELDS and doc["study"] == DIRECT_STUDY and doc["protocol_sha256"] == DIRECT_PROTOCOL
                  and doc["stage_sha256"] == DIRECT_STAGE and doc["parent_e430_stage_sha256"] == PARENT_STAGE
                  and doc["parent_e430_selection_sha256"] == PARENT_SELECTION
                  and doc["held_inputs_or_grades_opened"] is False and doc["fit"] == parent_selection["fit"]
                  and doc["tuning"] == parent_selection["tuning"]
                  and all(doc[x] == parent_selection["choices"]["true"][x] for x in ("rate", "age"))
                  and doc["templates"] == FIT_TEMPLATE_COUNT and doc["dimension"] == 384
                  and doc["trained_scalars"] == 6528, "e433-supplement-exact-sealed-fit")
    audit_choice(doc, parent_selection)
    data = original.read(path / "template-keys.private.npz", doc["template_private_sha256"], 16 * 1024, private=True)
    with np.load(BytesIO(data), allow_pickle=False) as z:
        original.need(z.files == ["template_sha256_bytes"], "e433-supplement-template-file-schema")
        arr = z["template_sha256_bytes"]
    original.need(arr.dtype == np.uint8 and arr.shape == (FIT_TEMPLATE_COUNT, 32), "e433-supplement-template-file-geometry")
    keys = tuple(x.tobytes().hex() for x in arr)
    original.need(keys == tuple(sorted(set(keys))) and digest(encode(keys)) == doc["template_set_sha256"],
                  "e433-supplement-template-table-commitment")
    check_dir = path / "checkpoints"
    expected = {f'template_direct-{seed}.npz' for seed in parent.SEEDS}
    strict_directory(check_dir, expected)
    for rec, seed in zip(doc["checkpoints"], parent.SEEDS, strict=True):
        filename = f"template_direct-{seed}.npz"
        original.need(set(rec) == {"arm", "seed", "filename", "sha256"} and rec["arm"] == "template_direct"
                      and rec["seed"] == seed and rec["filename"] == filename,
                      "e433-supplement-checkpoint-recognized-coordinate")
        raw = original.read(check_dir / filename, rec["sha256"], 4 * 1024**2, private=True)
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            original.need(z.files == ["beta"], "e433-supplement-checkpoint-array")
            value = z["beta"]
        original.need(value.shape == (17, 384) and value.dtype == np.float32 and np.isfinite(value).all(),
                      "e433-supplement-exact-coefficient-shape")
    return doc, keys


def template_keys(raw, doc):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        original.need(len(z.files) == len(original.TOKEN_FIELDS) and set(z.files) == original.TOKEN_FIELDS,
                      "e433-supplement-full-token-roster")
        seq, values, refs = (z[name] for name in ("query_sequence_indptr", "query_tokens", "query_reference"))
    unique, n = doc["unique_query_tokens"], doc["questions"]
    original.need(type(n) is type(unique) is int and 1 <= unique <= 17 and n >= unique
                  and seq.dtype == np.int64 and seq.shape == (unique + 1,) and values.dtype == np.int32 and values.ndim == 1
                  and seq[0] == 0 and seq[-1] == len(values) and len(values) == doc["query_unique_token_total"]
                  and ((np.diff(seq) >= 4) & (np.diff(seq) <= 8192)).all()
                  and ((0 < values) & (values < 30522)).all() and (values[seq[:-1]] == 101).all()
                  and (values[seq[1:] - 1] == 102).all() and refs.dtype == np.int32 and refs.shape == (n,)
                  and np.array_equal(np.unique(refs), np.arange(unique)), "e433-supplement-full-token-key-geometry")
    keys = tuple(sha256(values[a:b].astype("<i4", copy=False).tobytes()).hexdigest()
                 for a, b in zip(seq[:-1], seq[1:], strict=True))
    original.need(len(set(keys)) == unique, "e433-supplement-no-duplicate-exact-token-keys")
    return keys, [keys[r] for r in refs]


def validate_fit_templates(receipt_path, tokens_path, ancestry, frozen_keys):
    pins = ancestry["fit"]
    doc = original.read_doc(receipt_path, pins["token_receipt_sha256"], private=True)
    original.need(doc["study"] == original.TOKEN_STUDY and doc["role"] == "fit"
                  and doc["protocol_sha256"] == original.TOKEN_PROTOCOL and doc["context_policy"] == original.CONTEXT
                  and doc["encoder_revision"] == original.E5_REVISION
                  and doc["tokenizer_sha256"] == original.E5_TOKENIZER
                  and doc["long_input_policy_sha256"] == original.E5_POLICY
                  and doc["tokens_sha256"] == pins["tokens_sha256"]
                  and doc["source_safe_sha256"] == pins["source_safe_sha256"]
                  and doc["blind_input_sha256"] == pins["blind_input_sha256"]
                  and doc["gold_or_model_scores_opened"] is False and doc["no_truncation"] is True,
                  "e433-supplement-original-fit-token-receipt")
    raw = original.read(tokens_path, pins["tokens_sha256"], original.MAX_BINARY, private=True)
    fit_keys, _ = template_keys(raw, doc)
    original.need(tuple(sorted(fit_keys)) == frozen_keys, "e433-supplement-frozen-fit-key-roster")
    return doc["questions"]


def verify_direct_release(rank, fit, selection_pin, parent_rank, parent_rank_pin):
    original.need(set(rank) == DIRECT_RANK_FIELDS and rank["study"] == DIRECT_STUDY
                  and rank["protocol_sha256"] == DIRECT_PROTOCOL and rank["stage_sha256"] == DIRECT_STAGE
                  and rank["selection_sha256"] == selection_pin and rank["parent_e430_selection_sha256"] == PARENT_SELECTION
                  and rank["parent_e430_rank_receipt_sha256"] == parent_rank_pin
                  and all(rank[k] == parent_rank[k] for k in ("role", "rows", "candidates", "source_safe_sha256",
                                                              "blind_artifacts"))
                  and rank["arms"] == DIRECT_ARM and pin(rank["ranking_sha256"])
                  and rank["native_gold_opened"] is False and rank["original_parent_score_arrays_opened"] is False
                  and rank["fitted_runtime"] == fit["runtime"] and rank["runtime"]["device_type"] in ("cpu", "cuda")
                  and numeric_metric(rank["rank_application_s"], 0., math.inf),
                  "e433-supplement-complete-blind-rank-seal")


def read_direct_scores(raw, expected_rows, expected_cols, parent_offsets):
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        original.need(len(z.files) == 3 and set(z.files) == {"scores", "candidate_indptr", "ranked_ordinals"},
                      "e433-supplement-rank-npz-roster")
        scores, indptr, ranks = (z[key] for key in ("scores", "candidate_indptr", "ranked_ordinals"))
    original.need(scores.shape == ranks.shape == (5, expected_cols)
                  and scores.dtype == np.float64 and ranks.dtype == np.int32 and indptr.dtype == np.int64
                  and indptr.shape == (expected_rows + 1,) and np.isfinite(scores).all()
                  and np.array_equal(indptr, parent_offsets)
                  and np.array_equal(parent.exact_ranks(scores, indptr), ranks),
                  "e433-supplement-exact-rank-order-and-occurrences")
    return scores, ranks


def score_audit(direct, ranked, offsets, original_scores, row_keys, fit_keys, release):
    known = set(fit_keys)
    mask = [key in known for key in row_keys]
    observed, fallback = sum(mask), len(mask) - sum(mask)
    unknown_keys = len(set(row_keys) - known)
    original.need(release["known_query_rows"] == observed and release["unknown_query_rows"] == fallback
                  and release["unknown_distinct_token_templates"] == unknown_keys,
                  "e433-supplement-unchanged-key-fallback-census")
    temp_rows = release["temperature_order_checks"]
    original.need(type(temp_rows) is list and len(temp_rows) == len(parent.SEEDS)
                  and [a["seed"] for a in temp_rows] == list(parent.SEEDS), "e433-supplement-temperature-seed-roster")
    for state in temp_rows:
        original.need(state["templates_present"] == len(set(row_keys)) and state["checked_rows"] == len(row_keys)
                      and state["numeric_powers_tested"] == list(POWERS)
                      and state["fallback_query_rows"] == fallback and state["exact_rank_and_roundtrip"] is True
                      and state["calibration_changed_stored_scores"] is False, "e433-supplement-temperature-claim")
    cosine = original_scores[parent.roster_indices()["frozen_cosine"][0]]
    for row, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        s = direct[:, a:b]
        if mask[row]:
            original.need(np.array_equal(s.view(np.uint64), s.astype(np.float32).astype(np.float64).view(np.uint64)),
                          "e433-supplement-known-dense-lossless-promotion")
        else:
            original.need(np.array_equal(s.view(np.uint64), np.broadcast_to(cosine[a:b], s.shape).view(np.uint64)),
                          "e433-supplement-unseen-parent-frozen-cosine-parity")
        for p in POWERS:
            shrunk = np.ldexp(s, -p)
            original.need(np.isfinite(shrunk).all() and np.array_equal(
                np.ldexp(shrunk, p).view(np.uint64), s.view(np.uint64))
                and np.array_equal(np.argsort(-shrunk, kind="stable", axis=1), ranked[:, a:b]),
                "e433-supplement-independent-temperature-order")
    return {"all_assessed_endpoints_seen_during_fit": fallback == 0, "known_endpoints": observed,
            "unknown_endpoints_using_parent_frozen_cosine": fallback, "unknown_distinct_full_token_keys": unknown_keys,
            "distinct_held_full_token_keys": len(set(row_keys)), "known_native_fp32_promotion_lossless": True,
            "independent_temperature_rank_and_inverse_bit_audit": True, "fallback_score_bits_equal_parent": True}


def authorized_template_pairs(owner_key, assigned, expected):
    seen_id, seen_key, result = {}, {}, []
    for i, row in enumerate(owner_key["rows"]):
        group = []
        for j, evidence in enumerate(row["gold"]):
            ident, code = evidence["hypothesis_id"], assigned[2 * i + j]
            original.need(seen_id.setdefault(ident, code) == code and seen_key.setdefault(code, ident) == ident,
                          "e433-supplement-bijection-of-token-and-author-template")
            group.append(code)
        original.need(group[0] != group[1], "e433-supplement-two-distinct-twin-templates")
        result.append(tuple(sorted(group)))
    original.need(len(set(result)) == expected, "e433-supplement-author-template-pair-census")
    return tuple(result)


def compare_parent_aggregate(doc, result, spec, role, rank_pin):
    original.need(doc["study"] == original.STUDY and doc["selection_sha256"] == PARENT_SELECTION
                  and doc["rank_sha256"] == rank_pin and doc["ranker_stage_sha256"] == PARENT_STAGE
                  and doc["source_aggregate_sha256"] == spec["aggregate"] and doc["role"] == role
                  and doc["source_verifier_sha256"] == spec["verifier"]
                  and doc["safe_aggregate_only"] is True, "e433-supplement-native-original-readout-provenance")
    report = doc["metrics"]
    for name in METRICS:
        section = "ordinary" if name in ("complete@5", "macro_average_precision") else "twin"
        old = report[section][name]
        actual = result["outcomes"][name]["methods"]
        for arm in ("true", "hybrid"):
            earlier, replayed = (np.asarray(entry["row_sums_by_seed"]) for entry in (old[arm], actual[arm]))
            original.need(earlier.shape == replayed.shape and np.max(abs(replayed - earlier)) <= (
                1e-12 if name == "macro_average_precision" else 0.),
                "e433-supplement-parent-native-metric-replay")


def owner(args):
    verify_stage(args.stage_sha256)
    spec = original.SOURCE[args.role]
    rank_pin, arrays_pin = PARENT_SCORE[args.role]
    provenance = original.read_doc(args.source_aggregate, spec["aggregate"])
    verifier = original.read_doc(args.source_verifier, spec["verifier"])
    candidates = original.verify_source(spec, args.role, provenance, verifier)
    ancestor = original.read_doc(args.e430_selection, PARENT_SELECTION, private=True)
    rank = original.read_doc(args.e430_rank_receipt, rank_pin, private=True)
    original.verify_release(rank, ancestor, PARENT_STAGE, PARENT_SELECTION, spec, provenance, candidates)
    original.need(rank["ranking_sha256"] == arrays_pin, "e433-supplement-exact-e430-numeric-release")
    direct_fit, key_order = audit_fit(args.e433_selection_dir, args.e433_selection_sha256, ancestor)
    release = original.read_doc(args.e433_rank_receipt, args.e433_rank_sha256, private=True)
    verify_direct_release(release, direct_fit, args.e433_selection_sha256, rank, rank_pin)

    historic, offsets, ranks = original.load_ranks(original.read(args.e430_rank_data, arrays_pin,
                                                                 original.MAX_BINARY, private=True),
                                                    rank["rows"], candidates)
    x, order = read_direct_scores(original.read(args.e433_rank_data, release["ranking_sha256"], original.MAX_BINARY,
                                                 private=True), rank["rows"], candidates, offsets)
    fit_rows = validate_fit_templates(args.fit_token_receipt, args.fit_tokens, ancestor, key_order)
    held_token = original.read_doc(args.held_token_receipt, rank["blind_artifacts"]["token_receipt_sha256"], private=True)
    original.verify_token_receipt(held_token, spec, provenance, rank)
    raw_tokens = original.read(args.held_tokens, held_token["tokens_sha256"], original.MAX_BINARY, private=True)
    original.verify_references(raw_tokens, held_token, offsets)
    _, held_key_vector = template_keys(raw_tokens, held_token)
    audited = score_audit(x, order, offsets, historic, held_key_vector, key_order, release)
    meta = original.read_doc(args.owner_offsets, held_token["owner_offset_geometry_sha256"], 48_000_000, private=True)
    ids = original.verify_row_coordinates(meta, spec, provenance, offsets)
    original.need((args.e430_owner_aggregate is None) == (args.e430_owner_aggregate_sha256 is None),
                  "e433-supplement-parent-aggregate-paired-flags")
    historical = None
    if args.e430_owner_aggregate:
        historical = original.read_doc(args.e430_owner_aggregate, args.e430_owner_aggregate_sha256, 8_000_000, private=True)

    # Assessment gold enters only after both released score wires, full templates and blind row geometry.
    key = original.read_doc(args.owner_key, provenance["owner_key_sha256"], 8_000_000, private=True)
    twins = original.verify_key(key, spec, provenance, ids, offsets)
    paired_template_keys = authorized_template_pairs(key, held_key_vector, spec["template_pairs"])
    result = supplement(x, historic, offsets, order, ranks, twins, paired_template_keys, args.role)
    if historical is not None:
        compare_parent_aggregate(historical, result, spec, args.role, rank_pin)
    package = {
        "study": STUDY, "protocol_sha256": PROTOCOL, "supplement_stage_sha256": args.stage_sha256,
        "role": args.role, "safe_aggregate_only": True, "original_e430_decision_changed": False,
        "original_e430_report_replayed": historical is not None, "e430_owner_aggregate_sha256": args.e430_owner_aggregate_sha256,
        "parent_e430_selection_sha256": PARENT_SELECTION, "parent_e430_rank_sha256": rank_pin,
        "e433_selection_sha256": args.e433_selection_sha256, "e433_rank_sha256": args.e433_rank_sha256,
        "source_aggregate_sha256": spec["aggregate"], "source_verifier_sha256": spec["verifier"],
        "fit_templates": FIT_TEMPLATE_COUNT, "fit_query_rows": fit_rows, "twins": spec["twins"], "endpoints": rank["rows"],
        "candidate_occurrences": candidates, "author_and_token_template_bijection_checked": True,
        "owner_key_opened_only_after_blind_validation": True, "held_program_or_reader_text_opened": False,
        "fit_runtime": direct_fit["runtime"], "direct_score_runtime": release["runtime"],
        "parent_score_device_type": rank["device_type"], "seen_template_and_score_contract": audited,
        "original_study_scope": "fixed-author-template evidence annotation localization, conditional on author Entailment",
        "supplement": result,
    }
    return original.write_output(args.output, package)


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("e430-selection", "e430-rank-receipt", "e430-rank-data", "e433-selection-dir",
                "e433-rank-receipt", "e433-rank-data", "fit-token-receipt", "fit-tokens", "held-token-receipt",
                "held-tokens", "owner-offsets", "source-aggregate", "source-verifier", "owner-key", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("stage-sha256", "e433-selection-sha256", "e433-rank-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--role", required=True, choices=tuple(original.SOURCE))
    parser.add_argument("--e430-owner-aggregate", type=Path)
    parser.add_argument("--e430-owner-aggregate-sha256")
    try:
        print(owner(parser.parse_args()))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        message = str(error)
        if type(error) is ValueError and message.startswith(("e433-", "blind-", "owner-", "sealed-", "held-", "json-",
                                                            "exact-", "joint-", "safe-", "bootstrap-")):
            raise SystemExit(message) from None
        raise SystemExit("e433-supplement-input-custody-or-schema") from None


if __name__ == "__main__":
    main()
