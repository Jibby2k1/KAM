"""Authenticate sealed E428/E424 outputs, then calculate owner-only native-dev decisions."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
import math
import re
import stat

import numpy as np

from e424_features import NATIVE, bundle
from e424_io import Stop, digest, encode, need, pin, read_bytes, stage_lock, stable_json, write_new
from e424_owner_source import RANK_ROWS as PARENT_AXES, native_keys, source
from e426_model import cosine_logits
from metrics_e428 import (AXES, BACKGROUND, BASE, DRAWS, GENUINE, ORDINARY_SEED, SEEDS, TWIN_SEED,
                          measure, stable_ranks)

HERE = Path(__file__).resolve().parent
MANIFEST = "E428_OWNER_GRADE.sha256"
FILES = {"PROSPECTIVE_E428.md", "e424_io.py", "e424_features.py", "export_finqa_role_labels.py",
         "e424_owner_source.py", "e426_model.py", "metrics_e428.py", "grade_e428.py", "fixture_grade_e428.py",
         "GENERATED_OWNER_GRADE_E428.safe.json", "HANDOFF_OWNER_GRADE_E428.md"}
GRADE_STUDY = "kam-finqa-matched-twin-owner-grade-e428-v1"
E428_STUDY = "kam-finqa-matched-twin-loss-e428-v1"
E424_STUDY = "kam-finqa-evidence-rank-e424-v1"
PROTOCOL = "8a7c6fb4b65b2e54db9ff3af91afd1350c6ec61b7aacb229c1538b88bd81197c"
DRIVER = "a8362b0a49d81bf4b8aa170aef3d9f3e38b8cc7def8bae3a64508f0b7ee37740"
PRE_FIT = "170c9cfc19cdc75a97f4dcc0e5b37586aedc5ca658164ebb69ce6539298719df"
PARENT_STAGE = "55e120d3d8e28044fb56ebd636bf0a0e2504e650a1535d3e1a77c66cf6fcda2d"
PARENT_SELECTION = "3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8"
PARENT_PROTOCOL = "5c657dce17cd97b8c4def52893b29dafd3e7fb771424d4532a59599bbe349fdf"
PARENT_OWNER = "683da9bb9baa64a98f7b7dc38ff81da34f517464aa0f64111b457b1697e29df0"
DEV_TOKEN = "3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2"
DEV_ENCODING = "22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959"
DEV_SOURCE = NATIVE["official-development"].source
DEV_WIRE = NATIVE["official-development"].wire
ROLE_TWINS = {
    "fit": "f8e66ef60d1d9563677bf4bb0d58d184eb1f515a13b11658efe9a31fe2848645",
    "tuning": "76e71448aaaf3b78e08fec67da1eb6a55e86750bf22bfce394cbe1bbd8187a9a",
}
TWIN_PAIRS = 123
TWIN_COMPONENTS = 99
LAMBDAS = (.125, .25, .5, 1.)
STATE_SHAPE = (384, 16)
RUNTIME = {"device_type": "cuda", "device_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
           "torch_version": "2.8.0+cu128"}
NATIVE_SCHEDULE = {"rate": .01, "age": 256, "batch": 32}
SELECTED = "selected"
STOPPED = "stopped-no-eligible-auxiliary-weight"
NATIVE_ORDINARY = 883
NATIVE_CANDIDATES = 26834
BASE_ROWS = [i for i, (arm, _) in enumerate(AXES) if arm == BASE]
PARENT_ROWS = [i for i, (arm, _) in enumerate(PARENT_AXES) if arm == "true"]
FIT_KEYS = {"study", "protocol_sha256", "pre_fit_stage_sha256", "parent_stage_sha256", "native_dev_opened", "states",
            "status", "chosen_lambda", "schedule", "runtime", "base_replay", "matched_exposure", "tuning_nll_only",
            "tuning_grid", "driver_sha256", "parent_selection_sha256", "fit", "tuning"}
DEV_PINS = {"token_receipt_sha256", "encoding_receipt_sha256", "tokens_sha256", "features_sha256",
            "blind_input_sha256", "source_safe_sha256"}
RANK_KEYS = DEV_PINS | {"study", "role", "protocol_sha256", "driver_sha256", "selection_sha256",
                       "parent_selection_sha256", "rows", "candidates", "arms", "ranking_sha256",
                       "native_gold_opened"}
PARENT_RANK_KEYS = (RANK_KEYS - {"role", "driver_sha256", "parent_selection_sha256"}) | {"stage_sha256"}
METRICS = {"complete_at_3", "recall_at_3", "positive_nll", "strict_exclusive_both", "strict_and_complete_at_3"}


def verify_grade_stage(want):
    bound = stage_lock(HERE, MANIFEST, want, FILES)
    need(bound["PROSPECTIVE_E428.md"] == PROTOCOL, "e428-owner-source-prospect")


def read_json(path, want, limit=1024 * 1024):
    return stable_json(read_bytes(path, want, limit, private=False))


def checked_id(value):
    if value is None:
        return None
    need(type(value) is str and re.fullmatch(r"[1-9][0-9]{0,11}(?:_[0-9]{1,6})?", value),
         "e428-slurm-job-id")
    return value


def tune_row(record, coordinates):
    need(type(record) is dict and set(record) == METRICS | set(coordinates)
         and all(record[k] == v for k, v in coordinates.items())
         and all(type(record[k]) in (int, float) and math.isfinite(record[k]) for k in METRICS),
         "e428-owner-tuning-grid-coordinate")
    need(0. <= record["complete_at_3"] <= record["recall_at_3"] <= 1.
         and 0. <= record["strict_and_complete_at_3"] <= record["strict_exclusive_both"] <= 1.
         and record["positive_nll"] >= -1e-12, "e428-owner-tuning-grid-value")
    return record


def check_selection_choice(seal):
    native_grid = seal["tuning_grid"]
    zero = seal["tuning_nll_only"]
    axes = [(a, lam, s) for a in (GENUINE, BACKGROUND) for lam in LAMBDAS for s in SEEDS]
    need(type(native_grid) is list and type(zero) is list and len(native_grid) == len(axes)
         and len(zero) == len(SEEDS), "e428-owner-tuning-grid-size")
    baseline = [tune_row(row, {"seed": seed}) for seed, row in zip(SEEDS, zero, strict=True)]
    grid = {axis: tune_row(row, dict(zip(("arm", "lambda", "seed"), axis)))
            for axis, row in zip(axes, native_grid, strict=True)}
    options = []
    for lam in LAMBDAS:
        genuine = [grid[GENUINE, lam, seed] for seed in SEEDS]
        control = [grid[BACKGROUND, lam, seed] for seed in SEEDS]
        for arm in (genuine, control):
            changes = [selected["complete_at_3"] - base["complete_at_3"]
                       for selected, base in zip(arm, baseline, strict=True)]
            if min(changes) < -.03 - 1e-12 or sum(changes) / len(SEEDS) < -.01 - 1e-12:
                break
        else:
            fields = ("strict_exclusive_both", "strict_and_complete_at_3", "complete_at_3", "recall_at_3")
            options.append((*(-sum(row[k] for row in genuine) for k in fields), lam))
    chosen = min(options)[-1] if options else None
    need(chosen == seal["chosen_lambda"] and seal["status"] == (STOPPED if chosen is None else SELECTED),
         "e428-owner-tuning-choice")
    return chosen


def check_replay_and_roles(seal):
    for role, expected in ROLE_TWINS.items():
        bound = seal[role]
        numeric, scope = bound["numeric"], NATIVE[role]
        need(set(bound) == {"numeric", "twin_role_receipt_sha256"} and bound["twin_role_receipt_sha256"] == expected
             and set(numeric) == DEV_PINS | {"owner_label_receipt_sha256"}
             and all(pin(v) for v in numeric.values())
             and numeric["source_safe_sha256"] == scope.source and numeric["blind_input_sha256"] == scope.wire,
             "e428-owner-fit-role-binding")
    expected_flags = {"weights_bit_exact", "tuning_logits_bit_exact", "selected_tuning_metrics_exact"}
    hashes = {"archived_state_sha256", "state_arrays_sha256", "tuning_logits_sha256"}
    tape_counts = {"updates", "query_exposures", "active_query_exposures", "batches_with_twin", "directed_comparisons"}
    tape_sha = {"update_tape_sha256", "parent_full_tape_sha256", "auxiliary_roster_sha256"}
    for s, replay, tape in zip(SEEDS, seal["base_replay"], seal["matched_exposure"], strict=True):
        need(set(replay) == {"seed"} | expected_flags | hashes and replay["seed"] == s
             and all(replay[k] is True for k in expected_flags) and all(pin(replay[k]) for k in hashes),
             "e428-owner-base-fit-replay")
        need(set(tape) == {"seed"} | tape_counts | tape_sha and tape["seed"] == s
             and all(type(tape[k]) is int and tape[k] > 0 for k in tape_counts)
             and tape["updates"] == 256 and tape["query_exposures"] == 8154
             and tape["batches_with_twin"] <= min(tape["updates"], tape["active_query_exposures"])
             and tape["active_query_exposures"] <= tape["directed_comparisons"] <= 9 * tape["active_query_exposures"]
             and tape["active_query_exposures"] <= tape["query_exposures"]
             and all(pin(tape[k]) for k in tape_sha)
             and tape["update_tape_sha256"] == tape["parent_full_tape_sha256"], "e428-owner-fit-exposure")


def check_owner_directories(path, files):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700
         and {p.name for p in path.iterdir()} == set(files), "e428-owner-exact-directory")


def load_fit(path, want):
    need(path.is_dir() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o700,
         "e428-owner-private-fit")
    seal = read_json(path / "selection.safe.json", want)
    need(type(seal) is dict and set(seal) == FIT_KEYS and seal["study"] == E428_STUDY
         and seal["protocol_sha256"] == PROTOCOL and seal["pre_fit_stage_sha256"] == PRE_FIT
         and seal["parent_stage_sha256"] == PARENT_STAGE and seal["parent_selection_sha256"] == PARENT_SELECTION
         and seal["driver_sha256"] == DRIVER and seal["native_dev_opened"] is False
         and seal["schedule"] == NATIVE_SCHEDULE and all(seal["runtime"][k] == v for k, v in RUNTIME.items()),
         "e428-owner-immutable-fit-scope")
    check_replay_and_roles(seal)
    choice = check_selection_choice(seal)
    if choice is None:
        check_owner_directories(path, {"selection.safe.json"})
        need(seal["states"] == [], "e428-owner-stop-checkpoint-scope")
        return seal, None

    check_owner_directories(path, {"selection.safe.json", "checkpoints"})
    weights = []
    states = seal["states"]
    state_files = {f"{arm}-{seed}.npz" for arm, seed in AXES}
    check_owner_directories(path / "checkpoints", state_files)
    need(type(states) is list and len(states) == len(AXES), "e428-owner-state-denominator")
    for row, (arm, seed) in zip(states, AXES, strict=True):
        file = f"{arm}-{seed}.npz"
        need(set(row) == {"arm", "seed", "filename", "state_sha256", "array_sha256"}
             and (row["arm"], row["seed"], row["filename"]) == (arm, seed, file),
             "e428-owner-state-coordinate")
        raw = read_bytes(path / "checkpoints" / file, row["state_sha256"], 2 * 1024**2)
        with np.load(BytesIO(raw), allow_pickle=False) as values:
            need(len(values.files) == 2 and set(values.files) == {"u", "v"}, "e428-owner-state-npz")
            values = {k: values[k] for k in values.files}
        need(all(v.shape == STATE_SHAPE and v.dtype == np.float32 and np.isfinite(v).all() for v in values.values()),
             "e428-owner-state-numbers")
        pin_arrays = digest(b"e428-u-v-f32le\0" + b"".join(values[k].astype("<f4", copy=False).tobytes()
                                                            for k in ("u", "v")))
        need(pin_arrays == row["array_sha256"], "e428-owner-state-array-digest")
        if arm == BASE:
            index = SEEDS.index(seed)
            need(pin_arrays == seal["base_replay"][index]["state_arrays_sha256"], "e428-owner-baseline-state-replay")
        weights.append(values)
    return seal, weights


def load_scores(path, receipt, axes, questions=NATIVE_ORDINARY, candidates=NATIVE_CANDIDATES):
    raw = read_bytes(path / "ranking.private.npz", receipt["ranking_sha256"], 24 * 1024**2)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        keys = {"scores", "candidate_indptr", "ranked_ordinals"}
        need(len(z.files) == len(keys) and set(z.files) == keys, "e428-owner-rank-array-roster")
        scores, offsets, ranks = (z[k] for k in ("scores", "candidate_indptr", "ranked_ordinals"))
    need(scores.dtype == np.float32 and ranks.dtype == np.int32 and offsets.dtype == np.int64
         and scores.shape == ranks.shape == (len(axes), candidates) and offsets.shape == (questions + 1,)
         and offsets[0] == 0 and offsets[-1] == candidates and (np.diff(offsets) > 0).all()
         and np.isfinite(scores).all() and np.array_equal(stable_ranks(scores, offsets), ranks),
         "e428-owner-score-rank-schema-or-stable-order")
    return scores, offsets, ranks


def verify_released_role(rank, axes):
    need(rank["arms"] == [{"arm": arm, "seed": seed} for arm, seed in axes]
         and rank["native_gold_opened"] is False and type(rank["rows"]) is type(rank["candidates"]) is int
         and rank["rows"] == NATIVE_ORDINARY and rank["candidates"] == NATIVE_CANDIDATES
         and all(pin(rank[k]) for k in DEV_PINS | {"ranking_sha256"})
         and rank["source_safe_sha256"] == DEV_SOURCE and rank["blind_input_sha256"] == DEV_WIRE
         and rank["token_receipt_sha256"] == DEV_TOKEN and rank["encoding_receipt_sha256"] == DEV_ENCODING,
         "e428-owner-dev-role-binding")


def load_rank_pair(args):
    for p in (args.rank_dir, args.e424_rank_dir):
        check_owner_directories(p, {"rank.safe.json", "ranking.private.npz"})
    a = read_json(args.rank_dir / "rank.safe.json", args.rank_sha256)
    b = read_json(args.e424_rank_dir / "rank.safe.json", args.e424_rank_sha256)
    need(set(a) == RANK_KEYS and a["study"] == E428_STUDY and a["driver_sha256"] == DRIVER
         and a["protocol_sha256"] == PROTOCOL and a["role"] == "official-development"
         and a["selection_sha256"] == args.fit_sha256 and a["parent_selection_sha256"] == PARENT_SELECTION,
         "e428-owner-matched-rank-seal")
    need(set(b) == PARENT_RANK_KEYS and b["study"] == E424_STUDY and b["stage_sha256"] == PARENT_STAGE
         and b["protocol_sha256"] == PARENT_PROTOCOL and b["selection_sha256"] == PARENT_SELECTION,
         "e428-owner-original-rank-seal")
    verify_released_role(a, AXES)
    verify_released_role(b, PARENT_AXES)
    need(all(a[k] == b[k] for k in DEV_PINS), "e428-owner-same-dev-numeric-input")
    observed, reference = load_scores(args.rank_dir, a, AXES), load_scores(args.e424_rank_dir, b, PARENT_AXES)
    check_base_arrays(observed, reference)
    return observed, a


def check_base_arrays(e428, e424):
    s, ind, r = e428
    t, old_ind, orig = e424
    need(np.array_equal(ind, old_ind) and np.array_equal(r[BASE_ROWS], orig[PARENT_ROWS])
         and np.array_equal(s[BASE_ROWS].view(np.uint32), t[PARENT_ROWS].view(np.uint32)),
         "e428-owner-baseline-full-array-bitwise-replay")


def parent_counts(report, original):
    ordinary = {"complete_at_3": "complete@3", "recall_at_3": "recall@3",
                "complete_at_5": "complete@5", "recall_at_5": "recall@5"}
    twins = {"strict_exclusive": "twin_strict_exclusive",
             "strict_and_complete_at_3": "twin_strict_and_complete@3"}
    equality = {}
    for new_section, old_section, mapping in (("ordinary", "ordinary", ordinary), ("twins", "twin", twins)):
        for new_metric, old_metric in mapping.items():
            here = report[new_section]["scores"][new_metric][BASE]["sum_by_seed"]
            there = original[old_section]["scores"][old_metric]["true"]["row_score_sums_by_seed"]
            difference = np.asarray(here) - np.asarray(there)
            tolerance = 1e-10 if "recall" in new_metric else 0.
            need(np.max(abs(difference)) <= tolerance, "e428-owner-original-baseline-counts")
            equality[new_metric] = True
    return equality


def verify_target_roster(panel, receipt, gold, components, pairs):
    need(len(gold) == len(components) == NATIVE_ORDINARY and len(pairs) == TWIN_PAIRS
         and len({components[a] for a, _ in pairs}) == TWIN_COMPONENTS
         and len(set(components)) == receipt["census"]["groups"]["strict_report_components"]
         and sum(len(g) > 3 for g in gold) == receipt["census"]["questions_gold_arity_exceeds_three"],
         "e428-owner-native-denominator")
    need(all(g and min(g) >= 0 and max(g) < count for g, count in zip(gold, panel.sizes, strict=True)),
         "e428-owner-support-positions")
    for a, b in pairs:
        sa, sb = (slice(*panel.offsets[i:i+2]) for i in (a, b))
        ga, gb = gold[a], gold[b]
        need(len(ga) == len(gb) <= 3 and ga - gb and gb - ga and components[a] == components[b]
             and np.array_equal(panel.kref[sa], panel.kref[sb]) and np.array_equal(panel.kinds[sa], panel.kinds[sb])
             and sorted(panel.kinds[sa][list(ga)]) == sorted(panel.kinds[sb][list(gb)]),
             "e428-owner-twin-exact-candidate-type-coordinate")


def run(args):
    verify_grade_stage(args.grade_stage_sha256)
    need(args.output.is_absolute() and args.output.parent == args.output.parent.resolve()
         and not args.output.exists() and not args.output.is_symlink(), "e428-owner-fresh-output")
    fit, weights = load_fit(args.fit_dir, args.fit_sha256)
    hpg = {"original_e424_fit_job_id": "53855592", "e428_pair_admission_job_id": "53858861",
           "e428_fit_job_id": checked_id(args.fit_job_id), "e428_rank_job_id": checked_id(args.rank_job_id),
           "e428_owner_grade_job_id": checked_id(args.grade_job_id)}
    provenance = {"study": GRADE_STUDY, "grade_stage_sha256": args.grade_stage_sha256, "driver_sha256": DRIVER,
                  "protocol_sha256": PROTOCOL, "e428_selection_sha256": args.fit_sha256,
                  "e424_selection_sha256": PARENT_SELECTION, "fit_status": fit["status"],
                  "hpgrun_receipts": hpg, "aggregate_only": True, "program_and_execution_answer_opened": False,
                  "official_author_test_opened": False}
    if weights is None:
        result = {**provenance, "status": "stopped-on-tuning-guard", "native_ranks_opened": False,
                  "owner_support_keys_opened": False, "decision": None}
        return write_new(args.output, encode(result))

    selected_paths = ("rank_dir", "rank_sha256", "e424_rank_dir", "e424_rank_sha256",
                      "e424_owner_aggregate", "e424_owner_aggregate_sha256", "dev_bundle", "projection")
    need(all(getattr(args, k) is not None for k in selected_paths)
         and args.e424_owner_aggregate_sha256 == PARENT_OWNER, "e428-owner-complete-grade-inputs")
    (scores, offsets, ranks), rank_receipt = load_rank_pair(args)
    dev = bundle(args.dev_bundle, NATIVE["official-development"], DEV_TOKEN, DEV_ENCODING)
    need(np.array_equal(dev.offsets, offsets) and all(dev.pins[k] == rank_receipt[k] for k in DEV_PINS)
         and dev.groups is None and dev.supports is None, "e428-owner-blind-reconstruction-carrier")
    reconstructed = np.stack([cosine_logits(dev, factors) for factors in weights])
    need(np.max(abs(scores.astype(np.float64) - reconstructed)) <= 1e-3, "e428-owner-fp64-reconstruction")
    original = read_json(args.e424_owner_aggregate, PARENT_OWNER, 2 * 1024**2)
    need(original["study"] == "e424-finqa-native-owner-support-v1"
         and original["fixed_dev_projection_sha256"] == DEV_SOURCE
         and original["selection_seal_sha256"] == PARENT_SELECTION
         and original["dense_rank_receipt_sha256"] == args.e424_rank_sha256
         and original["denominator"]["questions"] == NATIVE_ORDINARY
         and original["denominator"]["twins"] == TWIN_PAIRS,
         "e428-owner-original-aggregate-ancestry")

    receipt = source(args.projection)
    gold, components, pairs = native_keys(args.projection, receipt, offsets)
    verify_target_roster(dev, receipt, gold, components, pairs)
    result = measure(scores, ranks, offsets, gold, components, pairs, reconstructed)
    checks = parent_counts(result, original)
    denom = {"questions": NATIVE_ORDINARY, "candidates": NATIVE_CANDIDATES, "twins": TWIN_PAIRS,
             "report_components": len(set(components)), "twin_report_components": TWIN_COMPONENTS,
             "gold_arity_histogram": {str(k): v for k, v in sorted(Counter(map(len, gold)).items())},
             "three_slot_support_ceiling_questions": sum(len(g) <= 3 for g in gold)}
    relation = {"ranking_arrays_baseline_bit_exact": True, "original_baseline_sums_replayed": checks,
                "ordinary_same_candidate_order": True, "full_e428_joint_gate": "ordinary NI and strict twin gain",
                "strict_margin_scope": "least own-exclusive score minus greatest rival-exclusive score in each direction",
                "positive_nll_scope": "uniform average over authored positives in a full-list categorical softmax",
                "score_scale_scope": "shared 20-scaled rank-16 logits; normalized margin divides each row by max(1, range)",
                "fusion_scope": "E426 lexical–dense fusion is a separate experiment and contributes no scores here",
                "test_scope": "registered independent official test not admitted; reused official development only"}
    envelope = {**provenance, **result, "status": "owner-grade-complete", "chosen_lambda": fit["chosen_lambda"],
                "native_ranks_opened": True, "owner_support_keys_opened": True, "denominator": denom,
                "e428_rank_sha256": args.rank_sha256, "e424_rank_sha256": args.e424_rank_sha256,
                "e424_owner_aggregate_sha256": PARENT_OWNER, "scope": relation, "bootstrap_draws": DRAWS,
                "ordinary_bootstrap_seed": ORDINARY_SEED, "twin_bootstrap_seed": TWIN_SEED,
                "arm_order": [{"arm": a, "seed": s} for a, s in AXES]}
    return write_new(args.output, encode(envelope))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("fit-dir", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    for option in ("grade-stage-sha256", "fit-sha256"):
        parser.add_argument("--" + option, required=True)
    for option in ("rank-dir", "e424-rank-dir", "e424-owner-aggregate", "dev-bundle", "projection"):
        parser.add_argument("--" + option, type=Path)
    for option in ("rank-sha256", "e424-rank-sha256", "e424-owner-aggregate-sha256",
                   "fit-job-id", "rank-job-id", "grade-job-id"):
        parser.add_argument("--" + option)
    try:
        print(run(parser.parse_args()))
    except Stop as error:
        raise SystemExit(str(error)) from None
    except (OSError, KeyError, TypeError, ValueError):
        raise SystemExit("e428-owner-custody-or-schema") from None


if __name__ == "__main__":
    main()
