"""Owner-only score/offset projection for archived HotpotQA neighborhood recurrence."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import shutil
import stat
from tempfile import mkdtemp

import numpy as np

import native_contract as native
import reduce_development_geometry as original
from roster_projection import roster


STUDY = "kam-hotpot-native-topology-profile-projection-v1"
NULL_CALIBRATION = "d6c2d25fea737ffd6cca11e252094cda2f18962e43e78652741e279b43deb4a9"
SPAN_SAFE = "2f563f6c34d0495e6d257c031623a6d16693fba2f8e2d97b8e0eb8c8ebf1dfb0"
SPAN_MASK = "44c4eab4833256ffc2bbb7ca54983e229cc9a24a80a40bad37c8376819ed04bd"
NULL_SAFE = "8d457a01fd2edf62f30727771a74f96d76977b6188a1b81ff6e6ff5654154092"
NULL_MASK = "5068d4847636f3c5b73e1ccc6b733039b75e24a988b11abd4054a7f9a7c19c98"
DEVELOPMENT_MANIFEST = "1fee77d70e87f5c810e74115af7196bddd9a1b44c0308357e8152f66f81b9e5c"
BASE_REDUCER = "cbbc06886045ba856c60996aa3b5301b296ebdfd1c230e2af025d84f195e0d38"
NULL_PROTOCOL = "6efd50094ebd9c75ecd7c320f5c388aae6e7d436974a1189e5c9b97957f1b00d"
NULL_STUDY = "kam-hotpot-forward-development-same-article-null-v1"
CALIBRATION_STUDY = "kam-hotpot-forward-development-same-article-null-calibration-v1"
SEEDS, ARMS, AGES, LAYERS, HEADS = original.SEEDS, original.ARMS, original.AGES, original.LAYERS, original.HEADS
COHORTS, EXPECTED = original.STRATA, {"linked": 68, "unlinked": 70}
PRIVATE, SAFE = "profiles.private.npz", "profile-projection.safe.json"

require = original.require


def fields(value, expected):
    return type(value) is dict and all(key in value and original.safe_equal(value[key], item) for key, item in expected.items())


def coverage(strata, selected):
    return {name: int(np.count_nonzero(selected & (strata == i))) for i, name in enumerate(COHORTS)}


def mask_indices(seq, width, minimum):
    require(type(seq) is list and all(type(i) is int and 0 <= i < width - 1 for i in seq)
            and seq == sorted(set(seq)) and (not seq or len(seq) >= minimum), "invalid represented span indices")
    return np.asarray(seq, dtype=np.int64)


def read_mask_replicas(first, second, file_stem, safe_pin, private_pin):
    for path in (first, second):
        original.owner_directory(path)
    safe, private = (f"{file_stem}.{extension}.json" for extension in ("safe", "private"))
    require(not first.samefile(second) and all(not (first / name).samefile(second / name) for name in (safe, private)),
            "two distinct archived mask producer replicas are required")
    safe_raw = original.signed(first / safe, safe_pin)
    private_raw = original.signed(first / private, private_pin, private=True)
    require(safe_raw == original.signed(second / safe, safe_pin)
            and private_raw == original.signed(second / private, private_pin, private=True),
            "independent archived mask replicas do not agree")
    return json.loads(safe_raw), json.loads(private_raw)


def match_masks(spans, nulls, widths, pairs, strata, *, minimum=original.MIN_TOKENS,
                expected=EXPECTED, original_counts=None):
    require(set(spans) == set(nulls) == {"study", "records"}
            and spans["study"] == original.SPAN_STUDY and nulls["study"] == NULL_STUDY
            and all(type(value["records"]) is list and len(value["records"]) == len(widths) for value in (spans, nulls)),
            "archive span or null mask roster differs")
    masks = []
    for i, (width, span, null) in enumerate(zip(widths, spans["records"], nulls["records"], strict=True)):
        identity = {"ordinal": i, "token_count": width}
        require(set(span) == {*identity, "token_sha256", "gold", "foil"} and set(null) == {*identity, "token_sha256", "null"}
                and fields(span, identity) and fields(null, identity) and original.HEX.fullmatch(span["token_sha256"])
                and span["token_sha256"] == null["token_sha256"], "two mask producers disagreed on position or token commitment")
        gold, foil, comparison = (mask_indices(seq, width, minimum) for seq in (span["gold"], span["foil"], null["null"]))
        occupied = np.concatenate((gold, foil, comparison))
        require(len(np.unique(occupied)) == len(occupied) and bool(len(gold)) == bool(len(foil))
                and (not len(comparison) or bool(len(gold))), "span groups overlap or drop a registered role")
        masks.append((gold, foil, comparison))
    lengths = np.asarray([[len(index) for index in item] for item in masks], dtype=np.int64)
    require(np.array_equal(lengths[pairs[:, 0]], lengths[pairs[:, 1]]), "role presence or token count disagrees across mirrors")
    admitted = lengths[pairs[:, 0], 2] > 0
    if original_counts is not None:
        require(coverage(strata, lengths[pairs[:, 0], 0] > 0) == original_counts,
                "the original span-admitted cohort counts differ")
    require(coverage(strata, admitted) == expected, "the archived same-article family roster differs")
    return [(masks[i][0], masks[i][2]) for i in range(len(widths))], admitted


def verify_mask_lineage(span_safe, null_safe, widths, pairs, strata, span_tape, null_tape):
    common = {"questions": len(pairs), "presentations": len(widths), "reused_development_only": True,
              "held_input_opened": False, "model_scored": False}
    require(fields(span_safe, {**common, "study": original.SPAN_STUDY, "protocol_sha256": original.PROTOCOL_SHA256,
                                "mask_sha256": SPAN_MASK, "exact_all_archived_prompt_words": True,
                                "admitted_mirror_span_payloads_exact": True})
            and fields(null_safe, {**common, "study": NULL_STUDY, "protocol_sha256": NULL_PROTOCOL,
                                   "null_mask_sha256": NULL_MASK, "span_safe_sha256": SPAN_SAFE, "span_mask_sha256": SPAN_MASK,
                                   "original_replicas_and_gold_foil_words_exact": True, "admitted_null_mirror_payloads_exact": True})
            and span_safe["source_sha256"] == null_safe["source_sha256"]
            and span_safe["source_sha256"]["inputs"] == original.FROZEN.inputs,
            "mask producer receipts no longer bind the original source and exact mirror words")
    counts = {cohort: span_safe["by_cohort"][cohort]["accepted_both_orders"] for cohort in COHORTS}
    null_counts = {cohort: null_safe["by_cohort"][cohort]["matched_null"] for cohort in COHORTS}
    require(counts == {"linked": 95, "unlinked": 93} and null_counts == EXPECTED,
            "the independent mask receipts differ from the archived admitted inventory")
    return match_masks(span_tape, null_tape, widths, pairs, strata, original_counts=counts)


def tape_fields(path, stamp):
    # Hash the entire compressed container as opaque bytes, then deserialize only the legal score and offset members.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "a native score container lost owner custody")
        require(original.HEX.fullmatch(stamp) and file_digest(handle, "sha256").hexdigest() == stamp,
                "native score container SHA-256 differs")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as members:
            require(Counter(members.files) == Counter(("offsets", "scores", "top", "logits")),
                    "native score container directory differs")
            return members["offsets"], members["scores"]


def validate_score_fields(offsets, scores, widths):
    expected = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    require(offsets.dtype == np.int32 and offsets.shape == expected.shape and np.array_equal(offsets, expected)
            and scores.dtype == np.float32 and scores.shape == (expected[-1], len(LAYERS), HEADS)
            and np.isfinite(scores).all(), "preselection score words or legal packed offsets differ")


def auc_vector(score, gold, null):
    require(gold.size > 0 and null.size > 0, "a selected mirror lacks the gold or same-article null score group")
    flat = score.reshape(len(score), -1)
    numerator, denominator = [], []
    for observed, control in zip(flat[gold].T, flat[null].T, strict=True):
        wins, ties, total = original.pair_rank(observed, control)
        numerator.append(2 * wins + ties)
        denominator.append(2 * total)
    require(len(set(denominator)) == 1, "a coordinate lost the common represented mask count")
    return np.asarray(numerator, dtype=np.float64) / denominator[0]


def project(offsets, scores, widths, selected_pairs, masks):
    validate_score_fields(offsets, scores, widths)
    presentations = selected_pairs.ravel()
    entries = [auc_vector(scores[offsets[i]:offsets[i+1]], *masks[i]) for i in presentations]
    return np.stack(entries).reshape(len(selected_pairs), 2 * len(LAYERS) * HEADS)


def claim_calibration(value):
    expected = {"study": CALIBRATION_STUDY, "protocol_sha256": NULL_PROTOCOL, "inputs_sha256": original.FROZEN.inputs,
                "source_manifest_sha256": DEVELOPMENT_MANIFEST, "archive_sha256": original.ARCHIVE_SHA256,
                "span_safe_sha256": SPAN_SAFE, "span_mask_sha256": SPAN_MASK, "null_safe_sha256": NULL_SAFE,
                "null_mask_sha256": NULL_MASK, "native_canary_sha256": original.CANARY_SHA256,
                "ages": list(AGES), "arms": list(ARMS), "layer_indices": list(LAYERS), "head_count": HEADS,
                "null_admitted_families": sum(EXPECTED.values()), "registered_families": 192,
                "original_span_admitted_families": 188, "independent_null_replicas_exact": True,
                "original_archive_margin_words_exact": True, "original_native_top_four_exact": True,
                "new_inference_run": False, "held_input_opened": False, "case_records_exported": False}
    require(fields(value, expected) and set(value["fits"]) == set(map(str, SEEDS)),
            "published null-calibration authority differs from the frozen native score roster")
    return value["fits"]


def read_report(root, stamp, job, seed, authority, widths, precision):
    location = root / f"forward-geometry-dev-{seed}"
    original.owner_directory(location)
    receipt = json.loads(original.signed(location / "receipt.safe.json", stamp, private=True))
    expected = {"study": original.WORKER, "job": job, "seed": seed, "matched_arms": list(ARMS), "ages": list(AGES),
                "layers": list(LAYERS), "head_count": HEADS, "questions": len(widths) // 2,
                "presentations": len(widths), "widths": [min(widths), max(widths)], "source_archive_sha256": original.ARCHIVE_SHA256,
                "inputs_sha256": original.FROZEN.inputs, "input_manifest_sha256": original.FROZEN.input_manifest,
                "canary_sha256": original.CANARY_SHA256, "source_manifest_sha256": DEVELOPMENT_MANIFEST,
                "development_protocol_sha256": original.PROTOCOL_SHA256, "native_precision": precision,
                "checkpoint_state_words_exact": True, "archive_margin_words_exact": True,
                "every_checkpoint_width_extremes_raw_option_words_exact": True, "held_input_opened": False,
                "owner_span_masks_opened": False, "raw_score_rows_exported": False}
    require(set(receipt) == {*expected, "tapes"} and fields(receipt, expected)
            and original.JOB.fullmatch(job) and set(receipt["tapes"]) == set(ARMS),
            "original score worker or exact canary commitments differ")
    paths = {}
    for arm in ARMS:
        rows = receipt["tapes"][arm]
        require(set(rows) == set(map(str, AGES)), "a fixed checkpoint age is missing")
        for age in AGES:
            row = rows[str(age)]
            expected_adapter = authority["fits"][str(seed)][arm]["checkpoints"][str(age)]
            require(set(row) == {"adapter_sha256", "tape_sha256"} and row["adapter_sha256"] == expected_adapter
                    and original.HEX.fullmatch(row["tape_sha256"]), "a sealed archive tape or checkpoint hash differs")
            paths[arm, age] = (location / f"{arm}-{age}.private.npz", row["tape_sha256"])
    return paths


def verify_calibration(profiles, strata, calibration):
    scopes = {"all": np.ones(len(strata), dtype=bool), **{name: strata == i for i, name in enumerate(COHORTS)}}
    errors = []
    for s, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            for t, age in enumerate(AGES):
                for name, keep in scopes.items():
                    old = calibration["statistics"][name]["trajectories"][str(seed)][arm][str(age)]["direct_gold_vs_null_auc"]
                    actual = float(profiles[s, a, t, keep].mean())
                    require(type(old) is float and math.isfinite(old) and math.isclose(actual, old, rel_tol=0., abs_tol=8e-15),
                            "score-only projected comparison fails the old score-rank calibration")
                    errors.append(abs(actual - old))
    return max(errors)


def projection_shape(families):
    return len(SEEDS), len(ARMS), len(AGES), families, 2 * len(LAYERS) * HEADS


def profile_axes():
    return {"seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES),
            "coordinate_order": "mirror_option_slot_then_layer_then_head",
            "mirror_option_slots": [0, 1], "layer_indices": list(LAYERS), "head_count": HEADS,
            "stratum_codes": {str(i): label for i, label in enumerate(COHORTS)}}


def validate_profiles(profiles, strata, expected=EXPECTED):
    families = sum(expected.values())
    require(profiles.dtype == np.float64 and profiles.shape == projection_shape(families)
            and np.isfinite(profiles).all() and ((0. <= profiles) & (profiles <= 1.)).all()
            and strata.dtype == np.uint8 and strata.shape == (families,)
            and (strata < len(COHORTS)).all() and coverage(strata, np.ones(families, dtype=bool)) == expected,
            "projected profiles have wrong axes, cohort inventory or probability domain")


def projection_receipt(lineage, pin, expected):
    return {"study": STUDY, **lineage, **profile_axes(), "profiles_private_sha256": pin,
            "families": sum(expected.values()), "families_by_stratum": expected, "archived_state_count": len(SEEDS) * len(ARMS) * len(AGES),
            "scope": "reused_archived_hotpot_development_same_article_null",
            "archive_outcomes_opened": False, "archive_logit_or_top_members_deserialized": False,
            "input_token_words_deserialized": False,
            "raw_score_prompt_or_family_rows_exported": False, "new_model_inference_run": False, "held_input_opened": False}


def save_projection(destination, lineage, profiles, strata, *, expected=EXPECTED):
    original.owner_directory(destination.parent)
    validate_profiles(profiles, strata, expected)
    require(not os.path.lexists(destination), "owner-only projection destination already exists")
    pending = Path(mkdtemp(prefix=".hotpot-score-profiles-", dir=destination.parent))
    try:
        file = pending / PRIVATE
        fd = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, profiles=profiles, strata=strata)
        with file.open("rb") as stream:
            pin = file_digest(stream, "sha256").hexdigest()
        native.write_once(pending / SAFE, projection_receipt(lineage, pin, expected))
        require(not os.path.lexists(destination), "owner-only projection destination already exists")
        os.rename(pending, destination)
    finally:
        if pending.exists():
            shutil.rmtree(pending)
    with (destination / SAFE).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_projection(directory, manifest_pin, *, expected=EXPECTED):
    """Load only the derived authorized profiles and stratum codes from a sealed owner projection."""
    original.owner_directory(directory)
    receipt = json.loads(original.signed(directory / SAFE, manifest_pin, private=True))
    metadata = projection_receipt({}, receipt["profiles_private_sha256"], expected)
    require(fields(receipt, metadata), "projected profile manifest study, custody safeguards or axes differ")
    pin = receipt["profiles_private_sha256"]
    fd = os.open(directory / PRIVATE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "derived topology profiles lost owner custody")
        require(original.HEX.fullmatch(pin) and file_digest(file, "sha256").hexdigest() == pin,
                "derived topology profiles do not match the sealed manifest")
        file.seek(0)
        with np.load(file, allow_pickle=False) as arrays:
            require(Counter(arrays.files) == Counter(("profiles", "strata")), "unexpected projected profile data")
            profiles, strata = arrays["profiles"], arrays["strata"]
    validate_profiles(profiles, strata, expected)
    return profiles, strata


def run(args):
    original.owner_directory(args.native_root)
    original.signed(Path(original.__file__), BASE_REDUCER)
    original.signed(args.prospect, args.prospect_sha256)
    original.signed(args.native_root / "SOURCE.sha256", DEVELOPMENT_MANIFEST)
    calibration = json.loads(original.signed(args.null_calibration, NULL_CALIBRATION))
    fit_seals = claim_calibration(calibration)
    canary = json.loads(original.signed(args.native_canary, original.CANARY_SHA256))
    require(fields(canary, {"job": original.CANARY_JOB, "inputs_sha256": original.FROZEN.inputs,
                             "raw_option_words_exact_off_on": True, "native_precision": native.REFERENCE_PRECISION}),
            "the original native input-width and exact-word canary differs")
    pairs, strata, widths = roster(original.signed(args.inputs, original.FROZEN.inputs))
    require(canary["canary_width_extremes"] == [min(widths), max(widths)], "the owner roster does not match the native canary widths")
    span_safe, span_tape = read_mask_replicas(args.span_dir, args.span_replay, "development-spans", SPAN_SAFE, SPAN_MASK)
    null_safe, null_tape = read_mask_replicas(args.null_dir, args.null_replay, "development-null", NULL_SAFE, NULL_MASK)
    masks, selected = verify_mask_lineage(span_safe, null_safe, widths, pairs, strata, span_tape, null_tape)
    kept_pairs, kept_strata = pairs[selected], strata[selected]
    authority = native.fit_authority(args.fit_authority)
    jobs = [fit["job"] for fit in fit_seals.values()]
    require(len(set(jobs)) == len(SEEDS) and original.CANARY_JOB not in jobs,
            "the three native worker receipts must name distinct jobs")
    paths = {seed: read_report(args.native_root, fit_seals[str(seed)]["sha256"], fit_seals[str(seed)]["job"],
                               seed, authority, widths, canary["native_precision"]) for seed in SEEDS}
    require(len({pin for fitting in paths.values() for path, pin in fitting.values()}) == len(SEEDS) * len(ARMS) * len(AGES),
            "archived native state tape commitments are not distinct")
    profiles = np.empty(projection_shape(len(kept_pairs)), dtype=np.float64)
    for s, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            for t, age in enumerate(AGES):
                offset, score = tape_fields(*paths[seed][arm, age])
                profiles[s, a, t] = project(offset, score, widths, kept_pairs, masks)
                del offset, score
    max_error = verify_calibration(profiles, kept_strata, calibration)
    lineage = {"prospect_sha256": args.prospect_sha256, "native_source_manifest_sha256": DEVELOPMENT_MANIFEST,
               "independent_fit_authority_sha256": native.FIT_AUTHORITY_SHA256,
               "original_inputs_sha256": original.FROZEN.inputs, "original_native_canary_sha256": original.CANARY_SHA256,
               "original_archive_receipt_link_sha256": original.ARCHIVE_SHA256,
               "span_receipt_sha256": SPAN_SAFE, "span_mask_sha256": SPAN_MASK,
               "null_span_receipt_sha256": NULL_SAFE, "null_span_mask_sha256": NULL_MASK,
               "null_calibration_sha256": NULL_CALIBRATION, "archived_fit_receipts": fit_seals,
               "native_tape_sha256": {str(seed): {arm: {str(age): paths[seed][arm, age][1] for age in AGES} for arm in ARMS}
                                      for seed in SEEDS},
               "archived_arm_age_fit_cohort_rank_aggregates_reproduced": True,
               "maximum_absolute_prior_auc_aggregate_error": max_error}
    return save_projection(args.out, lineage, profiles, kept_strata)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("native-root", "inputs", "native-canary", "span-dir", "span-replay", "null-dir", "null-replay",
                 "null-calibration", "fit-authority", "prospect", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prospect-sha256", required=True)
    args = parser.parse_args()
    try:
        print(run(args), SAFE)
    except original.VerificationError as error:
        parser.exit(1, f"Owner score projection stopped: {error}\n")
    except Exception as error:
        parser.exit(1, f"Owner score projection stopped ({type(error).__name__}).\n")


if __name__ == "__main__":
    main()
