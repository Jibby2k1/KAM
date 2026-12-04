"""Count joint HotpotQA edit feasibility from authenticated owner-only bit tapes."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from reduce_weight_observation import (
    COHORTS, HEX, OLD_PHASE_PINS, SEEDS, SHARED, STUDY as PRIOR_STUDY, require, two_of_three_ceiling,
)


WORKER = "kam-hotpot-joint-opportunity-v1"
STUDY = "kam-hotpot-joint-opportunity-pooled-v1"
PROTOCOL_SHA256 = "b77f8f24ea0847debb9ce61882ed12d4b0f40aafb6fa4139b345b66e0867c56e"
POOLED_SHA256 = "29dd7a84e2724aa4c473ba95feaa9ce3e27f60a98acc1c9de070ac42fb20b34e"
INPUTS_SHA256 = "d7b460f45738466571157862bad1d29703f212142eaf3250bf37d0457bb92180"
ARM, AGE, REQUIRED = "top4-silu", 256, 48
STRATA = ("linked", "unlinked")
JOB = re.compile(r"[1-9][0-9]*\Z")

# Update-256 SiLU files registered by the archived training authority.
ADAPTERS = dict(zip(SEEDS, (
    "bf254dc6381d1903c6865af3e675ee1c0a77cdfe2a27f95ebc9cd915d6558265",
    "5193704e1f71f3ca56b6dbdd27ff9a48abd25dbfc431364e105120ec8b23d229",
    "4238510cc3d0371b82a4951bf6c36eb84b2b82d6821d884010d4562268f066d5",
), strict=True))
SOURCE_PINS = {**{key: SHARED[key] for key in ("source_archive_sha256", "input_manifest_sha256",
                                               "source_tag_sha256", "source_mask_sha256")},
               "inputs_sha256": INPUTS_SHA256}
FIDELITY = {
    "stock_and_odd_replay_words_exact": True, "native_local_read_and_residual_anchors_exact": True,
    "stable_odd_moving_stock_head_words_exact": True, "unchanged_head_and_earlier_row_words_exact": True,
    "candidate_forwarded_downstream": False, "new_answer_effects_scored": False, "raw_answer_outputs_exported": False,
}
SCOPE = {"protocol_sha256": PROTOCOL_SHA256, "arm": ARM, "age": AGE, "layer": SHARED["layer"],
         "observed_site": "final_query", "source_questions": COHORTS["all"],
         "source_presentations": 2 * COHORTS["all"]}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(value):
    return sha256(value).hexdigest()


def pin(value):
    return type(value) is str and bool(HEX.fullmatch(value))


def valid_job(value):
    return type(value) is str and bool(JOB.fullmatch(value))


def open_document(path, stamp, *, private=False):
    require(pin(stamp), "a SHA-256 commitment is missing or malformed")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        meta = os.fstat(handle.fileno())
        require(stat.S_ISREG(meta.st_mode), "a receipt must be an ordinary file")
        if private:
            require(meta.st_uid == os.geteuid() and not stat.S_IMODE(meta.st_mode) & 0o077,
                    "a private tape must be owner-owned and owner-only")
        payload = handle.read()
    require(sha(payload) == stamp, "receipt bytes differ from the independent SHA-256 commitment")
    return json.loads(payload)


def caps_from_prior(prior):
    fixed = {"study": PRIOR_STUDY, "source_questions": COHORTS, "seeds": list(SEEDS),
             **{key: SHARED[key] for key in ("protocol_sha256", "source_tag_sha256", "source_mask_sha256")}}
    require(all(encode(prior.get(key)) == encode(value) for key, value in fixed.items()),
            "the prior descriptive receipt differs from the registered cohort or source")
    require(set(prior["fits"]) == set(map(str, SEEDS))
            and all(set(fit) == {"sha256", "job"} and pin(fit["sha256"]) and valid_job(fit["job"])
                    for fit in prior["fits"].values()), "the prior receipt lacks exact per-fit references")
    precision = prior["native_precision"]
    require(set(precision) == {"torch", "cuda", "gpu", "float32_matmul_precision", "matmul_allow_tf32"},
            "prior precision receipt has changed shape")
    ceiling = prior["causal_opportunity_ceiling"]
    by_stratum = ceiling["by_cohort"]
    require(set(by_stratum) == set(STRATA), "prior structural bounds are missing a stratum")
    caps = {}
    for stratum in STRATA:
        values = by_stratum[stratum]["both_order_caps_in_seed_order"]
        require(type(values) is list and len(values) == len(SEEDS)
                and all(type(value) is int and 0 <= value <= COHORTS[stratum] for value in values),
                "invalid structural per-fit bound")
        caps[stratum] = two_of_three_ceiling(values, COHORTS[stratum])
        require(encode(by_stratum[stratum]) == encode({"both_order_caps_in_seed_order": values,
                                                       "two_of_three_cap": caps[stratum]}),
                "prior joint bound is inconsistent with its structural per-fit bounds")
    caps["all"] = sum(caps.values())
    require(encode(ceiling) == encode({"age": AGE, "by_cohort": by_stratum, "gain_or_dose_checked": False,
                                       "required_families": REQUIRED, "joint_upper_bound": caps["all"],
                                       "closed_by_upper_bound": caps["all"] < REQUIRED,
                                       "rule": "stable mixed-gold support, both orders, at least two fixed fits"}),
            "prior total structural bound or decision changed")
    require(caps["all"] >= REQUIRED, "the prior structural bound already closed this site")
    return caps, {stratum: by_stratum[stratum]["both_order_caps_in_seed_order"] for stratum in STRATA}


def expected_common(prior, seed, job, roster_sha256):
    require(valid_job(job) and pin(roster_sha256), "invalid native job or family roster commitment")
    return SCOPE | SOURCE_PINS | FIDELITY | {
        "study": WORKER, "seed": seed, "native_job": job, "family_roster_sha256": roster_sha256,
        "prior_even_reference_sha256": OLD_PHASE_PINS[seed], "adapter_sha256": ADAPTERS[seed],
        "weight_reference_sha256": prior["fits"][str(seed)]["sha256"], "native_precision": prior["native_precision"],
    }


def require_record(document, common, phase_fields):
    require(set(document) == set(common) | set(phase_fields)
            and all(encode(document[key]) == encode(value) for key, value in (common | phase_fields).items()),
            "native phase, scheduler receipt, fixed source, checkpoint or fidelity commitment differs")


def read_roster(records):
    require(type(records) is list and len(records) == COHORTS["all"], "private tape has the wrong family denominator")
    roster, ordinals, cohorts = [], set(), Counter()
    counts = {cohort: {"questions": 0, "presentations": 0, "eligible_presentations": 0, "eligible_both_mirrors": 0}
              for cohort in COHORTS}
    previous_first = -1
    for index, row in enumerate(records):
        require(type(row) is dict and set(row) == {"group", "cohort", "ordinals", "eligible"},
                "unexpected private tape fields")
        c, positions, flags = row["cohort"], row["ordinals"], row["eligible"]
        require(type(row["group"]) is int and row["group"] == index and c in STRATA
                and type(positions) is list and len(positions) == 2 and all(type(pos) is int for pos in positions)
                and previous_first < positions[0] < positions[1] < 2 * COHORTS["all"]
                and not ordinals.intersection(positions) and type(flags) is list and len(flags) == 2
                and all(type(flag) is bool for flag in flags), "invalid unique paired ordinal, stratum or opportunity bits")
        previous_first = positions[0]
        ordinals.update(positions)
        cohorts[c] += 1
        roster.append({key: row[key] for key in ("group", "cohort", "ordinals")})
        for scope in ("all", c):
            counts[scope]["questions"] += 1
            counts[scope]["presentations"] += 2
            counts[scope]["eligible_presentations"] += sum(flags)
            counts[scope]["eligible_both_mirrors"] += all(flags)
    require(ordinals == set(range(2 * COHORTS["all"])) and dict(cohorts) == {s: COHORTS[s] for s in STRATA},
            "private tape must cover the complete frozen 192-family, 384-presentation panel")
    return roster, counts


def reduce(prior, canary, canary_pin, canary_job, fit_inputs):
    caps, fit_caps = caps_from_prior(prior)
    require(set(fit_inputs) == set(SEEDS) and pin(canary_pin), "three independently sealed fits and one canary are required")
    roster_pin = canary["family_roster_sha256"]
    require_record(canary, expected_common(prior, SEEDS[0], canary_job, roster_pin),
                   {"phase": "fidelity_canary", "tested_presentations": 2, "distinct_widths_checked": True})
    jobs = {canary_job}
    old_jobs = {fit["job"] for fit in prior["fits"].values()} | {prior["canary"]["job"]}
    require(canary_job not in old_jobs, "the new fidelity canary must have its own scheduler receipt")
    common_roster, all_bits, fits = None, [], {}
    for seed_index, seed in enumerate(SEEDS):
        private, private_pin, public, public_pin, job = fit_inputs[seed]
        require(job not in jobs | old_jobs and pin(private_pin) and pin(public_pin),
                "each full fit requires a separate native scheduler receipt and two commitments")
        jobs.add(job)
        common = expected_common(prior, seed, job, roster_pin)
        require_record(private, common, {"phase": "admission_bits", "records": private["records"]})
        roster, counts = read_roster(private["records"])
        require(sha(encode(roster)) == roster_pin and (common_roster is None or roster == common_roster),
                "private fit roster differs from the common frozen canary roster")
        common_roster = roster
        require_record(public, common, {"phase": "aggregate_opportunity", "private_tape_sha256": private_pin,
                                       "cohorts": counts})
        by_fit = {cohort: fit_caps[cohort][seed_index] for cohort in STRATA}
        by_fit["all"] = sum(by_fit.values())
        require(all(counts[cohort]["eligible_both_mirrors"] <= by_fit[cohort] for cohort in COHORTS),
                "fit-level both-order opportunities exceed the authenticated structural cap")
        fits[str(seed)] = {"job": job, "private_sha256": private_pin, "safe_sha256": public_pin,
                           **{key: common[key] for key in ("adapter_sha256", "weight_reference_sha256",
                                                           "prior_even_reference_sha256")},
                           "cohorts": {cohort: counts[cohort] | {"both_order_structural_cap": by_fit[cohort]}
                                       for cohort in COHORTS}}
        all_bits.append([all(row["eligible"]) for row in private["records"]])

    membership = {cohort: Counter() for cohort in COHORTS}
    for family, flags in zip(common_roster, zip(*all_bits, strict=True), strict=True):
        n_fits = sum(flags)
        membership[family["cohort"]][n_fits] += 1
        membership["all"][n_fits] += 1
    cohorts = {}
    for cohort, n_families in COHORTS.items():
        exactly_two, all_three = (membership[cohort][i] for i in (2, 3))
        jointly_eligible = exactly_two + all_three
        require(jointly_eligible <= caps[cohort], "joint opportunity exceeds the authenticated stratum ceiling")
        cohorts[cohort] = {"questions": n_families, "presentations": 2 * n_families,
                           "eligible_exactly_two_fits": exactly_two, "eligible_at_least_two_fits": jointly_eligible,
                           "eligible_all_three_fits": all_three, "structural_cap": caps[cohort]}
    decision = ("advance_to_disjoint_control_matching_and_power_only"
                if cohorts["all"]["eligible_at_least_two_fits"] >= REQUIRED else "close_site_below_48")
    return SCOPE | SOURCE_PINS | FIDELITY | {
        "study": STUDY, "prior_pooled_sha256": POOLED_SHA256, "family_roster_sha256": roster_pin,
        "native_precision": prior["native_precision"], "required_families": REQUIRED, "decision": decision,
        "cohorts": cohorts, "fits": fits, "canary": {"seed": SEEDS[0], "job": canary_job, "sha256": canary_pin},
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pooled", nargs=2, metavar=("FILE", "SHA"), required=True)
    parser.add_argument("--canary", nargs=3, metavar=("FILE", "SHA", "JOB"), required=True)
    parser.add_argument("--fit", nargs=6, metavar=("SEED", "PRIVATE", "PRIVATE_SHA", "SAFE", "SAFE_SHA", "JOB"),
                        action="append", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    pooled_path, pooled_pin = args.pooled
    require(pooled_pin == POOLED_SHA256, "the structural ceiling receipt must match the published commitment")
    prior = open_document(pooled_path, pooled_pin)
    canary_path, canary_pin, canary_job = args.canary
    canary = open_document(canary_path, canary_pin)
    fit_inputs = {}
    for label, private, private_pin, public, public_pin, job in args.fit:
        seed = int(label)
        require(seed in SEEDS and seed not in fit_inputs, "duplicate or unexpected fixed seed")
        fit_inputs[seed] = (open_document(private, private_pin, private=True), private_pin,
                            open_document(public, public_pin), public_pin, job)
    payload = reduce(prior, canary, canary_pin, canary_job, fit_inputs)
    with NamedTemporaryFile(dir=args.out.parent) as temporary:
        temporary.write(encode(payload) + b"\n")
        temporary.flush()
        os.link(temporary.name, args.out)


if __name__ == "__main__":
    main()
