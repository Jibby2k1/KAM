"""Generated cross-fit opportunity cases and fail-closed receipt tests."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from reduce_joint_opportunity import (
    AGE, COHORTS, PRIOR_STUDY, REQUIRED, SEEDS, SHARED, STRATA, encode, expected_common, open_document,
    read_roster, reduce, sha, two_of_three_ceiling,
)


def fake_prior():
    per_fit = {"linked": [9, 60, 16], "unlinked": [7, 54, 23]}
    by_cohort = {cohort: {"both_order_caps_in_seed_order": per_fit[cohort],
                          "two_of_three_cap": two_of_three_ceiling(per_fit[cohort], COHORTS[cohort])}
                 for cohort in STRATA}
    return {"study": PRIOR_STUDY, "source_questions": COHORTS, "seeds": list(SEEDS),
            "protocol_sha256": SHARED["protocol_sha256"], "source_tag_sha256": SHARED["source_tag_sha256"],
            "source_mask_sha256": SHARED["source_mask_sha256"], "canary": {"job": "1000"},
            "fits": {str(seed): {"sha256": sha(str(seed).encode()), "job": str(1001 + index)}
                     for index, seed in enumerate(SEEDS)},
            "native_precision": {"torch": "generated", "cuda": "generated", "gpu": "generated",
                                 "float32_matmul_precision": "highest", "matmul_allow_tf32": False},
            "causal_opportunity_ceiling": {
                "rule": "stable mixed-gold support, both orders, at least two fixed fits",
                "age": AGE, "gain_or_dose_checked": False, "by_cohort": by_cohort,
                "joint_upper_bound": 55, "required_families": REQUIRED, "closed_by_upper_bound": False,
            }}


def simulated_records(index, total):
    output = []
    for family in range(COHORTS["all"]):
        cohort = STRATA[family % 2]
        within = family // 2
        overlap = 8 if cohort == "linked" else 6
        if index == 0:
            qualifies = within <= overlap
        elif index == 1:
            n = 24 if cohort == "linked" else total - 24
            qualifies = within < n
        else:
            qualifies = overlap <= within < 24
        flags = [qualifies, qualifies]
        if within == 95 - index:
            flags[index % 2] = True  # unique single-mirror opportunities must not count at family level
        output.append({"group": family, "cohort": cohort, "ordinals": [family, family + COHORTS["all"]],
                       "eligible": flags})
    return output


def bind(prior, seed, job, records, roster_pin=None):
    roster, counts = read_roster(records)
    common = expected_common(prior, seed, job, roster_pin or sha(encode(roster)))
    private = common | {"phase": "admission_bits", "records": records}
    private_pin = sha(encode(private) + b"\n")
    public = common | {"phase": "aggregate_opportunity", "cohorts": counts, "private_tape_sha256": private_pin}
    return private, private_pin, public, sha(encode(public) + b"\n"), job


def inputs(total):
    prior = fake_prior()
    fit_inputs = {seed: bind(prior, seed, str(2001 + i), simulated_records(i, total)) for i, seed in enumerate(SEEDS)}
    roster_pin = fit_inputs[SEEDS[0]][0]["family_roster_sha256"]
    canary = expected_common(prior, SEEDS[0], "2000", roster_pin) | {
        "phase": "fidelity_canary", "tested_presentations": 2, "distinct_widths_checked": True,
    }
    return prior, canary, sha(encode(canary) + b"\n"), "2000", fit_inputs


def reject(action, reason):
    try:
        action()
    except ValueError as error:
        assert reason in str(error), error
    else:
        raise AssertionError(f"expected a rejection for {reason}")


def check_counting():
    near = reduce(*inputs(47))
    passed = reduce(*inputs(48))
    assert near["decision"] == "close_site_below_48"
    assert passed["decision"] == "advance_to_disjoint_control_matching_and_power_only"
    assert passed["cohorts"]["all"] == {"questions": 192, "presentations": 384, "eligible_exactly_two_fits": 46,
                                       "eligible_at_least_two_fits": 48, "eligible_all_three_fits": 2,
                                       "structural_cap": 55}
    assert passed["cohorts"]["linked"]["eligible_at_least_two_fits"] == 24
    assert passed["cohorts"]["unlinked"]["eligible_at_least_two_fits"] == 24
    for fit in passed["fits"].values():
        all_cohorts = fit["cohorts"]["all"]
        assert all_cohorts["eligible_presentations"] == 2 * all_cohorts["eligible_both_mirrors"] + 2
    serialized = encode(passed)
    assert all(x not in serialized for x in (b'"records"', b'"ordinals"', b'"eligible"'))


def check_rejections():
    prior, canary, canary_pin, job, fits = inputs(48)
    prior["causal_opportunity_ceiling"]["by_cohort"]["linked"]["two_of_three_cap"] += 1
    reject(lambda: reduce(prior, canary, canary_pin, job, fits), "inconsistent with its structural per-fit bounds")

    prior, canary, canary_pin, job, fits = inputs(48)
    fits[SEEDS[1]][2]["cohorts"]["all"]["eligible_presentations"] += 1
    reject(lambda: reduce(prior, canary, canary_pin, job, fits), "commitment differs")

    prior, canary, canary_pin, job, fits = inputs(48)
    records = deepcopy(fits[SEEDS[1]][0]["records"])
    records[0]["ordinals"][1], records[1]["ordinals"][1] = records[1]["ordinals"][1], records[0]["ordinals"][1]
    fits[SEEDS[1]] = bind(prior, SEEDS[1], "2002", records, canary["family_roster_sha256"])
    reject(lambda: reduce(prior, canary, canary_pin, job, fits), "common frozen canary roster")

    prior, canary, canary_pin, job, fits = inputs(48)
    records = deepcopy(fits[SEEDS[0]][0]["records"])
    records[0]["ordinals"][1] = records[1]["ordinals"][1]
    reject(lambda: read_roster(records), "invalid unique paired ordinal")
    records = deepcopy(fits[SEEDS[0]][0]["records"])
    records[0]["eligible"][0] = 1
    reject(lambda: read_roster(records), "invalid unique paired ordinal")

    prior, canary, canary_pin, job, fits = inputs(48)
    records = deepcopy(fits[SEEDS[0]][0]["records"])
    records[2 * 12]["eligible"] = [True, True]
    fits[SEEDS[0]] = bind(prior, SEEDS[0], "2001", records)
    reject(lambda: reduce(prior, canary, canary_pin, job, fits), "exceed the authenticated structural cap")

    prior, canary, canary_pin, job, fits = inputs(48)
    fits[SEEDS[1]][0]["adapter_sha256"] = fits[SEEDS[0]][0]["adapter_sha256"]
    reject(lambda: reduce(prior, canary, canary_pin, job, fits), "checkpoint or fidelity commitment differs")

    prior, canary, canary_pin, job, fits = inputs(48)
    reject(lambda: reduce(prior, canary, canary_pin, "2004", fits), "scheduler receipt")


def check_custody():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic.private.json"
        payload = encode({"invented": True}) + b"\n"
        path.write_bytes(payload)
        path.chmod(0o600)
        stamp = sha(payload)
        assert open_document(path, stamp, private=True) == {"invented": True}
        reject(lambda: open_document(path, "0" * 64, private=True), "independent SHA-256")
        path.chmod(0o644)
        reject(lambda: open_document(path, stamp, private=True), "owner-only")


if __name__ == "__main__":
    check_counting()
    check_rejections()
    check_custody()
    print("Generated joint-opportunity thresholds, commitments, paired rosters and custody passed")
