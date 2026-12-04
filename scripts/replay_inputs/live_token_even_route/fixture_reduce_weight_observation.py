"""Test the native HotpotQA reducer and figure using invented safe receipts only."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from math import isclose
from pathlib import Path
from struct import unpack
from tempfile import TemporaryDirectory

from plot_weight_observation import render
from reduce_weight_observation import (
    AGES, ARMS, ENDPOINTS, FIDELITY, HEAD_EVENTS, HEAD_MEANS, NATIVE_GPU, OLD_PHASE_PINS,
    ROW_EVENTS, ROW_MEANS, SEEDS, SHARED, STUDY, both_order_ceiling, json_from_pin, reduce, two_of_three_ceiling,
)


def terminal_cell(p, stable_count, avail, strength, *, row=False):
    events, means = (ROW_EVENTS, ROW_MEANS) if row else (HEAD_EVENTS, HEAD_MEANS)
    counts = dict.fromkeys(events, 0)
    counts["stable"] = stable_count
    if row:
        note = {"stock_issued_norm": .79, "edited_issued_norm": .79, "total_residual_delta_norm": strength}
    else:
        note = {"stock_read_norm": .5, "edited_read_norm": .5, "read_delta_norm": strength}
        for role in ("earlier", "gold"):
            counts[f"{role}_source_available"] = p
            for lane in ("stock", "edited"):
                counts[f"{role}_{lane}_available"] = avail
                counts[f"{role}_{lane}_mixed"] = avail
            counts[f"{role}_restoration_group_absent"] = p - avail
            counts[f"{role}_restoration_zero_dose"] = avail
            note.update({f"{role}_stock_mass": .12, f"{role}_edited_mass": .12,
                         f"{role}_absolute_mass_shift": strength,
                         f"{role}_absolute_fixed_support_mass_shift": strength})
    return counts, dict.fromkeys(means, 0.) | {key: n / p for key, n in counts.items()} | note


def paired_rows(p, stable_p, avail, strength, *, row=False):
    stable_key = "all_heads_stable" if row else "stable"
    counts, means = terminal_cell(p, stable_p, avail, strength, row=row)
    full = {"questions": p // 2, "presentations": p, "questions_with_both_orders": p // 2,
            "counts": counts, "question_mean": means}
    c_counts, c_means = terminal_cell(stable_p, stable_p, avail, strength * .9, row=row)
    stable = {"questions": p // 2, "presentations": stable_p, "questions_with_both_orders": stable_p - p // 2,
              "counts": c_counts, "question_mean": c_means}
    return {"full": full, stable_key: stable}


def pool(first, second):
    result = {}
    for stratum, a in first.items():
        b = second[stratum]
        counts = {key: a["counts"][key] + b["counts"][key] for key in a["counts"]}
        mean = {key: (a["question_mean"][key] * a["questions"] + b["question_mean"][key] * b["questions"])
                    / (a["questions"] + b["questions"]) for key in a["question_mean"]}
        result[stratum] = {key: a[key] + b[key] for key in ("questions", "presentations", "questions_with_both_orders")}
        result[stratum].update(counts=counts, question_mean=mean)
    return result


def cohort_data(age, fit, linear):
    cohorts = {}
    for k, cohort in enumerate(("linked", "unlinked")):
        movement = 0. if linear else .003 + age * .0007 + .0004 * fit + .0005 * k
        lost = 0 if linear else age + 2 * fit + k + 1
        heads = {str(head): paired_rows(192, 192 - lost - (head if lost else 0),
                                       20 + 3 * head + k * 8 + fit * 2 + age * 4, movement)
                 for head in range(4)}
        rows = paired_rows(192, 192 - lost - (3 if lost else 0), 0, movement * 18, row=True)
        cohorts[cohort] = {"questions": 96, "presentations": 192, "heads": heads, "issued_write_and_residual": rows}
    a, b = cohorts["linked"], cohorts["unlinked"]
    cohorts["all"] = {"questions": 192, "presentations": 384,
                      "heads": {head: pool(a["heads"][head], b["heads"][head]) for head in a["heads"]},
                      "issued_write_and_residual": pool(a["issued_write_and_residual"], b["issued_write_and_residual"])}
    return cohorts


def checkpoint_pin(seed, arm, age):
    return sha256(f"invented-adapter-{seed}-{arm}-{age}".encode()).hexdigest()


def fake_receipt(seed, *, canary=False):
    arms = {}
    for arm in ARMS:
        arms[arm] = {}
        for age in (ENDPOINTS if canary else AGES):
            checkpoint = {"adapter_sha256": checkpoint_pin(seed, arm, age),
                          "independent_odd_reference": arm == "top4-silu" and age in ENDPOINTS}
            if not canary:
                checkpoint["cohorts"] = cohort_data(AGES.index(age), SEEDS.index(seed), arm == "top4-linear")
            arms[arm][age] = checkpoint
    receipt = SHARED | dict.fromkeys(FIDELITY, True) | {
        "phase": "fidelity_canary" if canary else "aggregate_observation", "seed": seed,
        "observed_presentations_per_arm_age": 2 if canary else 384, "prior_even_reference_sha256": OLD_PHASE_PINS[seed],
        "native_precision": {"torch": "2.8.0", "cuda": "12.8", "gpu": NATIVE_GPU,
                             "float32_matmul_precision": "highest", "matmul_allow_tf32": False},
        "job": str(99000 if canary else 99001 + SEEDS.index(seed)), "arms": arms,
    }
    if canary:
        receipt["canary_widths"] = [380, 780]
    return receipt


def reject(callback, reason):
    try:
        callback()
    except ValueError as error:
        assert reason in str(error), str(error)
    else:
        raise AssertionError("invalid observation was admitted")


def check_opportunity_ceiling():
    for caps in product(range(4), repeat=3):
        choices = [[bits for bits in range(8) if bits.bit_count() <= cap] for cap in caps]
        maximum = max(((a & b) | (a & c) | (b & c)).bit_count() for a, b, c in product(*choices))
        assert two_of_three_ceiling(caps, 3) == maximum
    # Three singleton observations in one head cannot cover both orders by themselves.
    cohort = {"questions": 3, "heads": {str(head): {"stable": {"counts": {}}} for head in range(4)}}
    cohort["heads"]["0"]["stable"]["counts"] = {"gold_edited_mixed": 3, "gold_stock_mixed": 3}
    assert both_order_ceiling(cohort) == 0
    cohort["heads"]["1"]["stable"]["counts"] = {"gold_edited_mixed": 2, "gold_stock_mixed": 2}
    assert both_order_ceiling(cohort) == 2


def main():
    check_opportunity_ceiling()
    canary = fake_receipt(SEEDS[0], canary=True)
    fits = {seed: fake_receipt(seed) for seed in SEEDS}
    pins = {seed: sha256(json.dumps(fits[seed], sort_keys=True).encode()).hexdigest() for seed in SEEDS}
    canary_pin = sha256(json.dumps(canary, sort_keys=True).encode()).hexdigest()
    good = reduce(canary, canary_pin, fits, pins)
    assert good["study"] == STUDY and good["linear_identity_exact"]
    measured = good["arms"]["top4-silu"]["64"]["linked"]
    assert measured["head_view_denominator"]["values_by_seed"] == [768] * 3
    metric = measured["stable_support_fraction"]
    assert metric["values_by_seed"] == [1 - (4 * (1 + 2 * k) + 6) / 768 for k in range(3)]
    assert metric["min"] < metric["mean"] < metric["max"]
    assert all(isclose(value, .0027 + k * .00036) for k, value in enumerate(
        measured["gold_abs_mass_shift_stable"]["values_by_seed"],
    ))
    assert good["arms"]["top4-linear"]["256"]["all"]["residual_l2_all"]["mean"] == 0
    ceiling = good["causal_opportunity_ceiling"]
    assert ceiling["age"] == 256 and ceiling["joint_upper_bound"] == sum(
        counts["two_of_three_cap"] for counts in ceiling["by_cohort"].values())
    broken = deepcopy(canary)
    broken["arms"]["top4-linear"]["64"]["adapter_sha256"] = "3" * 64
    reject(lambda: reduce(broken, canary_pin, fits, pins), "different checkpoints")
    broken = deepcopy(canary)
    broken["canary_widths"] = [400, 400]
    reject(lambda: reduce(broken, canary_pin, fits, pins), "two distinct")
    bad_fits = deepcopy(fits)
    bad_fits[SEEDS[0]]["prior_even_reference_sha256"] = "3" * 64
    reject(lambda: reduce(canary, canary_pin, bad_fits, pins), "fit lineage")
    bad_fits = deepcopy(fits)
    cohort = bad_fits[SEEDS[2]]["arms"]["top4-silu"]["192"]["cohorts"]["linked"]
    cohort["heads"].pop("3")
    reject(lambda: reduce(canary, canary_pin, bad_fits, pins), "native head roster")
    bad_fits = deepcopy(fits)
    cohort = bad_fits[SEEDS[0]]["arms"]["top4-linear"]["128"]["cohorts"]["linked"]
    cohort["issued_write_and_residual"]["full"]["question_mean"]["total_residual_delta_norm"] = .1
    reject(lambda: reduce(canary, canary_pin, bad_fits, pins), "identity altered")
    bad_fits = deepcopy(fits)
    cohort = bad_fits[SEEDS[1]]["arms"]["top4-silu"]["256"]["cohorts"]["unlinked"]
    cohort["heads"]["0"]["full"]["question_mean"]["stock_read_norm"] += .01
    reject(lambda: reduce(canary, canary_pin, bad_fits, pins), "cohort mean")
    with TemporaryDirectory(prefix="kam-weight-figure-fixture-") as tmp:
        stage = Path(tmp)
        source = stage / "canary.safe.json"
        payload = json.dumps(canary).encode()
        source.write_bytes(payload)
        assert json_from_pin(source, sha256(payload).hexdigest()) == canary
        reject(lambda: json_from_pin(source, "1" * 64), "SHA256")
        output = stage / "invented-only"
        render(good, output)
        png, pdf = output.with_suffix(".png").read_bytes(), output.with_suffix(".pdf").read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and unpack(">II", png[16:24]) == (2300, 1587)
        assert pdf.startswith(b"%PDF-") and b"/CreationDate" not in pdf
        repeat = stage / "invented-repeat"
        render(good, repeat)
        assert repeat.with_suffix(".png").read_bytes() == png
        assert repeat.with_suffix(".pdf").read_bytes() == pdf
    print("Synthetic native receipts, paired reductions, exact provenance failures and deterministic PNG/PDF passed.")


if __name__ == "__main__":
    main()
