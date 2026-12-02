"""Independently replay the E290 generated development decision and clocks."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, quantiles


HERE = Path(__file__).resolve().parent
STUDY = "kam-e290-joint-causal-prefix-ridge-four-arm-v1"
LOCK = "7886f3f504c164f951dde38d16bcea738d31859a7c312514196519792fefcdef"
SEEDS = (290031, 290047, 290059, 290063, 290087)
ARMS = ("T1-static", "T1-adaptive", "K1-static", "K4-adaptive")
AGES = (0, 96, 384, 768, 1152, 1536)
WINDOW = {"first": 1, "early": 12, "late": 12, "full": 24}
CONTRASTS = (("K4-adaptive", "K1-static"), ("T1-adaptive", "T1-static"),
             ("K4-adaptive", "T1-adaptive"), ("K1-static", "T1-static"))
NORMALIZER = Fraction(269293, 524880)


def load(name, digest):
    raw = (HERE / name).read_bytes()
    assert sha256(raw).hexdigest() == digest
    return json.loads(raw)


def describe(values):
    boot = [mean(rep) for rep in product(values, repeat=len(SEEDS))]
    cuts = quantiles(boot, n=40, method="inclusive")
    return {"values_by_seed": dict(zip(SEEDS, values, strict=True)), "mean": mean(values),
            "median": median(values), "descriptive_seed_resampling_95": [cuts[0], cuts[-1]]}


def main():
    dev = load("development-seal.json", "2c8c2c794d01b499d3b8595c86112157999001c9a68c68f506ca756190e7d614")
    ready = load("generated-L4-admission.json", "ea4cdb964a04073336d9b4a32d5612238f6aaa8e94434965b387a6a8e20e398d")
    assert ready["study"] == dev["study"] == STUDY and ready["lock_sha256"] == dev["lock_sha256"] == LOCK
    assert ready["admitted"] and not ready["held_targets_constructed"] and not dev["held_roles_opened"]
    assert ready["generated_only"] and ready["runtime"]["gpu"] == "NVIDIA L4"
    assert ready["analytic_normalizer"] == dev["analytic_normalizer"]
    assert dev["analytic_normalizer"]["value"] == float(NORMALIZER)
    assert dev["complete_fits"] == len(SEEDS) * len(ARMS) == 20
    assert dev["fixed_terminal_updates"] == 1536 and set(dev["terminal_pins"]) == {str(i) for i in range(20)}
    assert len(set(dev["terminal_pins"].values())) == 20
    assert all(len(bytes.fromhex(pin)) == 32 for pin in dev["terminal_pins"].values())
    curves = dev["per_fit_receipts"]
    assert set(curves) == {f"{seed}-{arm}" for seed, arm in product(SEEDS, ARMS)}
    final = {}
    for seed, arm in product(SEEDS, ARMS):
        record = curves[f"{seed}-{arm}"]
        assert record["exact_fit_predictions"] == 1536 * 12 * 24 == 442368
        assert set(record["development_curve"]) == set(record["clocks"]) == set(map(str, AGES))
        wall, event = 0, 0
        for age in map(str, AGES):
            for name, metric in record["development_curve"][age].items():
                assert metric["episodes"] == 384 and metric["labels"] == 384 * WINDOW[name]
                assert isfinite(metric["mse"]) and metric["mse"] >= 0
                assert isclose(metric["rmse"], sqrt(metric["mse"]), rel_tol=1e-14)
                assert isclose(metric["nmse"], metric["mse"] / float(NORMALIZER), rel_tol=1e-14)
            clock = record["clocks"][age]
            wall += clock["optimizer_interval_wall_s"]
            event += clock["optimizer_interval_event_s"]
            assert wall == clock["total_optimizer_wall_s"] and event == clock["total_optimizer_event_s"]
        final[seed, arm] = record["development_curve"]["1536"]["late"]["nmse"]
    expected = {}
    for seed in SEEDS:
        gain_k4 = final[seed, "K1-static"] - final[seed, "K4-adaptive"]
        gain_dot = final[seed, "T1-static"] - final[seed, "T1-adaptive"]
        expected[str(seed)] = {"K4_gain": gain_k4, "dot_gain": gain_dot,
                               "joint_seed_passed": min(gain_k4, gain_dot) >= 0.05}
    count = sum(v["joint_seed_passed"] for v in expected.values())
    assert dev["competence"] == {"by_seed": expected, "passed": count >= 4,
                                "passing_same_paired_seed_count": count}
    assert count == 0
    report = {"paired_fits": 20, "passing_seed_pairs": count, "held_roles_opened": False,
              "arm_summary": {}, "terminal_late_nmse_contrasts": {}}
    for arm in ARMS:
        fitted = [curves[f"{seed}-{arm}"] for seed in SEEDS]
        report["arm_summary"][arm] = {
            "late_nmse_means": {age: mean(v["development_curve"][str(age)]["late"]["nmse"] for v in fitted)
                                for age in AGES},
            "median_terminal_optimizer_wall_s": median(v["clocks"]["1536"]["total_optimizer_wall_s"] for v in fitted),
            "mean_terminal_nmse": {w: mean(v["development_curve"]["1536"][w]["nmse"] for v in fitted)
                                   for w in WINDOW},
        }
    for left, right in CONTRASTS:
        report["terminal_late_nmse_contrasts"][f"{left} minus {right}"] = describe(
            [final[seed, left] - final[seed, right] for seed in SEEDS])
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
