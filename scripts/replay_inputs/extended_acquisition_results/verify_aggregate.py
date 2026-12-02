"""Check primary decisions and matched means in the published six-skill aggregate."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median
import re


HERE = Path(__file__).resolve().parent
MANIFEST = "bd891194c7458f9d3d5ca0f91d490bb3612733549e56ebdb15347eaac3121d33"
AGGREGATE = "7c1d6228eff5488f474f71c2c24dc8f5973430e1aa919ed846685a55f1d88a13"
METRICS = {"hidden-regime":("excess_ce","max_hidden_excess_ce_difference"),
           "unseen-regression":("nmse","max_regression_nmse_difference")}


def read(name, pin):
    content = (HERE/name).read_bytes()
    if sha256(content).hexdigest() != pin:
        raise ValueError(f"Wrong original digest for {name}")
    return json.loads(content)


def verify():
    plan = read("manifest.json", MANIFEST)
    data = read("aggregate.json", AGGREGATE)
    assert data["manifest_sha256"] == MANIFEST and data["gpu"] == "NVIDIA L4"
    assert plan["anchor_K1_update"] == plan["steps"] == 4096 and plan["batch"] == 72
    assert plan["estimated_matched_T1_update"] == 3943 and len(plan["seed_pairs"]) == 5
    seeds = [int(seed) for seed in plan["seed_pairs"]]
    arms = set(plan["arms"])
    assert arms == set(data["efficiency"]) == set(data["acquisition"])
    receipts = {f"ld-extended-{arm}-{seed}" for arm in arms for seed in seeds}
    assert set(data["raw_sha256"]) == receipts
    assert all(re.fullmatch("[0-9a-f]{64}", pin) for pin in data["raw_sha256"].values())
    matched_statistics = 0
    for role in data["fit_to_test"].values():
        for width in role.values():
            for task in width.values():
                for record in task.values():
                    obs = record["contrast"]["K1_minus_T1"]
                    assert isclose(obs["delta"],record["mean"]["K1"]-record["mean"]["T1"],abs_tol=2e-12)
                    assert isclose(obs["delta"],sum(obs["per_seed"])/len(seeds),abs_tol=2e-12)
                    matched_statistics += 1
    floor = plan["primary"]
    subject = data["fit_to_test"][floor["panel"]][str(floor["width"])]
    decision = {}
    for task,(metric,rule) in METRICS.items():
        effect = subject[task][metric]["contrast"]["K1_minus_T1"]
        assert effect == data["primary"][task]
        decision[task] = (effect["delta"] <= floor[rule]
            and effect["paired_seed_and_episode_interval"][1] < 0
            and sum(v < 0 for v in effect["per_seed"]) >= floor["min_favorable_fit_seeds"])
    assert decision == data["per_skill_practical_gates"]
    joint = all(decision.values())
    assert joint == data["joint_primary_passed"]
    time = {arm:median(x["training_seconds"] for x in cells) for arm,cells in data["efficiency"].items()}
    print(json.dumps({"input_fit_receipts":len(receipts), "paired_means_checked":matched_statistics,
                      "joint_primary_passed":joint,"per_skill_decisions":decision,
                      "median_K1_wall_seconds":time["K1"],"median_T1_wall_seconds":time["T1"],
                      "K1_over_T1_wall_ratio": time["K1"]/time["T1"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    verify()
