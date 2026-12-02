"""Replay the registered E301 development decision from generated receipts."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean, median


ROOT = Path(__file__).resolve().parent
LOCK = "80a62fd9d5a5c15b93218b8c4f22de76883da544ce9b506e4d3ccbef5b3191d1"
CANARY = "cd90d72413443e0f51bec7fdf7215f51fdfbe391ac348dc6ae51f12014cd88bf"
DEVELOPMENT = "87bf141488a5649783be99bd5e9324830397f36ab33077895d81be3047a03342"
SEEDS = (301037, 301051, 301067, 301079, 301093)
ARMS = tuple(f"{family}-{geometry}" for family in ("bank", "wide") for geometry in ("affine", "q-silu", "qk-silu"))
AGES = (0, 128, 512, 1024, 1536, 2048)


def read(name, digest):
    wire = (ROOT / name).read_bytes()
    if sha256(wire).hexdigest() != digest:
        raise ValueError(f"Receipt digest differs for {name}")
    return json.loads(wire)


def main():
    canary = read("generated-l4-canary.json", CANARY)
    original = read("development-release.json", DEVELOPMENT)
    assert original["plan_sha256"] == canary["plan_sha256"] == LOCK
    assert original["canary_sha256"] == CANARY and canary["fit_admission"]
    assert canary["initialization"]["raw_all_token_logits_equal"] and not canary["held_opened"]
    assert not original["held_scores_or_wire_opened"]
    assert canary["source"]["fingerprint_unique_rows"] == len(SEEDS) * 2048 * 64 + 2 * 384 * 8
    roster = {f"{seed}:{arm}" for seed in SEEDS for arm in ARMS}
    trajectories = original["development_trajectory"]
    assert roster == set(trajectories) == set(original["terminal_receipts_sha256"])
    assert roster == set(original["overall_fit_process_wall_seconds"])
    table = defaultdict(list)
    decision = {}
    for seed in SEEDS:
        row = {}
        for arm in ARMS:
            trajectory = trajectories[f"{seed}:{arm}"]
            assert tuple(t["age"] for t in trajectory) == AGES
            for saved in trajectory:
                for width, modes in saved["modes"].items():
                    assert width in ("48", "80")
                    for mode in ("full", "query_only"):
                        assert modes[mode]["quartets_per_task"] == 384
            terminal = trajectory[-1]
            table[arm].append(terminal)
            for width in ("48", "80"):
                blind = terminal["modes"][width]["query_only"]
                assert blind["first_accuracy"] == blind["equality_accuracy"] == 0.5
                assert blind["equality_strict"] == 0
            if arm.endswith(("affine", "qk-silu")):
                full = terminal["modes"]["48"]["full"]
                first, strict = full["first_accuracy"], full["equality_strict"]
                row[arm] = {"first_accuracy": first, "equality_strict": strict, "passes": first >= 0.75 and strict >= 0.35}
        row["same_seed_passes"] = all(item["passes"] for item in row.values())
        decision[str(seed)] = row
    seeds_passing = sum(row["same_seed_passes"] for row in decision.values())
    assert original["decision"] == {"frozen_endpoint": 2048, "held_release": seeds_passing >= 4,
                                    "rows": decision, "same_paired_seeds_passing": seeds_passing}
    metrics = ("first_accuracy", "equality_accuracy", "equality_strict", "first_nll", "equality_nll")
    result = {}
    for arm, terminals in table.items():
        result[arm] = {"median_train_elapsed_seconds": median(row["train_elapsed_seconds"] for row in terminals)}
        for width in ("48", "80"):
            result[arm][width] = {metric: fmean(row["modes"][width]["full"][metric] for row in terminals)
                                  for metric in metrics}
    print(json.dumps({"verified_fits": len(roster), "passing_seed_groups": seeds_passing,
                      "held_opened": False, "width_arm_development_means": result}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
