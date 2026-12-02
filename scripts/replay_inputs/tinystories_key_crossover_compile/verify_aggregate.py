"""Recheck public arithmetic and gates in the TinyStories follow-up aggregates."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
PINS = {
    "crossover": "539eac2d79c65f0334dd3827f60d4a8dd7f3eb5afa74ad7dfa98fd2ff4bb5c62",
    "compiler": "0065a7471c3d51063b99fe5975ab611ab8b898cbc5ae95c8a3f66849516f8408",
}


def load(role):
    directory = ROOT / role
    content = (directory / "aggregate.json").read_bytes()
    assert sha256(content).hexdigest() == PINS[role]
    out = json.loads(content)
    assert sha256((directory / "PROTOCOL.md").read_bytes()).hexdigest() == out["protocol_sha256"]
    return out


def crossover():
    outcome = load("crossover")
    assert outcome["cases"] == 256 and outcome["labels_per_case"] == 128
    assert outcome["held_opened"] is False and outcome["bootstrap_draws"] == 8192
    assert len(outcome["frozen_states"]) == 6 and all(
        r["baseline_exact"] and r["original_repeat_per_story_exact"] and r["input_parameter_bits_unchanged"]
        for r in outcome["frozen_states"].values()
    )
    losses = {}
    estimates = outcome["nll_effects"]
    for seed, scores in outcome["crossed_and_layerwise_metrics"].items():
        nll = {name: row["nll"] for name, row in scores.items()}
        assert set(nll) == {"A", "B", "C", "D", "0", "1", "2"}
        losses[seed] = nll
        a, b, c, d = [nll[k] for k in "ABCD"]
        expected = {
            "trained_system_A_minus_D": a - d,
            "swap_on_at_identity_weights_A_minus_B": a - b,
            "swap_on_at_key_weights_C_minus_D": c - d,
            "trained_weights_gain_with_identity_A_minus_C": a - c,
            "trained_weights_gain_with_key_transform_B_minus_D": b - d,
            "train_read_interaction": (c - d) - (a - b),
        }
        expected.update({f"bypass_layer_{i}_minus_D": nll[str(i)] - d for i in range(3)})
        assert all(isclose(estimates[k]["by_seed"][seed], v, rel_tol=0, abs_tol=1e-14) for k, v in expected.items())
    for row in estimates.values():
        by_seed = row["by_seed"]
        assert set(by_seed) == set(losses)
        assert isclose(row["fixed_seed_mean"], mean(by_seed.values()), rel_tol=0, abs_tol=1e-14)
        assert row["positive_seed_count"] == sum(x > 0 for x in by_seed.values())
    return {"mean_nll_by_condition": {k: mean(v[k] for v in losses.values()) for k in next(iter(losses.values()))},
            "train_read_interaction_nll": estimates["train_read_interaction"]["fixed_seed_mean"]}


def compiler():
    result = load("compiler")
    assert result["generated_only"] and not result["checkpoint_or_native_source_opened"]
    tensors = result["tensor_fidelity"]
    assert len(tensors["pairs"]) == 8 and result["warm_steps"] == 8
    counts = {}
    for mode in ("forward", "gradient"):
        lane = [r[mode] for r in tensors["pairs"]]
        assert all(x["exact_bits"] == (x["nonexact_bf16_words"] == 0) for x in lane)
        counts[mode] = {
            "different": sum(x["nonexact_bf16_words"] for x in lane),
            "elements": sum(x["elements"] for x in lane),
        }
    assert len(result["paired_blocks"]) == 5
    savings = []
    for block in result["paired_blocks"]:
        ref, opt = block["eager"], block["compiled"]
        assert ref["fits"] == opt["fits"] == 32 and ref["labels"] == opt["labels"]
        assert all(0 < c["cuda_s"] <= c["host_s"] + .002 for c in (ref, opt))
        savings.append((ref["host_s"] - opt["host_s"]) / ref["host_s"])
    point = median(savings)
    count = sum(s > 0 for s in savings)
    assert point == result["paired_median_host_saving"] and count == result["favorable_blocks"]
    criterion = (
        all(row["different"] == 0 for row in counts.values()) and result["warm_loss_bits_exact"]
        and result["warm_final_weights_bitwise_exact"] and point >= .05 and count >= 4
    )
    assert criterion is result["exact_speed_candidate_admitted"]
    return {"bit_counts": counts, "median_warm_host_saving": point, "exact_speed_candidate": criterion}


if __name__ == "__main__":
    assert __debug__
    print(json.dumps({"crossover": crossover(), "compiler": compiler()}, indent=2, sort_keys=True))
