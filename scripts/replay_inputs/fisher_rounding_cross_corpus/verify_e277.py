"""Independently verify the public E277 finite-Fisher attribution from sewn aggregates."""

from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

CORPORA = {
    "wikitext": [243071, 243079, 243093],
    "tinystories": [229071, 229079, 229093],
}
DIRECTIONS = ("shape", "random")
LANES = ("none", "attention_out", "final_logits", "both",
         "native_bf16_flash", "unrounded_endpoints_fp32_math")
MODES = ("attention_out", "final_logits", "both")
RADII = (0.05, 0.025)
CENTRAL = "predictive_fisher"
EVEN = "even_centered_fisher_over_theta2"


def load(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Bad receipt digest: {path.name}")
    return json.loads(data)


def sign(value):
    return int(value > 0) - int(value < 0)


def agree(a, b):
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-13)


def verify_corpus(name, result):
    assert [row["seed"] for row in result["by_seed"]] == CORPORA[name]
    signs = {m: {} for m in MODES}
    measures = {d: [[], []] for d in DIRECTIONS}
    for row in result["by_seed"]:
        assert row["full_baseline_exact"] and row["parameters_unchanged"]
        assert row["diagnostic"]["native_flash_E257_noop_and_all_endpoint_logits_exact"]
        for d in DIRECTIONS:
            condition = row["diagnostic"]["directions"][d]
            jvp = condition["exact_fp32_jvp_fisher"]
            streaks = {m: [] for m in MODES}
            assert tuple(r["theta"] for r in condition["radii"]) == RADII
            for i, radius in enumerate(condition["radii"]):
                assert radius["rounded_original_endpoint_bits_exact"]
                lanes = radius["lane_matched_covariance_metrics"]
                measures[d][i].append(lanes)
                central = {lane: lanes[lane][CENTRAL] for lane in LANES}
                even = {lane: lanes[lane][EVEN] for lane in LANES}
                native_gap = central["native_bf16_flash"] - central["none"]
                eligible = jvp >= 1e-10 and abs(native_gap) / jvp >= 0.2
                assert radius["attribution"]["eligible_normalized_central_gap"] == eligible
                for mode in MODES:
                    movement = central[mode] - central["none"]
                    recovered = 1 - abs(native_gap - movement) / abs(native_gap) if eligible else None
                    cleared = eligible and sign(movement) == sign(native_gap) and recovered >= 0.5
                    stored = radius["attribution"]["mode_recovery"][mode]
                    assert cleared == stored["explains_registered_central_gap"]
                    if eligible:
                        assert agree(recovered, stored["absolute_central_gap_recovered_fraction"])
                    assert even[mode] >= 0 and stored["shift_sign"] == sign(movement)
                    streaks[mode].append(sign(movement) if cleared else 0)
            for mode in MODES:
                runs = streaks[mode]
                signs[mode].setdefault(d, []).append(runs[0] if runs[0] == runs[1] else 0)

    for mode, direction_signs in signs.items():
        recorded = result["central_recovery_decisions"][mode]
        for d, observations in direction_signs.items():
            count = Counter(str(x) for x in observations if x)
            assert count == recorded["by_direction"][d]["passing_seeds_by_shift_sign"]
        joined = Counter(pair for pair in zip(*(signs[mode][d] for d in DIRECTIONS)) if all(pair))
        assert (max(joined.values(), default=0) >= 2) == recorded["same_two_seeds_both_directions_stable_and_passed"]

    shares = {}
    for d in DIRECTIONS:
        shares[d] = []
        for i, cases in enumerate(measures[d]):
            means = result["fixed_seed_means"][d]["radii"][i]["lane_means"]
            for lane in LANES:
                for metric, declared in means[lane].items():
                    assert agree(sum(row[lane][metric] for row in cases) / len(cases), declared)
            native_gap = means["native_bf16_flash"][CENTRAL] - means["none"][CENTRAL]
            shares[d].append((means["final_logits"][CENTRAL] - means["none"][CENTRAL]) / native_gap)
    return {
        "final_logit_cast_fraction_of_mean_central_gap": shares,
        "central_seed_signs_passing_both_radii": signs,
    }


def main():
    source = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    aggregate = load(source / "aggregate.json", "df8077279e60069c493e11bb15b3655e761fa47cc0777cc8511611443951e498")
    generated = load(source / "generated-admission.json", "f661b89854ac3d32cb4265067c663cb4bfc62a5d82acea717c0682eb163d68ca")
    assert generated["passed"] and not generated["development_opened"]
    assert aggregate["both_corpora_all_layer_key_shapes"] and not aggregate["held_training_payload_opened"]
    assert not aggregate["content_logits_tangents_or_per_example_result_exported"]
    assert aggregate["development_windows_per_corpus"] == aggregate["query_sites"] == 16
    found = {c: verify_corpus(c, aggregate["fits_by_corpus"][c]) for c in CORPORA}
    passing = [Counter(signs for signs in v["central_seed_signs_passing_both_radii"]["final_logits"]["shape"] if signs)
               for v in found.values()]
    passed = all(max(counts.values(), default=0) >= 2 for counts in passing)
    assert passed and aggregate["final_logits_shape_direction_transfers_passed"]
    print(json.dumps({"verified_corpora": found, "all_layer_shaping_transfer_passed": passed},
                     sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
