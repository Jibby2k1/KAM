#!/usr/bin/env python3
"""Independent exact-dyadic, bootstrap, and custody checks for the E714 scorer."""

import argparse
import ast
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

from summary_e714 import ARMS, DIAGNOSTICS, DOSES, PRIMARY, SEEDS, _decision, summarize


def finish_fallback(packet, s, dose, direction, f, w):
    """Write the two fallback endpoints using the externally defined arm stride."""
    packet["direction_ok"][s, dose, direction, f, w] = False
    for sign in range(2):
        arm = 2 + 4*dose + 2*direction + sign
        if arm == 7:
            continue
        packet["logits"][s, arm, f, w] = packet["logits"][s, 0, f, w]
        packet["realized_post_ov_norm"][s, dose, direction, f, w, sign] = 0.


def effects(s, f, w):
    radial = Q(1, 128) + Q((f + w) % 9, 4096)
    gradient = Q(3, 16) + Q(s, 128) + Q(f, 1024) + Q(w, 512)
    return (4*gradient, 4*(gradient-radial), 4*radial, Q(0))


def packet_fixture():
    targets = np.empty((128, 2, 2), dtype="<i8")
    for f in range(128):
        targets[f, 0] = (f % 64, f)
        targets[f, 1] = (f % 64, (f + 71) % 128)
    logits = np.full((3, 18, 128, 2, 192), -64., dtype="<f4")
    runner_up = np.empty((3, 128, 2), dtype="<i8")
    radius = np.broadcast_to(np.arange(128)[None, :, None]/1024 + .25, (3, 128, 2)).copy()
    radius_factors = np.array([.5, 1., 2., 4.])[None, :, None, None, None, None]
    norms = np.broadcast_to(radius[:, None, None, :, :, None] * radius_factors,
                            (3, 4, 2, 128, 2, 2)).copy()
    for s in range(3):
        for f in range(128):
            for w in range(2):
                y = int(targets[f, w, 1])
                a, b = sorted(((y+1) % 128, (y+2) % 128))
                runner_up[s, f, w] = a
                rows = logits[s, :, f, w]
                rows[:, :64] = 0.
                rows[:, [64+a, 64+b]] = 0.
                rows[:, 64+y] = 2.
                g4, _, r4, _ = effects(s, f, w)
                for dose, d in enumerate((Q(1, 2), Q(1), Q(2), Q(4))):
                    bend = d*d/64
                    for direction, linear in enumerate((r4/4, g4/4)):
                        low = 2 + 4*dose + 2*direction
                        rows[low, 64+y] = float(2 + bend - d*linear)
                        rows[low+1, 64+y] = float(2 + bend + d*linear)
                rows[17, 64+b] = 1.  # 4× gradient positive gets a new strongest rival.
                rows[1] = rows[7]
    packet = {
        "targets": targets, "logits": logits, "runner_up": runner_up,
        "geometry_ok": np.ones((3, 128, 2), dtype=bool),
        "gradient_valid": np.ones((3, 128, 2), dtype=bool),
        "direction_ok": np.ones((3, 4, 2, 128, 2), dtype=bool),
        "native_radial_ov_norm": radius, "realized_post_ov_norm": norms,
        "diagnostics": DIAGNOSTICS.copy(),
    }
    packet["geometry_ok"][0, 0, 1] = False
    packet["geometry_ok"][1, 127, 1] = False
    packet["gradient_valid"][1, 1, 0] = False
    for dose in range(4):
        finish_fallback(packet, 1, dose, 1, 1, 0)
    finish_fallback(packet, 0, 0, 0, 11, 1)
    finish_fallback(packet, 1, 2, 1, 12, 0)
    finish_fallback(packet, 0, 3, 1, 3, 0)
    finish_fallback(packet, 2, 1, 0, 2, 1)  # Native +1 still issued independently.
    return packet


def altered(packet, **updates):
    changed = {k: v.copy() for k, v in packet.items()}
    changed.update(updates)
    return changed


def verify_numeric(card):
    blocked = ({0, 3}, {1, 127}, {2})
    allowed = [np.array([f for f in range(128) if f not in blocked[i]]) for i in range(3)]
    assert list(card["geometry"]["primary_matched_both_world_families_by_seed"].values()) == [126, 126, 127]
    assert list(card["geometry"]["all_four_doses_matched_both_world_families_by_seed"].values()) == [125, 125, 127]
    assert card["decision"] == {
        "verdict": "supported", "large_response_supported": True,
        "radial_four_equivalent_small": True, "gradient_scaling_equivalent_proportional": True,
    }
    exact = [[[(a + b)/2 for a, b in zip(effects(s, f, 0), effects(s, f, 1), strict=True)]
              for f in range(128)] for s in range(3)]
    numeric = np.array(exact, dtype="<f8")
    expected = np.zeros((20_000, 4))
    weights = np.random.Generator(np.random.PCG64(714119)).multinomial(
        128, [1/128]*128, size=20_000)
    for s, ix in enumerate(allowed):
        part = weights[:, ix]
        denominator = part.sum(axis=1)
        expected += np.einsum("na,ar->nr", part, numeric[s, ix]) / denominator[:, None] / 3
    expected.sort(axis=0)
    for j, contrast in enumerate(PRIMARY):
        model_points = [sum(exact[s][f][j] for f in ix) / len(ix) for s, ix in enumerate(allowed)]
        got = card["primary_fixed_rival_odd_contrasts"][contrast]
        assert np.allclose(got["per_seed_mean"], [float(v) for v in model_points], atol=5e-15, rtol=0)
        assert abs(got["equal_seed_mean"] - float(sum(model_points)/3)) < 5e-15
        assert np.allclose(got["interval"], expected[[124, 19874], j], atol=5e-15, rtol=0)
    strong = card["secondary_strongest_rival_odd_contrasts"]["gradient_four_odd"]["equal_seed_mean"]
    fixed = card["primary_fixed_rival_odd_contrasts"]["gradient_four_odd"]["equal_seed_mean"]
    assert abs(fixed - strong - .5) < 1e-14
    curves = card["dose_curve_fixed_same_population_all_four_doses"]
    for name, d in DOSES:
        fixed_even = curves["fixed_refit_rival"][name]["projected_gradient"]["even"]
        assert fixed_even["equal_seed_mean"] == d*d/64
    assert curves["recomputed_strongest_rival"]["four"]["projected_gradient"]["even"]["equal_seed_mean"] == -.25


def scenario(packet, *, extra_gradient_four=0., extra_radial_four=0., flatten=False):
    changed = altered(packet)
    for s in range(3):
        for f in range(128):
            for w in range(2):
                y = int(changed["targets"][f, w, 1])
                rows = changed["logits"][s, :, f, w]
                if flatten:
                    rows[:] = rows[0]
                    continue
                for direction, extra in enumerate((extra_radial_four, extra_gradient_four)):
                    if changed["direction_ok"][s, 3, direction, f, w]:
                        a = 14 + 2*direction
                        rows[a, 64+y] -= extra
                        rows[a+1, 64+y] += extra
    return summarize(**changed)


def must_stop(packet, reason):
    card = summarize(**packet)
    assert card == {"study": DIAGNOSTICS["study"], "status": "hold", "aggregate_only": True,
                    "reason": reason, "decision": {
                        "verdict": "hold", "large_response_supported": None,
                        "radial_four_equivalent_small": None,
                        "gradient_scaling_equivalent_proportional": None,
                    }}


def verify_abi(path):
    doc = ast.parse(path.read_text())
    found = {}
    for node in doc.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("DOSES", "DIRECTIONS"):
                found[name] = ast.literal_eval(node.value)
    physical = ("refit", "native") + tuple(f"{direction}_{dose}_{sign}"
        for dose, _ in found["DOSES"] for direction in found["DIRECTIONS"] for sign in ("minus","plus"))
    assert found["DOSES"] == DOSES and physical == ARMS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--physical-source", type=Path)
    args = parser.parse_args()
    if args.physical_source:
        verify_abi(args.physical_source)
    packet = packet_fixture()
    card = summarize(**packet)
    verify_numeric(card)

    null = scenario(packet, flatten=True)
    assert null["decision"]["verdict"] == "practical_large_response_excluded"
    assert null["decision"]["radial_four_equivalent_small"] is True
    assert null["decision"]["gradient_scaling_equivalent_proportional"] is True
    bent = scenario(packet, extra_gradient_four=.125)
    assert bent["decision"]["large_response_supported"] is True
    assert bent["decision"]["gradient_scaling_equivalent_proportional"] is False
    assert bent["primary_fixed_rival_odd_contrasts"][PRIMARY[-1]]["interval"] == [.03125, .03125]
    radial = scenario(packet, extra_radial_four=.125)
    assert radial["decision"]["large_response_supported"] is True
    assert radial["decision"]["radial_four_equivalent_small"] is False

    limited = altered(packet)
    limited["geometry_ok"][0, 48:] = False
    stop = summarize(**limited)
    assert stop["geometry"]["primary_matched_both_world_families_by_seed"][str(SEEDS[0])] == 46
    assert stop["decision"]["verdict"] == "hold"
    assert stop["inference"]["status"] == "insufficient_matched_families"
    limited["geometry_ok"][0, 48:50] = True
    assert summarize(**limited)["decision"]["large_response_supported"] is True

    wrong = altered(packet)
    wrong["diagnostics"]["source_locked"] = 1
    must_stop(wrong, "unverified_physical_scope")
    wrong = altered(packet, direction_ok=packet["direction_ok"][:, :, :, :, 0])
    must_stop(wrong, "exact_array_contract")
    wrong = altered(packet)
    wrong["targets"][18, 1, 1] += 1
    must_stop(wrong, "paired_native_target_or_competitor_contract")
    wrong = altered(packet)
    wrong["runner_up"][0, 0, 0] = 2  # Tied second rival is ineligible as canonical runner-up.
    must_stop(wrong, "exact_fixed_refit_rival_ordinal")
    wrong = altered(packet)
    wrong["logits"][0, 7, 0, 0, 0] = -0.0
    must_stop(wrong, "radial_one_positive_native_parity")
    wrong = altered(packet)
    wrong["native_radial_ov_norm"][0, 0, 0] += .01
    must_stop(wrong, "radial_one_positive_native_parity")
    wrong = altered(packet)
    wrong["logits"][1, 9, 1, 0, 0] = -0.0
    must_stop(wrong, "invalid_direction_must_reuse_exact_refit")
    wrong = altered(packet)
    wrong["realized_post_ov_norm"][1, 1, 1, 1, 0, 1] = -0.
    must_stop(wrong, "invalid_direction_must_reuse_exact_refit")
    wrong = altered(packet)
    wrong["gradient_valid"][0, 10, 0] = False
    must_stop(wrong, "undefined_gradient_cannot_be_valid")
    wrong = altered(packet)
    wrong["realized_post_ov_norm"][0, 3, 1, 9, 0, 1] *= 1.010001
    must_stop(wrong, "claimed_valid_dose_outside_recomputed_norm_gate")
    edge = _decision([[.1, .15], [.2, .3], [-.1, .05], [-.005, .01]])
    assert edge == {"verdict": "unresolved", "large_response_supported": False,
                    "radial_four_equivalent_small": False, "gradient_scaling_equivalent_proportional": False}
    trusted = altered(packet)
    trusted["realized_post_ov_norm"][0, 3, 1, 0, 0, 1] *= 1.009999
    assert summarize(**trusted)["decision"] == card["decision"]
    wrong = altered(packet)
    wrong["logits"][0, 4, 7, 0, 1] = np.nan
    must_stop(wrong, "nonfinite_or_negative_physical_input")
    wrong = altered(packet)
    wrong["realized_post_ov_norm"][1, 1, 1, 1, 0, 1] = 1e306
    must_stop(wrong, "impossible_fp32_residual_norm")

    json.dumps(card, allow_nan=False)
    print(json.dumps({
        "project": "e714-generated-scoring-v1", "tests_passed": True,
        "physical_arm_order_checked": args.physical_source is not None,
        "exact_dyadic_point_and_independent_bootstrap_replay": True,
        "all_four_radii_even_and_strongest_rival_checked": True,
        "positive_null_nonlinear_radial_and_floor_boundary_checked": True,
        "malformed_custody_bitwise_fallback_and_norm_boundary_stops_checked": True,
        "primary_families_by_seed": card["geometry"]["primary_matched_both_world_families_by_seed"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
