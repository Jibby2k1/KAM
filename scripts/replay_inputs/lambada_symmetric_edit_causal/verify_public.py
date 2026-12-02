"""Check E225 result arithmetic and time-ordered public seals."""
from hashlib import sha256
from math import isclose, isfinite
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGGREGATE = "b91f673fb11551d9f5b815abfeb81ae17ce73a314538503aac1a375e2de3043d"
TERMINAL = "404c99d8bf897447d9683862b8549ee810144c8af895bce14e2282594c4eaa2c"
ADMISSION = "e1b1606da84ac3002076d46a56c120f10cdaccfc1c2a337ad536e58334cb84d4"
CELLS = ("F00_sham_content_sham_slot", "F01_sham_content_real_slot",
         "F10_real_content_sham_slot", "F11_real_content_real_slot")
ARMS = ("no_op", "projected", "rotated")
SITES = ("final_norm_input", "layer_07.ingress")
CENTERS = ("true_center", "sham_center")


def load(relative, expected=None):
    data = (ROOT / relative).read_bytes()
    if expected is not None:
        assert sha256(data).hexdigest() == expected
    return json.loads(data)


def close(x, y):
    assert isclose(x, y, rel_tol=0, abs_tol=3e-12)


def point(cell):
    v = cell["point"]
    lo, hi = cell["conditional_paired_95"]
    assert all(map(isfinite, (v, lo, hi))) and lo <= hi
    return v


def effect_points(cells):
    assert set(cells) == set(ARMS)
    absolute = {}
    for name in ARMS:
        table = cells[name]
        assert set(table) == set(CELLS)
        losses = [point(table[key]["mean_word_nll"]) for key in CELLS]
        exact = [point(table[key]["greedy_exact_word"]) for key in CELLS]
        assert all(loss >= 0 for loss in losses)
        assert all(0 <= p <= 1 and (256 * p).is_integer() for p in exact)
        absolute[name] = (losses[3], losses[1] + losses[2] - losses[0] - losses[3], exact[3])
    n, p, s = (absolute[name] for name in ARMS)
    return {
        "true_joint_projected_minus_rotated_word_nll": p[0] - s[0],
        "projected_minus_no_op_word_nll": p[0] - n[0],
        "rotated_minus_no_op_word_nll": s[0] - n[0],
        "interaction_rotated_minus_projected": s[1] - p[1],
        "interaction_no_op_minus_projected": n[1] - p[1],
        "interaction_no_op_minus_rotated": n[1] - s[1],
        "interaction_no_op": n[1], "interaction_projected": p[1], "interaction_rotated": s[1],
        "greedy_word_exact_penalty_no_op_minus_projected": n[2] - p[2],
        "greedy_word_exact_penalty_rotated_minus_projected": s[2] - p[2],
    }


def main():
    x = load("receipts/aggregate.json", AGGREGATE)
    t = load("receipts/terminal.json", TERMINAL)
    generated = load("receipts/generated-admission.json", ADMISSION)
    assert x["status"] == "exploratory-complete" and x["aggregate_only"] is True
    assert x["scorer_role_read_after_all_gates_and_historical_parity"] is True
    assert x["fresh_generalization"] is False and x["general_depth_or_adapter_mechanism_claim"] is False
    assert x["native_words"] == 256 and x["native_teacher_forced_steps"] == 283 and x["frozen_sites"] == list(SITES)
    assert t["grade_ready"] and t["score_seal_sha256"] == x["e225_score_seal_sha256"]
    assert generated["held_wire_opened"] is False and generated["scorer_roles_available"] is False
    assert x["historical_scalar_parity"]["passed"] and x["historical_scalar_parity"]["rows"] == 2560
    for center in CENTERS:
        for site in SITES:
            expected = effect_points(x["absolute_oriented_cell_scores"][center][site])
            observed = x["within_center_paired_contrasts"][center][site]
            assert set(expected) == set(observed)
            for name, value in expected.items():
                close(point(observed[name]), value)
    for site in SITES:
        a, b = (x["within_center_paired_contrasts"][center][site] for center in CENTERS)
        for name in a:
            close(point(x["true_minus_sham_center_descriptive"][site][name]), point(a[name]) - point(b[name]))
        numeric = x["pooled_blind_numeric_gate"][site]
        assert set(numeric) == {"a", "b"}
        for v in numeric.values():
            assert v["pooled_gate_passed"] and v["batch_numeric_gate_misses"] == 0
            assert v["root_weighted_position_denominator"] == 283 and all(v["checks"].values())
            scale = v["raw_interaction_coefficient_rms"]
            close(v["projected_residual_fraction"], v["projected_interaction_coefficient_rms"] / scale)
            close(v["realized_displacement_mismatch_fraction"], abs(
                v["projected_realized_displacement"] - v["rotated_realized_displacement"]) / scale)
            assert v["projected_residual_fraction"] <= .25 and v["realized_displacement_mismatch_fraction"] <= .1
    c = x["within_center_paired_contrasts"]["true_center"][SITES[0]]
    gate = x["practical_primary_decision"]
    assert gate["practical_nats_per_word"] == .1 and gate["primary_site"] == SITES[0]
    co_primary = ("true_joint_projected_minus_rotated_word_nll", "interaction_rotated_minus_projected")
    checkpoints = {name: point(c[name]) >= .1 and c[name]["conditional_paired_95"][0] > 0 for name in co_primary}
    checkpoints["same_direction_under_no_op_references"] = (
        point(c["projected_minus_no_op_word_nll"]) > 0 and point(c["interaction_no_op_minus_projected"]) > 0)
    assert checkpoints == gate["gates"] and all(checkpoints.values()) == gate["both_co_endpoints_and_baselines_passed"]
    print("E225 exact receipt and independently recomputed causal contrasts verified")


if __name__ == "__main__":
    main()
