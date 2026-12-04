"""Generated-only orientation, sentinel, bootstrap and decision checks."""

import itertools
import json

import numpy as np

import reduce_donor_metrics as metric


def fake_tapes(stock_competent=20, *, single_direction=False):
    count = metric.FAMILIES
    index = np.arange(count)
    signs = np.stack((1 - 2 * (index % 2), 2 * (index % 2) - 1), axis=1)
    permutations = list(itertools.permutations(range(3)))
    roles = np.array([permutations[i % len(permutations)] for i in index])
    eligible = index < 40
    stock = np.empty((count, 3, 3, 2))
    true = np.full((count, 3, 3, 3, 2), np.nan)
    sham = np.full_like(true, np.nan)

    for family, (f, c, s) in enumerate(roles):
        sign = signs[family]
        for fit in range(3):
            stock[family, fit, f] = -2 * sign
            stock[family, fit, c] = 3 * sign
            stock[family, fit, s] = -4 * sign
            if eligible[family] and family >= stock_competent and fit == 1:
                stock[family, fit, f, 1] = -0.0
            if not eligible[family]:
                continue
            for recipient in (f, c, s):
                true[family, fit, recipient] = sham[family, fit, recipient] = stock[family, fit, recipient]

            varying = 1 + (family % 5 + fit) / 8
            # Failed strict switches retain a good one-mirror margin to catch
            # reducers that wrongly accept one mirror or a positive average.
            true[family, fit, f, c] = sign * [varying, varying if (family + fit) % 10 >= 2 else 0.]
            true[family, fit, c, f] = -sign * [varying + .25, varying if (family + fit * 2) % 10 >= 3 else -.125]
            sham[family, fit, f, c] = sign * [.125, .25 if (family + fit) % 10 == 9 else -.5]
            sham[family, fit, c, f] = -sign * [.125, .25 if (family + fit) % 10 == 0 else -.25]
            if single_direction:
                true[family, fit, c, f] = sham[family, fit, c, f]
            true[family, fit, f, s] = sign * (1 if family % 2 else -1)
            true[family, fit, c, s] = -sign * 2.5

    return true, sham, roles, signs, eligible, stock


def check_expected(tapes, result):
    true, sham, roles, signs, eligible, stock = tapes
    rows = np.flatnonzero(eligible)
    effects = np.empty((len(rows), 3, 2))
    strict_true = np.zeros((len(rows), 3, 2), dtype=int)
    strict_sham = np.zeros_like(strict_true)
    competent = np.ones(len(rows), dtype=bool)
    for j, family in enumerate(rows):
        f, c, _ = roles[family]
        for fit in range(3):
            for direction, (recipient, donor, sign) in enumerate(((f, c, 1), (c, f, -1))):
                order = sign * signs[family]
                if any(a * b >= 0 for a, b in zip(order, stock[family, fit, recipient], strict=True)):
                    competent[j] = False
                candidate = [a * b for a, b in zip(order, true[family, fit, recipient, donor], strict=True)]
                control = [a * b for a, b in zip(order, sham[family, fit, recipient, donor], strict=True)]
                effects[j, fit, direction] = (sum(candidate) - sum(control)) / 2
                strict_true[j, fit, direction] = min(candidate) > 0
                strict_sham[j, fit, direction] = min(control) > 0

    assert result["counts"]["stock_competent_eligible_families"] == 20
    np.testing.assert_allclose(result["margin"]["joint"]["adjusted"]["mean"], effects.mean())
    for d, name in enumerate(metric.DIRECTIONS):
        np.testing.assert_allclose(result["margin"][name]["adjusted"]["mean"], effects[:, :, d].mean())
        assert result["switch"][name]["true"]["count"] == int(strict_true[competent, :, d].sum())
        assert result["switch"][name]["sham"]["count"] == int(strict_sham[competent, :, d].sum())

    # Independent reconstruction from explicit oriented loops and sampled
    # competent multiplicities, with no calculation imported from the scorer.
    rng = np.random.Generator(np.random.PCG64(805919))
    chosen = rng.integers(40, size=(20_000, 40))
    changes = strict_true - strict_sham
    ref = np.array([effects.mean(), *changes[competent].mean(axis=(0, 1))])
    replica_margin = effects.sum(axis=(1, 2))[chosen].sum(axis=1) / (40 * 3 * 2)
    masked = changes.sum(axis=1) * competent[:, None]
    replica_switches = masked[chosen].sum(axis=1) / (3 * competent[chosen].sum(axis=1, keepdims=True))
    replica = np.column_stack([replica_margin, replica_switches])
    sd = replica.std(axis=0)
    critical = np.quantile(np.max(np.abs(replica - ref) / sd, axis=1), .95)
    actual = [result["margin"]["joint"]["adjusted"]["simultaneous_95_interval"],
              *[result["switch"][name]["adjusted"]["simultaneous_95_interval"] for name in metric.DIRECTIONS]]
    np.testing.assert_allclose(np.array(actual), np.column_stack([ref - critical * sd, ref + critical * sd]), atol=1e-14)


def expect_failure(message, args):
    try:
        metric.score(*args, technical_fidelity_pass=True)
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"Expected rejection of {message}")


def main():
    tapes = fake_tapes()
    result = metric.score(*tapes, technical_fidelity_pass=True)
    json.dumps(result, allow_nan=False)
    assert result["decision"]["advances"] is True
    assert result["stock"]["all_families"]["strict_joint_all_fits_families"] == 28
    assert result["counts"]["eligible_families"] == 40
    check_expected(tapes, result)
    controls = result["same_answer"]["factual_recipient_same_answer_donor_minus_self"]
    assert controls["opposing_strict_decision_switches"]["count"] == 50
    assert controls["strict_decision_state_changes"]["count"] == 70
    controls = result["same_answer"]["changed_recipient_same_answer_donor_minus_factual_donor"]
    assert controls["second_donor_factual_margin"]["mean"] == 2.5
    # The first factual donor's mean is 1.625 in mirror 0 and 28/30 in mirror 1.
    np.testing.assert_allclose(controls["second_minus_first_factual_margin"]["mean"], 2.5 - (1.625 + 28 / 30) / 2)

    underpowered = metric.score(*fake_tapes(19), technical_fidelity_pass=True)
    assert underpowered["decision"]["status"] == "insufficient_stock_competence"
    assert underpowered["decision"]["advances"] is False
    assert underpowered["margin"]["joint"]["adjusted"]["pointwise_95_interval"] is not None
    assert underpowered["margin"]["joint"]["adjusted"]["simultaneous_95_interval"] is None
    assert underpowered["switch"]["factual_to_changed"]["true"]["families"] == 19

    one_way = metric.score(*fake_tapes(single_direction=True), technical_fidelity_pass=True)
    decision = one_way["decision"]
    assert decision["directional_donor_effect_pass"] is True and decision["bidirectional_switch_pass"] is False
    assert one_way["switch"]["changed_to_factual"]["adjusted"]["simultaneous_95_interval"] == [0., 0.]

    true, sham, role, signs, eligible, stock = tapes
    assert metric.score(None, None, role, signs, eligible, stock, technical_fidelity_pass=False)["margin"] is None
    empty = metric.score(np.full_like(true, np.nan), np.full_like(sham, np.nan), role, signs,
                         np.zeros_like(eligible), stock, technical_fidelity_pass=True)
    assert empty["decision"]["status"] == "no_eligible_families"

    wrong = true.copy()
    wrong[47] = 0.
    expect_failure("ineligible treatment cells", (wrong, sham, role, signs, eligible, stock))
    wrong = sham.copy()
    wrong[0, 0, 0, 1, 1] = np.nan
    expect_failure("every eligible cell", (true, wrong, role, signs, eligible, stock))
    wrong = true.copy()
    anomalous = role[20, 0]
    wrong[20, 1, anomalous, anomalous, 1] = 0.0  # Only the signed-zero word differs.
    expect_failure("same-world treatment", (wrong, sham, role, signs, eligible, stock))
    wrong = role.copy()
    wrong[0, 1] = wrong[0, 0]
    expect_failure("permutation", (true, sham, wrong, signs, eligible, stock))
    wrong = signs.copy()
    wrong[0, 1] = wrong[0, 0]
    expect_failure("opposite", (true, sham, role, wrong, eligible, stock))

    try:
        metric.switch_bootstrap(np.zeros((2, 3), dtype=bool), np.zeros((2, 3), dtype=bool),
                                np.array([True, False]), np.array([[1, 1]]))
    except ValueError as error:
        assert "omitted the entire stock-competent cohort" in str(error)
    else:
        raise AssertionError("A resample with no competent rows must fail closed")
    print("Generated fixed-route donor fixtures passed")


if __name__ == "__main__":
    main()
