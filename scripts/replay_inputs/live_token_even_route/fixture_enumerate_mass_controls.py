"""Generated four-token tests of the blind mass-control census."""

from itertools import combinations
import math

import torch

from enumerate_mass_controls import COUNT_KEYS, MASS_CALIPER, NORM_RATIO, enumerate_mass_controls


POSITIONS = (30, 20, 10, 40)
UNIFORM = (.25,) * 4


def mask(indices):
    return torch.tensor([i in indices for i in range(4)], dtype=torch.bool)


def evaluate(weights=UNIFORM, values=((-1.,), (1.,), (-1.,), (1.,)), evidence=(0,), other=(), delta=.125):
    return enumerate_mass_controls(POSITIONS, torch.tensor(weights, dtype=torch.float64),
                                   torch.tensor(values, dtype=torch.float64),
                                   mask(evidence), mask(other), delta)


def count_partition(receipt):
    assert tuple(receipt.counts) == COUNT_KEYS
    assert sum(receipt.counts[key] for key in COUNT_KEYS[1:]) == receipt.counts["candidate_groups"]
    assert receipt.counts["matched"] == len(receipt.candidates)


def check_exact_control_geometry():
    for signed in (.125, -.125):
        result = evaluate(delta=signed)
        count_partition(result)
        assert result.status == "matched"
        assert result.counts["candidate_groups"] == 4
        assert result.counts["overlaps_evidence"] == 1 and result.counts["matched"] == 3
        assert [candidate.token_positions for candidate in result.candidates] == [(10,), (20,), (40,)]
        torch.testing.assert_close(result.evidence_read_delta, torch.tensor([-4 * signed / 3], dtype=torch.float64))
        for candidate in result.candidates:
            assert candidate.baseline_mass == .25 and candidate.mass_error == 0.
            assert candidate.norm_ratio == 1. and candidate.norm_error == 0.
        torch.testing.assert_close(result.candidates[0].read_delta, result.evidence_read_delta)
        torch.testing.assert_close(result.candidates[1].read_delta, -result.evidence_read_delta)


def check_structural_exclusions():
    # When |S|=4 and |E|=2, the complement is the only same-size disjoint group.
    # Its exclusion holds even if that complement also contains author labels.
    result = evaluate(values=((0.,), (2.,), (4.,), (6.,)), evidence=(0, 1), other=(2,))
    count_partition(result)
    assert result.status == "no_match" and result.evidence_read_norm > 0.
    assert result.counts == (dict.fromkeys(COUNT_KEYS, 0)
                             | {"candidate_groups": math.comb(4, 2), "overlaps_evidence": 5, "exact_complement": 1})
    assert evaluate(other=(1, 2)).counts["contains_other_author_support"] == 2


def check_exclusion_counts():
    zero_baseline = evaluate(weights=(.25, 0., .25, .5))
    assert zero_baseline.counts["nonpositive_baseline"] == 1
    infeasible = evaluate(weights=(.30, .05, .30, .35), delta=-.10)
    assert infeasible.counts["nonpositive_target"] == 1
    infeasible_complement = evaluate(weights=(.4, .5, .05, .05), delta=.55)
    assert infeasible_complement.counts["nonpositive_target"] == 1
    exact_zero_target = evaluate(weights=(.25, .125, .25, .375), delta=-.125)
    assert exact_zero_target.counts["nonpositive_target"] == 1
    mass = evaluate(weights=(.25, .125, .375, .25))
    assert mass.counts["mass_caliper_miss"] == 2
    norm = evaluate(values=((3.,), (0.,), (-3.,), (0.,)))
    assert norm.counts["norm_caliper_miss"] == 2
    assert norm.counts["matched"] == 1
    for receipt in (zero_baseline, infeasible, infeasible_complement, exact_zero_target, mass, norm):
        count_partition(receipt)


def check_reference_stops():
    for why, kwargs in (
        ("evidence_absent", {"evidence": ()}),
        ("complement_absent", {"evidence": (0, 1, 2, 3)}),
        ("nonpositive_reference_baseline", {"weights": (0., .5, .25, .25)}),
        ("nonpositive_reference_target", {"delta": -.25}),
        ("zero_mass_delta", {"delta": 0.}),
        ("zero_reference_read", {"values": ((1.,),) * 4}),
    ):
        result = evaluate(**kwargs)
        assert result.status == why and not result.candidates and not any(result.counts.values())
        count_partition(result)

    scalars = torch.full((4,), .25, dtype=torch.float64)
    values = torch.eye(4, dtype=torch.float64)
    for positions, q, bank, delta in (
        ((0, 1, 2, 2), scalars, values, .1),
        (POSITIONS, scalars.float(), values, .1),
        (POSITIONS, scalars, values[:3], .1),
        (POSITIONS, scalars, values, float("nan")),
    ):
        try:
            enumerate_mass_controls(positions, q, bank, mask((0,)), mask(()), delta)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid control geometry was accepted")


def check_direct_group_reweighting():
    generator = torch.Generator().manual_seed(809213)
    for step in range(32):
        shift = (.0625, -.0625)[step % 2]
        positions = tuple(torch.randperm(4, generator=generator).mul(6).tolist())
        raw = torch.rand(4, generator=generator, dtype=torch.float64) * .012 + .24
        bank = torch.randn(4, 5, generator=generator, dtype=torch.float64)
        known = int(torch.randint(0, 4, (), generator=generator))
        group = mask((known,))
        result = enumerate_mass_controls(positions, raw, bank, group, mask(()), shift)
        count_partition(result)
        start_read = raw @ bank

        def direct(indices):
            selected = mask(indices)
            after = raw.clone()
            after[selected] *= 1. + shift / raw[selected].sum()
            after[~selected] *= 1. - shift / raw[~selected].sum()
            return after @ bank - start_read

        expected_evidence = direct((known,))
        torch.testing.assert_close(result.evidence_read_delta, expected_evidence, rtol=1e-12, atol=1e-13)
        expected = []
        for subset in combinations(range(4), 1):
            if known in subset:
                continue
            measured = direct(subset)
            err = abs(float(raw[list(subset)].sum() - raw[known]))
            norm = float(measured.norm())
            ratio = norm / float(expected_evidence.norm())
            if err <= MASS_CALIPER * float(raw.sum()) and NORM_RATIO[0] <= ratio <= NORM_RATIO[1]:
                expected.append((err, abs(norm - float(expected_evidence.norm())), (positions[subset[0]],), measured))
        expected.sort(key=lambda row: row[:3])
        assert [candidate.token_positions for candidate in result.candidates] == [row[2] for row in expected]
        for candidate, (_, _, _, delta) in zip(result.candidates, expected, strict=True):
            torch.testing.assert_close(candidate.read_delta, delta, rtol=1e-12, atol=1e-13)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_exact_control_geometry()
    check_structural_exclusions()
    check_exclusion_counts()
    check_reference_stops()
    check_direct_group_reweighting()
    print("Generated control enumeration, ordered matches, exclusion counts and signed write identities passed")
