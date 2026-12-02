"""CPU-generated exact derivative, policy and independent decision reducer checks."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction as F
from math import fsum, isqrt, sqrt
from random import Random
import unittest

import balance_e340 as balance
import reduce_e340 as reducer
import source_e340 as source


PLAN = source.plan()


@dataclass(frozen=True)
class Dual:
    value: F
    tangent: F = F(0)

    def __add__(self, other):
        return Dual(self.value + other.value, self.tangent + other.tangent)

    def __sub__(self, other):
        return Dual(self.value - other.value, self.tangent - other.tangent)

    def __mul__(self, other):
        return Dual(self.value * other.value,
                    self.value * other.tangent + self.tangent * other.value)

    def __truediv__(self, other):
        return Dual(self.value / other.value,
                    (self.tangent * other.value - self.value * other.tangent) / other.value**2)

    def sqrt(self):
        n, d = self.value.numerator, self.value.denominator
        root = F(isqrt(n), isqrt(d))
        assert root**2 == self.value and root != 0
        return Dual(root, self.tangent / (2 * root))


def dual_loss(raw, target, direction, epsilon, mask, factor):
    z = [Dual(x, F(j == direction)) for j, x in enumerate(raw)]
    norm_square = sum((x * x for x in z), Dual(F(0)))
    divisor = norm_square.sqrt() if norm_square.value > epsilon**2 else Dual(epsilon)
    h = [value / divisor if mask else Dual(F(0)) for value in z]
    e = [h[j] - Dual(target[j]) for j in range(2 * factor, 2 * factor + 2)]
    return sum((v * v for v in e), Dual(F(0))).tangent


def policy_gram(a, b):
    return balance.Gram(fsum(x*x for x in a), fsum(x*y for x, y in zip(a, b)),
                        fsum(y*y for y in b), sqrt(fsum((x+y)**2 for x, y in zip(a, b))))


def test_direct_vec(weights, a, b):
    return [weights[0]*x + weights[1]*y for x, y in zip(a, b)]


class GeneratedTests(unittest.TestCase):
    def test_forward_dual_matches_reverse_loss_vjp(self):
        eps = F(1, 10**6)
        raw_cases = ((F(3), F(4), F(0), F(0)),
                     (F(0), F(0), F(5), F(12)),
                     (eps / 2, F(0), F(0), F(0)),
                     (F(0), F(0), F(0), F(0)))
        targets = ((F(1, 3), F(-1, 5), F(3, 4), F(4, 5)),
                   (F(-1, 3), F(1, 5), F(-3, 4), F(0)))
        norms = (F(5), F(13), eps / 2, F(0))
        count = 0
        for raw, norm in zip(raw_cases, norms):
            for target in targets:
                for visible in (True, False):
                    h = [e / max(eps, norm) if visible else F(0) for e in raw]
                    for block in (0, 1):
                        dh = [2 * (e - want) if i // 2 == block else F(0)
                              for i, (e, want) in enumerate(zip(h, target))]
                        predicted = balance.normalize_vjp(raw, dh, norm, eps, visible)
                        forward = [dual_loss(raw, target, k, eps, visible, block) for k in range(4)]
                        self.assertEqual(tuple(forward), predicted)
                        count += len(forward)
        self.assertEqual(count, 128)

    def test_analytic_matching_and_role_swap(self):
        cfg = PLAN["instrument"]
        cases = (
            ((4, 0, 0, 0), (0, 1, 0, 0)),
            ((2, -1, 0, 8), (0, 2, 1, -1)),
            ((-.5, 2, 3, 4), (0, .2, 1.5, -.5)),
        )
        for a, b in cases:
            metric = policy_gram(a, b)
            d = balance.choose(metric, cfg)
            swapped = balance.choose(policy_gram(b, a), cfg)
            self.assertEqual(d.reason, balance.ACTIVE)
            self.assertEqual(swapped.reason, d.reason)
            self.assertEqual(d.for_arm("native_teacher"), None)
            for arm in ("balanced", "reversed"):
                g = test_direct_vec(d.for_arm(arm), a, b)
                mirror = test_direct_vec(swapped.for_arm(arm), b, a)
                self.assertAlmostEqual(sum(x*x for x in g), metric.reference_norm**2, places=11)
                self.assertTrue(all(abs(x-y) <= 1e-12 for x, y in zip(g, mirror)))
            diff = [u - v for u, v in zip(test_direct_vec(d.balanced, a, b), test_direct_vec(d.reversed, a, b))]
            self.assertAlmostEqual(sqrt(sum(n*n for n in diff)) / metric.reference_norm,
                                   d.separation_relative, places=11)

    def test_fallback_reasons_and_update_denominator(self):
        cfg = PLAN["instrument"]
        vectors = (
            ((4, 0), (0, 1), balance.ACTIVE),
            ((0, 0), (0, 1), balance.SMALL), ((1, 0), (-1, 0), balance.SMALL),
            ((2, 0), (-1, 0), balance.CANCEL),
            ((2, 0), (-1, .01), balance.BOUND),
            ((2, 0), (0, 2), balance.NO_EDIT),
            ((2, 0), (4, 0), balance.NO_EDIT),
        )
        marks = {arm: balance.CounterAudit() for arm in balance.ARMS}
        for a, b, expected in vectors:
            d = balance.choose(policy_gram(a, b), cfg)
            self.assertEqual(d.reason, expected)
            self.assertEqual(balance.choose(policy_gram(b, a), cfg).reason, expected)
            for arm in marks:
                marks[arm].add(d, arm)
                self.assertEqual(d.for_arm(arm) is not None, expected == balance.ACTIVE and arm != "native_teacher")
        for arm, audit in marks.items():
            report = audit.report()
            self.assertEqual(report["eligible_audited_steps"], 7)
            self.assertEqual(report["decisions_at_each_live_state"],
                             dict(Counter(item[-1] for item in vectors)))
            self.assertEqual(report["actual_update_uses"]["changed_aux_step"], int(arm != "native_teacher"))
            self.assertEqual(report["pathology_fallback_fraction"], 4/7)
        for gram in (balance.Gram(1, 2, 1, 3), balance.Gram(1, 0, 1, 9),
                     balance.Gram(1, float("nan"), 1, 2)):
            with self.assertRaises(ValueError):
                balance.choose(gram, cfg)

    def test_preregistered_source_and_closed_scope(self):
        parent = source.HERE.parent / "factor_training_diagnostics_e337"
        inputs = source.ancestors(parent / "stage-v1", parent / "collected/development-telemetry.safe.json", PLAN)
        geo, receipt = source.geometry(*inputs, PLAN)
        self.assertEqual(source.canonical(receipt), (source.HERE / "SOURCE_E340.safe.json").read_bytes())
        self.assertEqual(receipt["fresh_parent_development_capacity"], 602)
        self.assertEqual([len(geo[scope]) for scope in ("fit_levels", "causal_development_levels",
                                                       "probe_calibration", "probe_assessment")],
                         [2450, 244, 1536, 3072])
        self.assertEqual(receipt["old_held_carriers_generated_or_read"], 0)
        self.assertEqual(receipt["all_new_role_group_intersections"], 0)

    def test_group_resampling_independent_direct_reducer(self):
        spec = {**PLAN, "assessment_groups": 5, "causal_development_episodes": 4, "bootstrap_draws": 49}
        seeds = spec["seeds"]
        den = [(2., 1.), (1., 2.), (9., 7.), (3., 4.), (1., 3.)]
        fixture_probs = {
            "native_teacher": (.7, .86), "balanced": (.26, .32), "reversed": (.67, .83),
        }
        totals = {
            arm: {seed: [[d0 * (p0 + (g-s)*.03), d1 * (p1 + (s-g)*.025)]
                         for g, (d0, d1) in enumerate(den)]
                  for s, seed in enumerate(seeds)}
            for arm, (p0, p1) in fixture_probs.items()
        }
        episodes = {arm: {key: [0.4+0.02*j+(0.003 if arm == "balanced" else 0.)+k*.005
                                 for j in range(4)] for k, key in enumerate(seeds)} for arm in totals}

        # Independent plain multiset expansion. It deliberately does not call any reducer helpers.
        def gains(control, ids):
            all_runs = []
            for seed in seeds:
                values = [None, None]
                for a, arm in enumerate(("balanced", control)):
                    r2 = []
                    for block in (0, 1):
                        numerator = sum(totals[arm][seed][group][block] for group in ids)
                        denominator = sum(den[group][block] for group in ids)
                        r2.append(1 - numerator / denominator)
                    values[a] = min(r2)
                all_runs.append(values[0]-values[1])
            return sum(all_runs)/len(all_runs)

        def linear_draw_percentile(values, p):
            values.sort()
            exact = (len(values)-1)*p
            i = int(exact)
            return values[i]+(exact-i)*(values[min(i+1, len(values)-1)]-values[i])

        result = reducer.reduce_architecture(totals, den, episodes, spec)
        for control in ("native_teacher", "reversed"):
            rng = Random(spec["bootstrap_seed"])
            draw = [gains(control, [rng.randrange(5) for _ in range(5)]) for _ in range(49)]
            item = result["primary_matched_seed_comparisons"][control]
            self.assertAlmostEqual(item["point_gain"], gains(control, list(range(5))))
            expected = [linear_draw_percentile(draw, quantile) for quantile in (.025, .975)]
            self.assertTrue(all(abs(a-b)<=1e-12 for a, b in zip(
                item["conditional_fixed_seed_paired_interval_95"], expected)))
        self.assertTrue(result["passes_development_only"])
        self.assertAlmostEqual(result["causal_late_nmse"]["balanced_minus_native_mean"], .003)
        self.assertAlmostEqual(result["causal_late_nmse"]["one_sided_upper_95"], .003)
        altered = deepcopy(episodes)
        for values in altered["balanced"].values():
            values[0] += .5
        adverse = reducer.reduce_architecture(totals, den, altered, spec)
        self.assertFalse(adverse["passes_development_only"])
        self.assertFalse(adverse["causal_late_nmse"]["passes"])

    def test_different_favorable_seed_sets_cannot_pass_joint_guard(self):
        spec = {**PLAN, "assessment_groups": 2, "causal_development_episodes": 2, "bootstrap_draws": 7}
        seeds = spec["seeds"]
        losses = {}
        for arm in reducer.ARMS:
            losses[arm] = {}
            for i, seed in enumerate(seeds):
                base = .2 if arm == "balanced" else .8
                if (arm == "native_teacher" and i == 0) or (arm == "reversed" and i == 1):
                    base = .1
                losses[arm][seed] = [(base, base), (base, base)]
        scores = {arm: {seed: [.6, .7] for seed in seeds} for arm in reducer.ARMS}
        decided = reducer.reduce_architecture(losses, [(1, 1), (1, 1)], scores, spec)
        self.assertEqual(decided["same_seed_positive_both_and_competent_count"], 3)
        self.assertTrue(all(d["passes"] for d in decided["primary_matched_seed_comparisons"].values()))
        self.assertFalse(decided["passes_development_only"])


if __name__ == "__main__":
    unittest.main()
