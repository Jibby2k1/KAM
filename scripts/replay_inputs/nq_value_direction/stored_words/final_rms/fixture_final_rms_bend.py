"""Invented CPU shadow, analytic attribution, and original-score custody checks."""

from copy import deepcopy
from hashlib import sha256
import json
import unittest

import torch
from torch import nn

from fixture_secants import commitment, invented_inputs
from frozen_suffix import same_words
import final_rms_bend as rms
import reduce_rms_bend as grade
import secant_path as secant


class InventedRMSNorm(nn.Module):
    def __init__(self, gain):
        super().__init__()
        self.variance_epsilon = 0.25
        self.weight = nn.Parameter(torch.tensor(gain, dtype=torch.float32), requires_grad=False)

    def forward(self, hidden):
        return self.weight*(hidden*torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True)+self.variance_epsilon))


def assay():
    original, boundary, loc, _, path, _ = invented_inputs()
    shadow = rms.RMSShadow.__new__(rms.RMSShadow)
    shadow.layers, shadow.rope, shadow.head = original.layers, original.rope, original.head
    shadow.norm = InventedRMSNorm((1.1, 0.55, 2., 0.1))
    shadow.recompute = False
    artificial_parent = secant.ComponentShadow.__new__(secant.ComponentShadow)
    artificial_parent.layers, artificial_parent.rope = shadow.layers, shadow.rope
    artificial_parent.head, artificial_parent.norm = shadow.head, shadow.norm
    artificial_parent.recompute = False
    return shadow, artificial_parent, boundary, tuple(loc), path


class RMSAssayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_fixed_language_head_and_independent_analytical_terms(self):
        norm = InventedRMSNorm((1.25, .5))
        weight = torch.tensor([[2., 0.], [0., 1.]])
        target = torch.tensor([0])

        def one(value):
            value = torch.tensor([value], dtype=torch.float32)
            normalized = norm(value)
            logits = normalized @ weight.T
            logp = torch.log_softmax(logits.double(), dim=-1)[0, :1]
            score = secant.score_components(logits, logp, target)
            return rms.projected_readout(value, normalized, weight, norm.weight, target, logits, norm.variance_epsilon, score)

        stock = one((1, 0))
        only_scale = rms.response(stock, one((1, 1)))
        self.assertEqual(only_scale["fixed_stock_denominator"], 0.)
        self.assertAlmostEqual(only_scale["changing_denominator"], 2.5*(1/1.25**.5-1/.75**.5), places=13)
        only_project = rms.response(stock, one((0, 1)))
        self.assertEqual(only_project["changing_denominator"], 0.)
        self.assertAlmostEqual(only_project["fixed_stock_denominator"], -2.5/.75**.5, places=13)
        self.assertAlmostEqual(sum(only_project[k] for k in rms.COMPONENTS[1:]), only_project["gold_logit"], places=14)
        self.assertAlmostEqual(sum(only_scale[k] for k in rms.COMPONENTS[1:]), only_scale["gold_logit"], places=14)

    def test_exact_stock_and_all_old_scales_with_hooks_removed(self):
        shadow, original, boundary, positions, path = assay()
        old_stock = original.components(boundary, boundary.stock.float(), stock_anchor=True)
        stock = rms.stock_readout(shadow, boundary, commitment(old_stock.words), commitment, old_stock.scores)
        assert same_words(stock.exact_score.words, old_stock.words)
        indices = torch.tensor(positions)
        for tick in rms.TICKS[1:]:
            old = {"tick": tick, "endpoint_components": {"stock": old_stock.scores}}
            for name, word_bank in zip(secant.SIGNS, path.banks(tick), strict=True):
                adjusted = secant.splice_fp32(boundary.stock.float(), indices, word_bank)
                old["endpoint_components"][name] = original.components(boundary, adjusted).scores
            replay = rms.trace_tick(shadow, boundary, positions, path, stock, old)
            for name in secant.SIGNS:
                self.assertAlmostEqual(replay["arms"][name]["gold_logit"],
                                       old["endpoint_components"][name]["gold_logit"]-old_stock.scores["gold_logit"], places=14)
            changed = deepcopy(old)
            changed["endpoint_components"]["plus"]["logsumexp"] += 0.01
            with self.assertRaisesRegex(ValueError, "archived likelihood or component mean"):
                rms.trace_tick(shadow, boundary, positions, path, stock, changed)
        self.assertFalse(shadow.head._forward_hooks)
        self.assertFalse(shadow.norm._forward_hooks)

    def test_changed_normalization_rule_or_weight_shape_fails_closed(self):
        shadow, _, boundary, _, _ = assay()
        shadow.norm.register_forward_hook(lambda *ignored: None)
        with self.assertRaisesRegex(ValueError, "preexisting hook"):
            shadow.readout(boundary, boundary.stock.float())

        shadow, _, boundary, _, _ = assay()

        class OtherTransform(InventedRMSNorm):
            def forward(self, hidden):
                return 0.9*super().forward(hidden)

        shadow.norm = OtherTransform((1.1, 0.55, 2., 0.1))
        with self.assertRaisesRegex(ValueError, "registered RMS formula"):
            shadow.readout(boundary, boundary.stock.float())
        self.assertFalse(shadow.head._forward_hooks)
        self.assertFalse(shadow.norm._forward_hooks)

    def test_scales_layout_pairing_and_primary_family_bootstrap(self):
        def response(tick, sign, amount):
            t = tick/256
            core = ((3.-2.5*t), (.5 + .5*t), .01, -.01)
            values = [t*sign*amount*y for y in core]
            return dict(zip(rms.COMPONENTS, (sum(values), *values), strict=True))

        def cell(id_and_width):
            return {**id_and_width, "cells": {
                arm: {bank: {host: [{"tick": tick, "arms": {
                    sign: response(tick, side, a*b*h) for sign, side in zip(secant.SIGNS, (1, -1), strict=True)
                }} for tick in rms.TICKS[1:]] for host, h in zip(secant.HOSTS, (1, 2), strict=True)}
                      for bank, b in zip(secant.BANKS, (1, .25), strict=True)}
                for arm, a in zip(secant.ARMS, (3, 1, .5), strict=True)}}

        roster = [{"id": sha256(f"generated:{i}".encode()).hexdigest(), "width": 3800 if i < 8 else 7000}
                  for i in range(16)]
        fits = dict.fromkeys(grade.stats.SEEDS, [cell(item) for item in roster])
        report = grade.reduce_complete(roster, fits)
        factor = (1.-1/256)*2*1.5
        primary = report["W_full_minus_span_primary_bend"]
        expected = (-2.*factor, -2.5*factor, .5*factor)
        for role, amount in zip(grade.PRIMARY, expected, strict=True):
            self.assertAlmostEqual(primary[role]["mean"], amount, places=13)
            for limit in primary[role]["simultaneous_paired_ci95"]:
                self.assertAlmostEqual(limit, amount, places=13)
        control = report["full_minus_span"]["C"]["256"]["change_from_1_over_256"]["gold_logit"]
        self.assertAlmostEqual(control["mean"], expected[0]/4, places=13)
        self.assertNotIn(roster[0]["id"], json.dumps(report, allow_nan=False))
        self.assertFalse(report["fresh_role_authorized"])

        def old_shape(per_bank):
            return {bank: {tick: {"odd": {"gold_logit_per_unit_t": row["by_component"]["gold_logit"]}}
                           for tick, row in entries.items()} for bank, entries in per_bank.items()}

        old = deepcopy({"by_arm": {arm: old_shape(rows) for arm, rows in report["by_arm"].items()},
                        "full_minus_span": old_shape(report["full_minus_span"])})
        grade.aggregate_parity(report, old)
        old["full_minus_span"]["C"]["128"]["odd"]["gold_logit_per_unit_t"]["by_fit"]["731211"] += .01
        with self.assertRaisesRegex(ValueError, "do not match the prior aggregate"):
            grade.aggregate_parity(report, old)

        changed = deepcopy(fits)
        changed[grade.stats.SEEDS[0]][0]["cells"][secant.ARMS[0]]["W"][secant.HOSTS[0]][0]["arms"]["plus"]["norm_rounding"] += .1
        with self.assertRaisesRegex(ValueError, "do not close"):
            grade.reduce_complete(roster, changed)


if __name__ == "__main__":
    unittest.main()
