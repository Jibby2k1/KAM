"""Generated CPU-only decoder showing telescoping and fail-closed admission."""

from copy import deepcopy
from hashlib import sha256
import json
import unittest

import torch
from torch import nn

from fixture_final_rms_bend import InventedRMSNorm
from fixture_secants import Rope, commitment
from frozen_suffix import Boundary
import final_rms_bend as rms
import reduce_upstream_cuts as grade
import residual_telescope as tape
import secant_path as secant


class InventedAttention(nn.Module):
    def forward(self, value):
        return 0.0125*torch.cumsum(value, dim=1), None


class InventedMLP(nn.Module):
    def forward(self, value):
        return value*0.019 + value.pow(2)*0.003


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = InventedAttention()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = InventedMLP()
        self.extra = 0.

    def forward(self, value, **_unused):
        written, _ = self.self_attn(value)
        first = value + written
        written = self.mlp(self.post_attention_layernorm(first))
        return (first + written) + self.extra if self.extra else first + written


def invented_shadow():
    shadow = tape.ResidualShadow.__new__(tape.ResidualShadow)
    shadow.layers = nn.ModuleList([Decoder() for _ in tape.LAYERS])
    shadow.norm = InventedRMSNorm((1.1, .5, 1., .75))
    shadow.rope = Rope()
    shadow.head = nn.Linear(4, 2, bias=False).requires_grad_(False)
    with torch.no_grad():
        shadow.head.weight.copy_(torch.tensor([[.9, -.25, 1.1, .5], [-.2, .3, .1, -.6]]))
    shadow.recompute = False
    return shadow


def invented_path():
    stock = torch.tensor([[[0.5, 0.25, -.125, 1.], [1., .125, 0., -.15], [1.25, 0.5, -.25, -1.25]]],
                         dtype=torch.bfloat16)
    boundary = Boundary(stock, {"position_ids": torch.arange(3).unsqueeze(0)}, 2, torch.tensor([0]))
    plus = torch.tensor([[1.25, .25, -.125, 1.25]], dtype=torch.bfloat16)
    minus = torch.tensor([[-.25, .25, .125, .75]], dtype=torch.bfloat16)
    path = secant.prepare_path(stock[:, [0]][0], {"plus": plus, "minus": minus}, torch.zeros((1, 4), dtype=torch.float32))
    return boundary, (0,), path


class TelescopeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_decoder_merges_and_terminal_readout_for_all_doses(self):
        shadow = invented_shadow()
        boundary, positions, path = invented_path()
        stock = shadow.readout(boundary, boundary.stock.float(), stock_anchor=True)
        anchor = tape.anchor_stock(shadow, boundary, commitment, commitment(stock.exact_score.words), stock.exact_score.scores)
        rounding_nonzero, change_nonzero = False, False
        for tick in rms.TICKS[1:]:
            prior, earlier = {"tick": tick, "arms": {}}, {"tick": tick, "endpoint_components": {"stock": stock.exact_score.scores}}
            for sign, rows in zip(secant.SIGNS, path.banks(tick), strict=True):
                merged = secant.splice_fp32(boundary.stock.float(), torch.tensor(positions), rows)
                end = shadow.readout(boundary, merged)
                prior["arms"][sign] = rms.response(stock, end)
                earlier["endpoint_components"][sign] = end.exact_score.scores
            measured = tape.trace_tick(shadow, boundary, positions, path, anchor, earlier, prior)
            for sign in secant.SIGNS:
                direct = measured["arms"][sign]
                self.assertAlmostEqual(direct["fixed_stock_denominator"], prior["arms"][sign]["fixed_stock_denominator"], places=15)
                row_sum = sum(value for group in direct["groups"].values() for value in group.values())
                self.assertAlmostEqual(row_sum, direct["fixed_stock_denominator"], places=13)
                rounding_nonzero |= any(group["attention_add_rounding"] != 0. for group in direct["groups"].values())
                change_nonzero |= abs(row_sum) > .001
        self.assertTrue(rounding_nonzero and change_nonzero)
        for layer in shadow.layers:
            self.assertFalse(layer._forward_hooks)
            self.assertFalse(layer.post_attention_layernorm._forward_pre_hooks)
        self.assertFalse(shadow.norm._forward_pre_hooks)

    def test_unregistered_add_and_direct_target_change_fail_closed(self):
        shadow = invented_shadow()
        boundary, positions, path = invented_path()
        shadow.layers[6].extra = .001
        with self.assertRaisesRegex(ValueError, "registered FP32 additions"):
            shadow.tracer(boundary, boundary.stock.float())
        self.assertFalse(shadow.layers[6]._forward_hooks)
        shadow.layers[6].extra = 0.
        original = shadow.readout(boundary, boundary.stock.float(), stock_anchor=True)
        anchor = tape.anchor_stock(shadow, boundary, commitment, commitment(original.exact_score.words), original.exact_score.scores)
        subject = boundary.stock.float().clone()
        subject[0, boundary.target_start, 0] += 1.
        end, captured = shadow.tracer(boundary, subject)
        with self.assertRaisesRegex(ValueError, "answer rows directly"):
            tape.summarize_change(captured, end, anchor, rms.response(original, end))
        changed_readout = rms.response(original, end)
        changed_readout["fixed_stock_denominator"] += 1.
        with self.assertRaisesRegex(ValueError, "did not exactly reproduce"):
            observed, state = shadow.tracer(boundary, boundary.stock.float(), stock_anchor=True)
            tape.summarize_change(state, observed, anchor, changed_readout)

    def test_fixed_reduction_axes_and_six_estimate_family(self):
        def response(tick, sign, factor):
            scaled = sign*factor*(tick/256)**2
            groups = {group: dict(zip(tape.TERMS, (i*scaled, 2*i*scaled, 0., 0.), strict=True))
                      for i, group in enumerate(tape.GROUPS, 1)}
            return {"fixed_stock_denominator": sum(x for row in groups.values() for x in row.values()), "groups": groups}

        def item(meta):
            return {**meta, "cells": {arm: {bank: {host: [
                {"tick": tick, "arms": {sign: response(tick, s, a*b*h)
                                       for sign, s in zip(secant.SIGNS, (1, -1), strict=True)}} for tick in rms.TICKS[1:]]
                for host, h in zip(secant.HOSTS, (1, 2), strict=True)}
                for bank, b in zip(secant.BANKS, (1, .25), strict=True)}
                for arm, a in zip(secant.ARMS, (3, 1, .5), strict=True)}}

        roster = [{"id": sha256(f"generated-upstream:{i}".encode()).hexdigest(), "width": 3200 if i<8 else 6800}
                  for i in range(16)]
        fits = dict.fromkeys(grade.stats.SEEDS, [item(meta) for meta in roster])
        out = grade.reduce_complete(roster, fits)
        primary = out["W_full_minus_span_primary_bend"]
        amp = (1-1/256)*2*1.5
        amounts = (3*amp, 6*amp, 9*amp, 12*amp, 10*amp, 20*amp)
        for name, target in zip(grade.PRIMARY, amounts, strict=True):
            self.assertAlmostEqual(primary[name]["mean"], target, places=13)
            for limit in primary[name]["simultaneous_paired_ci95"]:
                self.assertAlmostEqual(limit, target, places=13)
        self.assertFalse(out["fresh_role_authorized"])
        self.assertNotIn(roster[3]["id"], json.dumps(out))

        def old_shape(scope):
            return {bank: {tick: {
                old_name: {"fixed_stock_denominator": value[current_name]["terminal_projection"]}
                for old_name, current_name in (("by_component", "secant"), ("change_from_1_over_256", "bend_from_1_over_256"))
            } for tick, value in doses.items()} for bank, doses in scope.items()}

        previous = deepcopy({"by_arm": {arm: old_shape(vals) for arm, vals in out["by_arm"].items()},
                             "full_minus_span": old_shape(out["full_minus_span"])})
        grade.aggregate_parity(out, previous)
        previous["full_minus_span"]["C"]["128"]["by_component"]["fixed_stock_denominator"]["by_fit"]["731201"] += .1
        with self.assertRaisesRegex(ValueError, "does not recover"):
            grade.aggregate_parity(out, previous)
        changed = deepcopy(fits)
        bad = changed[grade.stats.SEEDS[0]][1]["cells"][secant.ARMS[0]]["W"][secant.HOSTS[0]][0]["arms"]["minus"]
        bad["groups"][tape.GROUPS[0]]["attention_add_rounding"] += 3.
        with self.assertRaisesRegex(ValueError, "fail to reconstruct"):
            grade.reduce_complete(roster, changed)


if __name__ == "__main__":
    unittest.main()
