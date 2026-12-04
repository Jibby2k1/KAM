"""Generated stock/endpoint word anchors, FP32 interpolation and paired statistics."""

from copy import deepcopy
from hashlib import sha256
import json
import unittest

import torch
from torch import nn

from frozen_suffix import Boundary, same_words, edit_rows
import reduce_secants as grade
import secant_path as secants


def commitment(words):
    return sha256(words.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class Rope(nn.Module):
    def forward(self, value, *, position_ids):
        return torch.ones_like(value), torch.zeros_like(value)


class CubicLayer(nn.Module):
    def forward(self, hidden, **_ignored):
        return hidden + .15*hidden.square() + .2*hidden.pow(3)


def invented_shadow():
    shadow = secants.ComponentShadow.__new__(secants.ComponentShadow)
    shadow.layers = nn.ModuleList([CubicLayer()])
    shadow.norm = nn.Identity()
    shadow.rope = Rope()
    shadow.head = nn.Linear(4, 3, bias=False).requires_grad_(False)
    with torch.no_grad():
        shadow.head.weight.copy_(torch.tensor([[1.2, .2, -.3, .1], [-1.1, .3, .7, .1], [.2, .4, .1, -.6]]))
    shadow.recompute = False
    return shadow


def invented_inputs():
    shadow = invented_shadow()
    source = torch.tensor([[[0., 0., 0., 0.], [-0., .25, -.125, 1.], [1., 0., -.15, -.15]]], dtype=torch.bfloat16)
    boundary = Boundary(source, {"position_ids": torch.arange(3).unsqueeze(0)}, 1, torch.tensor([0, 1]))
    gradient_state = source.float().detach().clone().requires_grad_(True)
    covector = torch.autograd.grad(shadow.score(boundary, gradient_state).mean(), gradient_state)[0][0, [1]].detach()
    loc = [1]
    stock = boundary.stock[0, loc, :].clone()
    plus = torch.tensor([[1.25, .25, -.125, 1.25]], dtype=torch.bfloat16)
    minus = torch.tensor([[-.25, .25, .125, .75]], dtype=torch.bfloat16)
    path = secants.prepare_path(stock, {"plus": plus, "minus": minus}, covector)
    stock_words = shadow.score_native_state(boundary)
    out = secants.stock_component(shadow, boundary, commitment(stock_words), commitment)
    values = {"stock": float(stock_words.mean()), "plus": float(shadow.score_native_state(boundary, edit_rows(
        boundary.stock, loc, plus)).mean()), "minus": float(shadow.score_native_state(boundary, edit_rows(
        boundary.stock, loc, minus)).mean())}
    values.update(odd=(values["plus"]-values["minus"])/2, even=((values["plus"]-values["stock"])/2+
                                                               (values["minus"]-values["stock"])/2))
    previous = {"shadow": values, "predicted": path.vjp(plus, minus)}
    return shadow, boundary, loc, out, path, previous


class SecantTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_stock_and_unit_ends_and_near_zero_convergence(self):
        shadow, boundary, loc, stock, path, previous = invented_inputs()
        cell = secants.endpoint_cell(shadow, boundary, loc, stock, path, previous)
        points = secants.trace_cell(shadow, boundary, cell)
        self.assertEqual(tuple(point["tick"] for point in points), secants.TICKS)
        self.assertTrue(same_words(path.banks(0)[0], path.stock.float()))
        self.assertTrue(same_words(path.banks(256)[0], path.plus.float()))
        self.assertTrue(same_words(path.banks(256)[1], path.minus.float()))
        self.assertEqual(points[0]["effects"]["log_likelihood"], dict.fromkeys(secants.PARTS, 0.))
        for part in secants.PARTS:
            self.assertTrue(secants.fp64_equal(points[-1]["effects"]["log_likelihood"][part], previous["shadow"][part]))
            actual = points[1]["effects"]["log_likelihood"][part]*256
            unit = previous["predicted"][part]
            self.assertAlmostEqual(actual, unit, delta=0.005)
            self.assertGreater(abs(previous["shadow"][part]-unit), .01)
        self.assertFalse(shadow.head._forward_hooks)
        self.assertTrue(all(tensor.grad is None for tensor in shadow.head.parameters()))

    def test_midpoint_path_and_exact_unmodified_rows(self):
        shadow, boundary, loc, stock, path, previous = invented_inputs()
        cell = secants.endpoint_cell(shadow, boundary, loc, stock, path, previous)
        p1, m1 = path.banks(256)
        cp, cm = path.banks(64)
        delta = (p1.double()+m1.double())/2.-path.stock.double()
        finite_delta = (cp.double()+cm.double())/2.-path.stock.double()
        self.assertGreater(float(delta.abs().sum()), 0.)
        self.assertTrue(torch.equal(finite_delta, delta/4.))
        patched = secants.splice_fp32(boundary.stock.float(), cell.indices, cp)
        self.assertTrue(same_words(patched[:, [0, 2]], boundary.stock.float()[:, [0, 2]]))
        self.assertTrue(same_words(patched[0, [1]], cp))
        virtual = secants.trace_cell(shadow, boundary, cell)[4]
        self.assertGreater(abs(virtual["represented_vjp"]["even"]), .01)

    def test_altered_parent_score_or_covector_fails_before_intermediate_trace(self):
        shadow, boundary, loc, stock, path, previous = invented_inputs()
        with self.assertRaisesRegex(ValueError, "normalized stock"):
            secants.stock_component(shadow, boundary, "0"*64, commitment)
        invalid = deepcopy(previous)
        invalid["shadow"]["minus"] += .01
        with self.assertRaisesRegex(ValueError, "sealed original endpoint"):
            secants.endpoint_cell(shadow, boundary, loc, stock, path, invalid)
        invalid = deepcopy(previous)
        invalid["predicted"]["odd"] += .01
        with self.assertRaisesRegex(ValueError, "original represented VJP"):
            secants.endpoint_cell(shadow, boundary, loc, stock, path, invalid)
        with self.assertRaisesRegex(ValueError, "unexpected frozen secant tick"):
            path.banks(3)

    def test_fixed_paired_aggregation_and_malformed_private_tape(self):
        shadow, boundary, loc, stock, path, previous = invented_inputs()
        timeline = secants.trace_cell(shadow, boundary, secants.endpoint_cell(shadow, boundary, loc, stock, path, previous))
        roster = [{"id": sha256(f"invented:{i}".encode()).hexdigest(), "width": 4000 if i < 8 else 6000}
                  for i in range(16)]
        invented = [{**article, "cells": {arm: {bank: dict.fromkeys(secants.HOSTS, timeline) for bank in secants.BANKS}
                                         for arm in secants.ARMS}} for article in roster]
        by_fit = dict.fromkeys(grade.SEEDS, invented)
        report = grade.reduce_complete(roster, by_fit)
        self.assertTrue(all(not report[flag] for flag in ("gradient_recomputed", "held_role_opened",
                                                         "scoring_authorized_for_fresh_role")))
        self.assertEqual(report["articles_by_width"], {"2k-4k": 8, "4k-8k": 8})
        self.assertEqual(report["full_minus_span"]["W"]["1"]["odd"]
                         ["likelihood_minus_vjp_per_unit_t"]["paired_pointwise_ci95"], [0., 0.])
        self.assertNotIn(roster[0]["id"], json.dumps(report, allow_nan=False))
        altered = deepcopy(invented)
        altered[0]["cells"]["natural_x"]["C"]["sham"][1]["effects"]["log_likelihood"]["odd"] += .01
        with self.assertRaisesRegex(ValueError, "endpoint components"):
            grade.read_fit(altered, roster)


if __name__ == "__main__":
    unittest.main()
