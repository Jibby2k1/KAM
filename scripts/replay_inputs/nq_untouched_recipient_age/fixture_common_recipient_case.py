"""Invented native geometry and forward-count checks for the common recipient."""

from contextlib import nullcontext
import unittest

import torch

import common_recipient_case as experiment
from age_dose_planner import plan_age_transport
from fixture_base_span_case import BaseFixture, article, toy


def made_up_writes(stocks):
    rows = {}
    for arm in experiment.ARMS:
        rows[arm] = {}
        for age in experiment.AGES:
            groups = {}
            for group in experiment.GROUPS:
                like = stocks[group]["removed"]
                removed, sham = torch.zeros_like(like), torch.zeros_like(like)
                sham[:, 0 if age == 64 else 1] = .375 if age == 64 else .75
                groups[group] = {"removed": removed, "sham": sham}
            rows[arm][age] = groups
    return rows


class TestCommonRecipient(unittest.TestCase):
    def test_no_head_in_prefix_and_exact_words_in_all_factorial_edits(self):
        for output in ("tensor", "tuple"):
            with self.subTest(output=output):
                case = article([19, 5, 0])
                model, stack = toy(output)
                args = (model, stack, nullcontext, case, 0)
                stocks = experiment.base_banks(*args, device="cpu", hidden=8)
                self.assertEqual(model.model.events, [])
                plan = plan_age_transport(stocks, made_up_writes(stocks))
                self.assertTrue(plan.passed and plan.base_high_passed)
                result = experiment.score_case(*args, stocks, plan, canary=True, device="cpu", hidden=8)
                self.assertEqual(set(result), {"id", "stock", "arms", "base"})
                self.assertEqual(len(model.model.events), 50)
                self.assertEqual(set(result["arms"]["top4-linear"]["64"]), {"low", "high"})
                BaseFixture().detached(model)

    def test_wrong_passive_source_fails_before_any_treatment(self):
        case = article([19, 5, 0])
        model, stack = toy("tuple")
        args = (model, stack, nullcontext, case, 0)
        stocks = experiment.base_banks(*args, device="cpu", hidden=8)
        plan = plan_age_transport(stocks, made_up_writes(stocks))
        mutated = stocks["W"]["removed"].clone()
        mutated[0, 0] += .25
        stocks["W"]["removed"] = mutated
        with self.assertRaisesRegex(ValueError, "does not reproduce preflight base words"):
            experiment.score_case(*args, stocks, plan, device="cpu", hidden=8)
        self.assertEqual(len(model.model.events), 2)
        BaseFixture().detached(model)
