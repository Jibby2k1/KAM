"""Invented learners, arithmetic mutation, sharp box and observational controls."""

from itertools import product
from pathlib import Path
import unittest

import torch

from decompose_adamw_step import (
    ETA, WEIGHT_DECAY, certificate, clone_fp32, native_update, original_module, recorder_factory,
    same_words, snapshot_slot, verify_optimizer, verify_runtime,
)


LEGACY = Path(__file__).resolve().parent.parent / "replay_adamw.py"
TEACHER = torch.tensor([[.6, .8], [0., 0.]], dtype=torch.float64)


class Toy(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        fp32 = torch.float32
        if arm == "direct_matrix":
            self.matrix = torch.nn.Parameter(torch.tensor([[.22, -.5], [.7, .13]], dtype=fp32))
        else:
            learn = arm == "full"
            self.left = torch.nn.Parameter(torch.tensor([[.1, -.2], [.6, .4]], dtype=fp32), requires_grad=learn)
            self.right = torch.nn.Parameter(torch.tensor([[.4, .2], [-.6, .3]], dtype=fp32), requires_grad=learn)
            self.out = torch.nn.Parameter(torch.tensor([.15, -.26], dtype=fp32))

    def cost(self, step):
        if hasattr(self, "matrix"):
            effective = self.matrix
        else:
            effective = self.left.T @ (self.out[:, None] * self.right)
        target = torch.tensor([[.25 + .03 * step, .25], [-.49, -.12 * step]], dtype=effective.dtype)
        return (effective - target).square().mean()


def optim(model, **kwargs):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                             lr=ETA, weight_decay=WEIGHT_DECAY, **kwargs)


class OptimizerDiagnostic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        verify_runtime()
        cls.legacy = original_module(LEGACY)

    def test_all_arms_and_passive_observer_leave_native_words_exact(self):
        for arm, count in (("full", 3), ("frozen_factors", 1), ("direct_matrix", 1)):
            with self.subTest(arm=arm):
                a, b = Toy(arm), Toy(arm)
                ao, bo = optim(a), optim(b)
                rows = []
                observer = recorder_factory(self.legacy, TEACHER, rows, first=1, last=8)(a, ao)
                try:
                    for step in range(8):
                        for model, opt in ((a, ao), (b, bo)):
                            opt.zero_grad(set_to_none=True)
                            model.cost(step).backward()
                            opt.step()
                        observer.consume()
                        self.legacy.match_state(a.state_dict(), b.state_dict())
                        for name, p in a.named_parameters():
                            q = dict(b.named_parameters())[name]
                            if p.requires_grad:
                                for kind in ("step", "exp_avg", "exp_avg_sq"):
                                    self.assertTrue(same_words(ao.state[p][kind], bo.state[q][kind]))
                    self.assertEqual(len(rows), 8)
                    first = rows[0]["teacher_projection"]
                    self.assertLess(abs(first["first_moment_substitution"]), 2e-8)
                    self.assertTrue(any(abs(r["teacher_projection"]["first_moment_substitution"]) > 1e-8
                                        for r in rows[1:]))
                    for row in rows:
                        self.assertEqual(row["checks"]["native_active_buffers_reconstructed"], count)
                        terms = row["teacher_projection"]
                        predicted = sum(terms[name] for name in (
                            "diagonal_current", "first_moment_substitution", "weight_decay", "arithmetic_remainder"))
                        self.assertAlmostEqual(terms["realized_first_order"], predicted, places=15)
                        if arm != "full":
                            self.assertAlmostEqual(terms["finite_excess"], 0., places=15)
                        self.assertLess(row["train_work"]["diagonal"], 0.)
                        self.assertLess(row["train_work"]["raw"], 0.)
                finally:
                    observer.close()
                self.assertFalse(ao._optimizer_step_pre_hooks)
                self.assertFalse(ao._optimizer_step_post_hooks)

    def test_exact_native_reconstruction_rejects_wrong_parameter_or_moment_word(self):
        model = Toy("direct_matrix")
        opt = optim(model)
        p = model.matrix
        before = clone_fp32(p)
        prior = snapshot_slot(opt, p, 0, allow_empty=True)
        model.cost(1).backward()
        gradient = clone_fp32(p.grad)
        opt.step()
        moments = snapshot_slot(opt, p, 1)
        after = clone_fp32(p)
        native_update(before, gradient, prior, moments, after, 1)
        corrupted = after.clone()
        corrupted[0, 0] = torch.nextafter(corrupted[0, 0], torch.tensor(float("inf")))
        with self.assertRaisesRegex(ValueError, "do not reproduce post-step"):
            native_update(before, gradient, prior, moments, corrupted, 1)
        bad_moments = {k: v.clone() for k, v in moments.items()}
        bad_moments["exp_avg_sq"][0, 0] *= 2.
        with self.assertRaisesRegex(ValueError, "moment words"):
            native_update(before, gradient, prior, bad_moments, after, 1)
        with self.assertRaisesRegex(ValueError, "moment shape, stride, nonnegativity or counter"):
            snapshot_slot(opt, p, 2)

    def test_unexpected_native_optimizer_configuration_rejected(self):
        model = Toy("direct_matrix")
        with self.assertRaisesRegex(ValueError, "optimizer group differs"):
            verify_optimizer(model, optim(model, foreach=True))
        with self.assertRaisesRegex(ValueError, "optimizer group differs"):
            verify_optimizer(model, optim(model, amsgrad=True))

    def test_closed_form_box_matches_all_vertices(self):
        for v, expected in (([2., -1.], "strictly_positive"), ([2., -1.75], "both_strict_signs"),
                            ([-3., .2], "strictly_negative"), ([5., -3.], "boundary_or_numerically_unresolved"),
                            ([0., 0.], "boundary_or_numerically_unresolved")):
            with self.subTest(v=v):
                out = certificate(v)
                extremes = [sum(scale * c for scale, c in zip(scales, v, strict=True))
                            for scales in product((.75, 1.25), repeat=len(v))]
                self.assertAlmostEqual(out["lower"], min(extremes))
                self.assertAlmostEqual(out["upper"], max(extremes))
                self.assertEqual(out["robust"], expected)
        self.assertEqual(certificate([2., -3.])["nominal"], "negative")
        self.assertEqual(certificate([2., -.3])["nominal"], "positive")


if __name__ == "__main__":
    unittest.main()
