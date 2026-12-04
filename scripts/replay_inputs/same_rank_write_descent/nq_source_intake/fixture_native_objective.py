"""Check the natural training loss and write tap without real text or a checkpoint."""

from types import SimpleNamespace
from unittest import TestCase, main

import torch
from torch import nn

from native_objective import b1_target_logits, capture_write_derivative, coefficient_step, mean_teacher_kl, view_loss
from same_rank_core import SameRankUp


class GeneratedSuffix(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Embedding(11, 4, dtype=torch.bfloat16)
        self.up = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
        self.last_words = None

    def forward(self, *, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        assert past_key_values is None and use_cache is False
        assert torch.equal(position_ids[0], torch.arange(input_ids.shape[1]))
        assert attention_mask.dtype == torch.bool and bool(attention_mask.all())
        self.last_words = input_ids.detach().clone()
        hidden = self.up(self.features(input_ids)).cumsum(dim=1)
        return SimpleNamespace(last_hidden_state=hidden, past_key_values=None)


class GeneratedReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = GeneratedSuffix()
        self.lm_head = nn.Linear(6, 11, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(vocab_size=11)


class Objective(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2147)
            self.reader = GeneratedReader().requires_grad_(False)
        self.prompt, self.targets = torch.tensor([1, 2, 3]), torch.tensor([5, 6])
        self.adapter = SimpleNamespace(mask=None)

    def read(self):
        return b1_target_logits(self.reader, self.prompt, self.targets, adapter=self.adapter)

    def test_exact_target_indices_and_mask_release(self):
        native = self.read()
        torch.testing.assert_close(self.reader.model.last_words, torch.tensor([[1, 2, 3, 5]]), rtol=0, atol=0)
        hidden = self.reader.model.up(self.reader.model.features(self.reader.model.last_words)).cumsum(dim=1)
        torch.testing.assert_close(native, self.reader.lm_head(hidden[0, 2:]), rtol=0, atol=0)
        self.assertIsNone(self.adapter.mask)

    def test_tap_matches_independent_gradients_and_forward_stock(self):
        expected_logits = self.read()
        captured = capture_write_derivative(self.reader.model.up, self.read,
                                            lambda logits: view_loss("I", logits, self.targets))
        words = self.reader.model.last_words
        expected_features = self.reader.model.features(words)[0]
        direct = self.reader.model.up(expected_features).detach().requires_grad_(True)
        ref_logits = self.reader.lm_head(direct.cumsum(dim=0)[2:])
        ref_loss = view_loss("S", ref_logits, self.targets)
        raw, = torch.autograd.grad(ref_loss, (direct,))
        torch.testing.assert_close(expected_logits, ref_logits, rtol=0, atol=0)
        torch.testing.assert_close(captured.features, expected_features, rtol=0, atol=0)
        torch.testing.assert_close(captured.covectors, raw, rtol=0, atol=0)
        self.assertEqual(captured.loss, float(ref_loss.detach()))
        self.assertTrue(all(p.grad is None for p in self.reader.parameters()))
        self.assertEqual(len(self.reader.model.up._forward_hooks), 0)

    def test_teacher_term_is_mean_kl_and_rejects_inference_tensors(self):
        stock = self.read()
        changed = stock.clone()
        changed[:, 5] += 2
        ref = torch.nn.functional.kl_div(changed.float().log_softmax(-1), stock.float().softmax(-1),
                                          reduction="batchmean")
        torch.testing.assert_close(view_loss("R", changed, self.targets, stock), ref)
        self.assertEqual(float(mean_teacher_kl(stock, stock)), 0.0)
        with torch.inference_mode():
            invalid = stock.clone()
        with self.assertRaisesRegex(ValueError, "ordinary tensor"):
            mean_teacher_kl(changed, invalid)
        with self.assertRaisesRegex(ValueError, "needs fixed untouched scores"):
            view_loss("R", changed, self.targets)

    def test_full_group_gradient_is_matched_and_partial_failures_preserve_coefficients(self):
        teacher = self.read()
        up = SameRankUp.from_linear(self.reader.model.up, torch.eye(6, dtype=torch.float64)[:, :4])
        self.reader.model.up = up

        def predict(view):
            prompt = {"I": self.prompt, "S": torch.tensor([2, 4, 3]), "R": torch.tensor([2, 5, 3])}[view]
            return b1_target_logits(self.reader, prompt, self.targets)

        losses = [view_loss(name, predict(name), self.targets, teacher if name == "R" else None)
                  for name in ("I", "S", "R")]
        expected, = torch.autograd.grad(0.5 * sum(losses), (up.coefficient,))

        def incomplete(view):
            if view == "R":
                raise ValueError("failed view")
            return predict(view)

        with self.assertRaisesRegex(ValueError, "failed view"):
            coefficient_step(up, incomplete, self.targets, teacher, rate=0.01, max_grad_norm=1e6)
        self.assertEqual(int(up.coefficient.count_nonzero()), 0)
        self.assertIsNone(up.coefficient.grad)
        result = coefficient_step(up, predict, self.targets, teacher, rate=0.01, max_grad_norm=1e6)
        self.assertEqual(set(result["loss_by_view"]), {"I", "S", "R"})
        torch.testing.assert_close(up.coefficient, -0.01 * expected, rtol=1e-6, atol=1e-8)
        self.assertTrue(all(p.grad is None for p in self.reader.parameters()))


if __name__ == "__main__":
    main()
