"""Generated CPU fixtures for the stock live-token observer and exact rank counts."""

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


SCRIPTS = Path(__file__).resolve().parents[2]
if (SCRIPTS / "kam_live_token_factorial.py").is_file():
    sys.path[:0] = [str(SCRIPTS), str(SCRIPTS.parent)]

from kam_live_token_factorial import LiveTokenAdapter
from native_scores import HEADS, LAYERS, NativeScoreCapture, auc_twice_counts, verify_option_logits


def same_words(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def reject(action, kind, expected):
    try:
        action()
    except kind as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("malformed observation was accepted")


def synthetic_adapters(arm, legal):
    modules = nn.ModuleList()
    for index in LAYERS:
        adapter = LiveTokenAdapter(24, arm, 817231 + index).eval().bfloat16()
        adapter.query_out.weight.copy_(torch.randn_like(adapter.query_out.weight) * 0.375)
        adapter.up.weight.copy_(torch.randn_like(adapter.up.weight) * 0.25)
        adapter.mask = legal
        modules.append(adapter)
    return modules


def direct_final_scores(adapter, hidden, legal):
    """Recompute the generated native reference with the original physical matrix shape."""
    z = adapter.down(F.rms_norm(hidden, (hidden.size(-1),)))
    q, k, _ = adapter.qkv(z).chunk(3, dim=-1)
    branch = adapter.query_in(z)
    q = q + adapter.query_out(F.silu(branch) if bool(adapter.silu) else branch)
    q = q.unflatten(-1, (HEADS, q.size(-1) // HEADS)).transpose(1, 2)
    k = k.unflatten(-1, (HEADS, k.size(-1) // HEADS)).transpose(1, 2)
    positions = torch.arange(hidden.size(1))
    causal = positions[:, None] >= positions[None, :]
    allowed = causal & legal[:, None, None, :]
    with torch.autocast("cpu", enabled=False):
        raw = (q.float() @ k.float().transpose(-1, -2)) * (q.size(-1) ** -0.5)
        return raw.masked_fill(~allowed, -torch.inf)[:, :, -1, :]


def check_generated_forward(arm, *, ties, width=9):
    lengths = (width, width // 2 + 1, 2 if width > 3 else 1)
    legal = torch.arange(width)[None, :] >= width - torch.tensor(lengths)[:, None]
    adapters = synthetic_adapters(arm, legal)
    if ties:
        x = torch.zeros((3, width, 24), dtype=torch.bfloat16)
    else:
        x = torch.randn((3, width, 24)).bfloat16()
    projection = nn.Linear(24, 2, bias=False).eval().bfloat16()
    weights = [{k: v.clone() for k, v in adapter.state_dict().items()} for adapter in adapters]
    reference = x
    native_outputs, independent_scores = [], []
    for adapter in adapters:
        independent_scores.append(direct_final_scores(adapter, reference, legal))
        reference = adapter(reference)
        native_outputs.append(reference)
    plain = projection(reference[:, -1]).float()

    capture = NativeScoreCapture(adapters)
    with capture.installed(legal):
        live = x
        for i, adapter in enumerate(adapters):
            live = adapter(live)
            assert same_words(live, native_outputs[i])
        observed = projection(live[:, -1]).float()
    verify_option_logits(plain, observed)
    tape = capture.last
    assert tape is not None and capture.calls == (1, 1, 1, 1)
    assert tape.width == width and tape.left_padding.tolist() == [width - length for length in lengths]
    assert tape.scores.shape == (3, len(LAYERS), HEADS, width) and tape.scores.dtype == torch.float32
    budget = min(4, width)
    assert tape.top_indices.shape == (3, len(LAYERS), HEADS, budget) and tape.top_indices.dtype == torch.long
    assert torch.equal(tape.legal_keys, legal) and tape.legal_keys.data_ptr() != legal.data_ptr()
    assert same_words(tape.scores, torch.stack(independent_scores, dim=1))
    assert same_words(tape.top_indices, tape.scores.topk(budget).indices)
    real = legal[:, None, None, :].expand_as(tape.scores)
    assert torch.equal(torch.isfinite(tape.scores), real)
    if ties:
        assert torch.equal(tape.scores[real], torch.zeros_like(tape.scores[real]))
        assert auc_twice_counts(tape.scores[0, 0, 1, :2], tape.scores[0, 0, 1, 2:5]) == (6, 12)
    else:
        assert not same_words(tape.scores[:, 0, :, :], tape.scores[:, 1, :, :])
    for adapter, original in zip(adapters, weights, strict=True):
        assert not adapter._forward_pre_hooks and not adapter._forward_hooks
        assert all(same_words(tensor, original[name]) for name, tensor in adapter.state_dict().items())


class MalformedNative(nn.Module):
    def __init__(self, legal, defect):
        super().__init__()
        self.sparse = True
        self.cache_enabled = False
        self.cache = None
        self.mask = legal
        self.defect = defect

    def forward(self, hidden):
        batch, width = self.mask.shape
        heads = 3 if self.defect == "shape" else HEADS
        dtype = torch.bfloat16 if self.defect == "precision" else torch.float32
        causal = torch.arange(width)[:, None] >= torch.arange(width)[None, :]
        legal = causal & self.mask[:, None, None, :]
        if self.defect == "illegal key":
            legal = causal
        scores = torch.ones((batch, heads, width, width), dtype=dtype).masked_fill(~legal, -torch.inf)
        scores.topk(4)
        if self.defect == "duplicate":
            scores.topk(4)
        if self.defect != "missing route":
            scores.masked_fill(~legal, -torch.inf)
        return hidden


def check_failure_modes():
    good = torch.ones((1, 6), dtype=torch.bool)
    x = torch.randn((1, 6, 24)).bfloat16()
    adapters = synthetic_adapters("top4-linear", good)
    capture = NativeScoreCapture(adapters)

    def one_pass(legal, sites):
        with capture.installed(legal):
            h = x
            for site in sites:
                h = adapters[site](h)

    invalid_masks = (
        good.float(),
        torch.tensor([[True, True, True, False, False, False]]),
        torch.tensor([[False, True, False, True, True, True]]),
        torch.zeros_like(good),
        torch.empty((0, 6), dtype=torch.bool),
    )
    for mask in invalid_masks:
        reject(lambda: one_pass(mask, (0, 1, 2, 3)), ValueError, "left-padded")
    reject(lambda: one_pass(good[:, :5], (0, 1, 2, 3)), ValueError, "physical key mask")
    reject(lambda: one_pass(good, (0, 1, 2)), RuntimeError, "every adapter site")
    assert capture.last is None and capture.calls == (0, 0, 0, 0)
    reject(lambda: one_pass(good, (0, 1, 1, 2, 3)), RuntimeError, "out of layer order")
    reject(lambda: one_pass(good, (0, 2, 1, 3)), RuntimeError, "out of layer order")
    for adapter in adapters:
        assert not adapter._forward_pre_hooks and not adapter._forward_hooks
    adapters[0].mask = torch.tensor([[False, True, True, True, True, True]])
    reject(lambda: one_pass(good, (0, 1, 2, 3)), ValueError, "differs from the declared")
    adapters[0].mask = None
    adapters[0].cache_enabled = True
    reject(lambda: one_pass(good, (0, 1, 2, 3)), ValueError, "uncached prefill")
    adapters[0].cache_enabled = False
    one_pass(good, (0, 1, 2, 3))
    assert capture.last is not None

    for defect, kind, expected in (
        ("shape", ValueError, "FP32 top-four"),
        ("precision", ValueError, "FP32 top-four"),
        ("duplicate", RuntimeError, "more than one native top-k"),
        ("missing route", RuntimeError, "were not both observed"),
        ("wrong route", ValueError, "routed score words"),
        ("illegal key", ValueError, "legal support"),
    ):
        mask = (torch.tensor([[False, False, True, True, True, True]])
                if defect == "illegal key" else good)
        wrong = MalformedNative(mask, defect)
        broken = NativeScoreCapture([wrong, *list(adapters)[1:]])

        def broken_forward():
            with broken.installed(mask):
                wrong(x)

        reject(broken_forward, kind, expected)
        assert broken.last is None and not wrong._forward_pre_hooks and not wrong._forward_hooks

    options = torch.tensor([[0., 1.]])
    flipped_zero = torch.tensor([[-0., 1.]])
    assert torch.equal(options, flipped_zero)
    reject(lambda: verify_option_logits(options, flipped_zero), ValueError, "raw option logits")


def check_rank_counts():
    gold = torch.tensor([3., 1., 0., -0.])
    foil = torch.tensor([1., 1., -1., 0., 9.])
    numerator = sum(2 * (x > y) + (x == y) for x in gold.tolist() for y in foil.tolist())
    assert auc_twice_counts(gold, foil) == (numerator, 40)
    assert auc_twice_counts(foil, gold) == (40 - numerator, 40)
    assert auc_twice_counts(torch.ones(4), torch.ones(3)) == (12, 24)
    assert auc_twice_counts(torch.tensor([-2, -2]), torch.tensor([0, 1])) == (0, 8)
    assert auc_twice_counts(torch.tensor([2, 2]), torch.tensor([0, 1])) == (8, 8)
    assert auc_twice_counts(gold.double(), foil.double()) == (numerator, 40)
    for malformed in (torch.tensor([]), torch.tensor([float("nan")]), torch.tensor([float("inf")]), gold[None, :]):
        reject(lambda: auc_twice_counts(malformed, foil), ValueError, "finite score vectors")


if __name__ == "__main__":
    torch.manual_seed(817239)
    torch.set_num_threads(1)
    with torch.inference_mode():
        check_generated_forward("top4-linear", ties=False)
        check_generated_forward("top4-silu", ties=False)
        check_generated_forward("top4-silu", ties=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            check_generated_forward("top4-silu", ties=False, width=3)
        check_failure_modes()
        check_rank_counts()
    print("Generated CPU native four-layer FP32 scores, BF16 routing, parity and exact rank counts passed.")
