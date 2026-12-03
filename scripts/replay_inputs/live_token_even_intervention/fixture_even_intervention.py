"""Generated Torch checks for one-site native SiLU intervention and BF16 dose."""

import torch
from torch import nn
from torch.nn import functional as F

from even_intervention import EvenIntervention, same_words


class GeneratedReader(nn.Module):
    """A small CPU copy of the registered explicit score/value path."""

    def __init__(self):
        super().__init__()
        self.down = nn.Linear(24, 16, bias=False, dtype=torch.bfloat16)
        self.qkv = nn.Linear(16, 48, bias=False, dtype=torch.bfloat16)
        self.query_in = nn.Linear(16, 8, bias=False, dtype=torch.bfloat16)
        self.query_out = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
        self.out = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.up = nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
        self.register_buffer("silu", torch.tensor(True), persistent=False)
        self.register_buffer("sparse", torch.tensor(True), persistent=False)

    def forward(self, x, *, direct=None):
        z = self.down(F.rms_norm(x, (x.shape[-1],)))
        q, k, v = self.qkv(z).chunk(3, dim=-1)
        a = self.query_in(z)
        stock = torch.where(self.silu, F.silu(a), a)
        activated = a * 0.5 if direct == "odd" else (
            (2 * stock.float() - (a * 0.5).float()).to(stock.dtype) if direct == "amplify" else stock)
        q = q + self.query_out(activated)
        self.q, self.k, self.v = q, k, v
        q, k, v = (part.unflatten(-1, (4, 4)).transpose(1, 2) for part in (q, k, v))
        steps = torch.arange(q.size(-2), device=q.device)
        causal = steps[:, None] >= steps[None, :]
        scores = (q.float() @ k.float().transpose(-1, -2)) / 2
        scores = scores.masked_fill(~causal, -torch.inf)
        _, indices = scores.topk(4, dim=-1)
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
        scores = scores.masked_fill(~(causal & selected), -torch.inf)
        value = (scores.softmax(-1) @ v.float()).to(q.dtype)
        return x + self.up(self.out(value.transpose(1, 2).reshape_as(z))).to(x.dtype)


@torch.inference_mode()
def check():
    torch.manual_seed(510116)
    adapter = GeneratedReader().eval()
    inputs = torch.randn(2, 10, 24).bfloat16() * 2
    state = {key: value.clone() for key, value in adapter.state_dict().items()}
    stock = adapter(inputs)
    q0, k0, v0 = (value.clone() for value in (adapter.q, adapter.k, adapter.v))
    expected = {mode: adapter(inputs, direct=mode) for mode in ("odd", "amplify")}

    seen = []
    with EvenIntervention(adapter, mode="stock", on_audit=seen.append).installed() as hook:
        assert same_words(adapter(inputs), stock)
        assert same_words(adapter.q, q0)
        assert hook.calls == 1 and hook.last_audit["query"]["issued_from_stock_l2"] == 0
    assert len(seen) == 1

    for mode, polarity in (("odd", -1), ("amplify", 1)):
        with EvenIntervention(adapter, mode=mode).installed() as hook:
            issued = adapter(inputs)
            assert same_words(issued, expected[mode])
            assert same_words(adapter.k, k0) and same_words(adapter.v, v0)
            assert hook.last_audit["query"]["cosine_to_even_direction"] * polarity > .97
            assert abs(hook.last_audit["query"]["relative_l2"] - 1) < .1
            audited = hook.last_audit
        with EvenIntervention(adapter, mode=mode, audit=False).installed() as hook:
            assert same_words(adapter(inputs), issued)
            assert hook.calls == 1 and hook.last_audit is None
        assert audited["activation"]["elements"] == 2 * 10 * 8

    with EvenIntervention(adapter, mode="odd", query_rows=(-1,)).installed() as hook:
        result = adapter(inputs)
        assert same_words(result[:, :-1], stock[:, :-1])
        assert same_words(result[:, -1], expected["odd"][:, -1])
        assert hook.last_audit["unselected_activation_words_exact"]
        assert hook.last_audit["query_rows_per_presentation"] == 1
    try:
        with EvenIntervention(adapter, mode="odd", query_rows=(100,)).installed():
            adapter(inputs)
    except ValueError:
        pass
    else:
        raise AssertionError("an out-of-range intervention row was accepted")

    assert same_words(adapter(inputs), stock)
    assert all(same_words(spec, adapter.state_dict()[key]) for key, spec in state.items())
    assert bool(adapter.silu) and bool(adapter.sparse)
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for module in (adapter.query_in, adapter.query_out, adapter.qkv))
    print("Generated BF16 stock/odd/amplify parity, unchanged K/V and rows, dose and hook cleanup passed.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
