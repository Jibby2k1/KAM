"""Verify the native stock-only head Gram worker on invented CPU/BF16 inputs."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F


ORACLE = Path(__file__).resolve().parents[1]
sys.path.extend(str(ORACLE / name) for name in (
    "wikisql_band_source_specificity", "wikisql_layer_band_development", "wikisql_edge_bundle",
    "wikisql_circuit_geometry", "wikisql_fallback", "wikisql_residual_patch",
))
sys.path.append(str(ORACLE.parent / "wikisql_held_edge_source"))

from edge_read import same_words, zero_senders
from native_intervene import exact_logits, raw_margins
import run_head_geometry as worker


def native(module, q, k, v, mask, *, dropout, scaling):
    assert module.is_causal and mask is None and dropout == 0.
    result = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
    return result.transpose(1, 2).contiguous(), None


def explicit_geometry(stock, zero, indicator, weight, receiver):
    delta = stock[:, receiver:].double() - zero[:, receiver:].double()
    heads = stock.shape[2]
    energies = torch.zeros(heads, dtype=torch.float64)
    pre, post = (torch.zeros(heads, heads, dtype=torch.float64) for _ in range(2))
    for h in range(heads):
        for k in range(heads):
            isolated = torch.zeros_like(delta)
            isolated[:, :, h] = delta[:, :, h]
            if h != k:
                isolated[:, :, k] = delta[:, :, k]
            flat = isolated.flatten(2)
            projected = F.linear(flat, weight.double())
            pre[h, k] = torch.linalg.vector_norm(flat, dim=-1).mean()
            post[h, k] = torch.linalg.vector_norm(projected, dim=-1).mean()
            if h == k:
                energies[h] = projected.square().sum(-1).mean()
    return energies, indicator[:, receiver:, :, 0].double().mean((0, 1)), pre, post


def check_gram():
    generator = torch.Generator().manual_seed(901231)
    width, heads, dim, receiver = 13, 4, 8, 7
    q = torch.randn(2, heads, width, dim, generator=generator, dtype=torch.bfloat16)
    k = torch.randn(2, 2, width, dim, generator=generator, dtype=torch.bfloat16)
    v = torch.randn(2, width, 2, dim, generator=generator, dtype=torch.bfloat16).transpose(1, 2)
    weight = torch.randn(15, heads * dim, generator=generator, dtype=torch.bfloat16)
    selected = (1, 2, 5, 6)
    module = SimpleNamespace(is_causal=True)

    def read(values):
        return native(module, q, k, values, None, dropout=0., scaling=dim**-.5)[0]

    stock, zero = read(v), read(zero_senders(v, selected))
    columns = worker.stock_mass.indicator_columns(width, (selected,), device=v.device, dtype=v.dtype)
    indicator = read(worker.stock_mass.indicator_values(v, columns))
    explicit = explicit_geometry(stock, zero, indicator, weight, receiver)
    bank = worker.output_columns(weight, heads, dim)
    for chunk in (1, 5, 64):
        actual = worker.row_geometry(stock, zero, indicator, bank, receiver, row_chunk=chunk)
        for pair_norm in actual[2:]:
            assert torch.equal(pair_norm, pair_norm.transpose(-1, -2))
            assert same_words(pair_norm, pair_norm.transpose(-1, -2))
        for measured, expected in zip(actual, explicit, strict=True):
            torch.testing.assert_close(measured, expected, rtol=3e-14, atol=3e-14)
    causal = torch.arange(width)[None, :] <= torch.arange(width)[:, None]
    key_by_head = k.double().repeat_interleave(heads // k.size(1), dim=1)
    scores = ((q.double() @ key_by_head.transpose(-1, -2)) * dim**-.5).masked_fill(~causal, -torch.inf)
    analytic_mass = scores.softmax(-1)[..., list(selected)].sum(-1).mean(dim=(0, 2))
    represented_all = indicator[..., 0].double().mean(dim=(0, 1))
    torch.testing.assert_close(represented_all, analytic_mass, rtol=0., atol=.002)
    mixed = (stock[:, receiver:].double() - zero[:, receiver:].double()).mean(dim=(0, 1))
    assert not torch.allclose(torch.linalg.vector_norm(mixed, dim=-1), actual[2].diagonal())


def check_cancellation():
    # Equal pre-O head changes can cancel exactly when their O columns oppose.
    stock = torch.ones(2, 4, 2, 1, dtype=torch.bfloat16)
    stock[:, :2] *= 9
    zero = torch.zeros_like(stock)
    weight = torch.tensor([[3., -3.], [4., -4.]], dtype=torch.bfloat16)
    geometry = worker.row_geometry(stock, zero, zero, worker.output_columns(weight, 2, 1), 2)
    assert geometry[0].tolist() == [25., 25.]
    assert geometry[2].diagonal().tolist() == [1., 1.]
    assert geometry[2][0, 1] == 2.**.5
    assert geometry[3].tolist() == [[5., 0.], [0., 5.]]


class GeneratedAttention:
    def __init__(self, model):
        self.original = native
        self.hooked = False

    @contextmanager
    def installed(self):
        assert not self.hooked
        self.hooked = True
        try:
            yield
        finally:
            self.hooked = False


def cases_for_fixture():
    cases = []
    for index, width in enumerate((13, 17)):
        worlds = []
        for world in range(3):
            tokens = list(range(2 + world, 2 + world + width))
            worlds.append([tokens, [*tokens[:-2], tokens[-1], tokens[-2]]])
        cases.append({"id": f"invented-{index}", "width": width, "receiver": 9, "worlds": worlds,
                      "anchor": [1, 3], "evidence": [5, 6] if index else [],
                      "backgrounds": [], "match_status": "insufficient_pool" if index else "empty_nonanchor"})
    return cases


def reject(call, message):
    try:
        call()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("inadmissible provenance or native parity was accepted")


def check_stock():
    layout = (4, 2, 8)
    heads, key_heads, dim = layout
    hook = worker.attention_type(GeneratedAttention, head_layout=layout)(None)
    generator = torch.Generator().manual_seed(901232)
    cases = cases_for_fixture()
    modules = []
    for index in range(32):
        o_proj = torch.nn.Linear(heads * dim, 12, bias=False, dtype=torch.bfloat16)
        o_proj.weight.copy_(torch.randn(o_proj.weight.shape, generator=generator, dtype=torch.bfloat16) * .18)
        modules.append(SimpleNamespace(layer_idx=index, is_causal=True, o_proj=o_proj))
    by_width = {case["width"]: [tuple(
        torch.randn(2, case["width"], count, dim, generator=generator, dtype=torch.bfloat16).transpose(1, 2)
        for count in (heads, key_heads, key_heads)
    ) for _ in modules] for case in cases}

    def infer(tokens, mask):
        assert mask.all()
        width = tokens.size(1)
        carry = (tokens.double() / 40).bfloat16()[:, None, :, None]
        for module, (q, k, values) in zip(modules, by_width[width], strict=True):
            q = q + carry
            if hook.hooked:
                output, aux = hook.forward(module, q, k, values, None, scaling=.3535533905932738)
            else:
                output, aux = native(module, q, k, values, None, dropout=0., scaling=.3535533905932738)
            assert aux is None
            issued = module.o_proj(output.reshape(2, width, heads * dim))
            carry = issued.mean(-1)[:, None, :, None]
        return issued[:, -1, :2].float()

    assert worker.sender_positions(cases[0]) == (1, 3)
    assert worker.sender_positions(cases[1]) == (1, 3, 5, 6)
    _, prior = worker.stock_mass.held.clean_reference(cases, infer, raw_margins, nullcontext, "cpu")
    margin = worker.stock_mass.development.signed_margin_words
    history = [[margin(pair) for pair in row["worlds"]] for row in prior]

    no_profiles = worker.score(cases, history, infer, hook, raw_margins, exact_logits, nullcontext, "cpu", canary=True)
    assert no_profiles is None and not hook.hooked
    all_cases = worker.score(cases, history, infer, hook, raw_margins, exact_logits, nullcontext, "cpu", canary=False)
    assert set(all_cases) == set(worker.FIELDS)
    first, second = [worker.score([case], [record], infer, hook, raw_margins, exact_logits, nullcontext, "cpu",
                                  canary=False) for case, record in zip(cases, history, strict=True)]
    for name, shape in zip(worker.FIELDS, ((4, 4), (4, 4), (4, 4, 4), (4, 4, 4)), strict=True):
        pooled = torch.tensor(all_cases[name], dtype=torch.float64)
        assert pooled.shape == shape and pooled.isfinite().all()
        if name in ("pre_norm", "post_norm"):
            assert same_words(pooled, pooled.transpose(-1, -2))
        expected = (torch.tensor(first[name], dtype=torch.float64) + torch.tensor(second[name], dtype=torch.float64)) / 2
        assert same_words(pooled, expected)
    corrupt = deepcopy(history)
    corrupt[1][0] = margin((99., 100.))
    reject(lambda: worker.score(cases, corrupt, infer, hook, raw_margins, exact_logits, nullcontext, "cpu",
                                canary=False), "historical development fit")


def check_gate():
    fake = {"study": "kam-wikisql-held-half-confirmation-owner-grade-v1", "decision": "held_half_band_pass",
            "nominee": "9-12", "parent_band_interval": "9-16", "other_bands_closed": True, "paired_families": 48,
            "mirrors_per_world": 2, "fixed_seeds": list(worker.SEEDS), "stock_gate": {"passed": True},
            "half_band": {"passed": True, "primary": {
                "retain_minus_rotated_add_back": {"gate": {"passed": True}},
                "rotated_cut_minus_cut": {"gate": {"passed": True}},
            }}}
    worker.check_held_gate(fake)
    fake["half_band"]["primary"]["retain_minus_rotated_add_back"]["gate"]["passed"] = False
    reject(lambda: worker.check_held_gate(fake), "registered held half-band")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        check_gate()
        check_gram()
        check_cancellation()
        check_stock()
    print("Generated BF16 stock words, historic-margin rejection, exact pair Gram, cancellation and family balance passed.")
