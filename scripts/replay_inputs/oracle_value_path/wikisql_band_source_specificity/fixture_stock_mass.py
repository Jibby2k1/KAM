"""Verify stock-only grouped-query mass and missing-group accounting on invented operands."""

from contextlib import contextmanager, nullcontext
from itertools import combinations
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as functional
from torch.nn.attention import SDPBackend, sdpa_kernel


ORACLE = Path(__file__).resolve().parent.parent
sys.path.extend(str(ORACLE / name) for name in ("wikisql_layer_band_development", "wikisql_edge_bundle",
                "wikisql_circuit_geometry", "wikisql_fallback", "wikisql_residual_patch"))
sys.path.append(str(ORACLE.parent / "wikisql_held_edge_source"))

from edge_read import same_words
from native_intervene import raw_margins
import stock_mass as worker


def native(module, q, k, v, mask, *, dropout, scaling):
    assert module.is_causal and mask is None and dropout == 0.
    with sdpa_kernel(SDPBackend.MATH):
        result = functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
    return result.transpose(1, 2).contiguous(), None


def explicit_mass(q, k, columns, scale):
    keys = k.double().repeat_interleave(q.size(1) // k.size(1), dim=1)
    scores = (q.double() @ keys.transpose(-1, -2)) * scale
    future = torch.ones(scores.size(-1), scores.size(-1), dtype=torch.bool).triu(1)
    return (scores.masked_fill(future, -torch.inf).softmax(-1) @ columns.double()).transpose(1, 2)


def fixture_cases():
    backgrounds = [{"positions": list(pair), "total_distance": 0, "within_64": 2}
                   for pair in list(combinations(range(5, 12), 2))[:8]]
    cases = []
    for index, width in enumerate((21, 22, 23)):
        worlds = []
        for world in range(3):
            tokens = list(range(2 + world, 2 + world + width))
            worlds.append([tokens, [*tokens[:-2], tokens[-1], tokens[-2]]])
        cases.append({"id": f"{index+1:064x}", "width": width, "receiver": 12, "worlds": worlds, "anchor": [1, 2],
                      "evidence": [] if index == 1 else [3, 4], "backgrounds": backgrounds if not index else [],
                      "match_status": ("matched", "empty_nonanchor", "insufficient_pool")[index]})
    return cases


class ToyDispatch:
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


def generated_qkv(generator, width, heads):
    query, key_value, coordinates = heads
    return tuple(torch.randn(2, width, count, coordinates, generator=generator, dtype=torch.float64).transpose(1, 2)
                 for count in (query, key_value, key_value))


def compare_indicator(case):
    groups = worker.sender_groups(case)[1]
    assert len(groups) == 10
    random = torch.Generator().manual_seed(738195)
    source = generated_qkv(random, case["width"], worker.HEAD_LAYOUT)
    scale = worker.HEAD_LAYOUT[2] ** -.5
    errors = []
    for dtype in (torch.float64, torch.bfloat16):
        q, k, values = (item.to(dtype) for item in source)
        columns = worker.indicator_columns(case["width"], groups, device=values.device, dtype=values.dtype)
        probe = worker.indicator_values(values, columns)
        assert probe.stride() == values.stride()
        assert torch.equal(probe[0, 0, :, :len(groups)], columns)
        assert torch.count_nonzero(probe[..., len(groups):]) == 0
        out, _ = native(SimpleNamespace(is_causal=True), q, k, probe, None, dropout=0., scaling=scale)
        expected = explicit_mass(q, k, columns, scale)
        actual = out[..., :len(groups)].double()
        assert torch.equal(actual[:, 0], torch.zeros_like(actual[:, 0]))
        error = float((actual - expected).abs().max())
        assert error < (1e-13 if dtype == torch.float64 else torch.finfo(dtype).eps / 2)
        errors.append(error)
    return errors


def check_replay(cases):
    subset_heads = (4, 2, 16)
    generator = torch.Generator().manual_seed(738196)
    hook = worker.attention_type(ToyDispatch, head_layout=subset_heads)(None)
    operands = {item["width"]: [tuple(t.bfloat16() for t in generated_qkv(generator, item["width"], subset_heads))
                                for _ in range(32)] for item in cases}
    modules = [SimpleNamespace(layer_idx=i, is_causal=True) for i in range(32)]
    calls = []

    def infer(tokens, mask):
        assert mask.all()
        calls.append(hook.hooked)
        carry = tokens.float()[:, :, None, None] / 64
        for module, (q, k, v) in zip(modules, operands[tokens.size(1)], strict=True):
            if hook.hooked:
                out, _ = hook.forward(module, q + carry.transpose(1, 2).bfloat16(), k, v, None, scaling=.25)
            else:
                out, _ = native(module, q + carry.transpose(1, 2).bfloat16(), k, v, None, dropout=0., scaling=.25)
            carry = out.float().mean(dim=(2, 3), keepdim=True)
        return (out[:, -1, 0, :2].float() * 128).round() / 128

    _, stock = worker.held.clean_reference(cases, infer, raw_margins, nullcontext, "cpu")
    old = [[worker.development.signed_margin_words(pair) for pair in record["worlds"]] for record in stock]
    calls.clear()
    output = worker.score(cases, old, infer, hook, raw_margins, same_words, nullcontext, "cpu")
    assert calls == [False] * 9 + [True] * 9
    for case, result in zip(cases, output, strict=True):
        assert set(result) == {"id", "width", "receivers", "match_status", "group_profiles"}
        assert (result["id"], result["width"], result["receivers"]) == (case["id"], case["width"], case["width"] - 12)
        profiles = result["group_profiles"]
        assert len(profiles["backgrounds"]) == len(case["backgrounds"])
        assert (profiles["evidence"] is not None) == bool(case["evidence"])
        for group in (profiles["anchor"], profiles["evidence"], *profiles["backgrounds"]):
            if group is not None:
                profile = torch.tensor(group)
                assert profile.shape == (8, subset_heads[0])
                assert (profile > 0).all() and (profile <= 1).all()

    def changed(inputs, mask):
        native_result = infer(inputs, mask)
        return native_result + 2 if hook.hooked else native_result

    try:
        worker.score(cases, old, changed, hook, raw_margins, same_words, nullcontext, "cpu")
    except ValueError as error:
        assert "independent A/B logit" in str(error)
    else:
        raise AssertionError("a shared terminal shift that preserves margins reached the stock tape")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        cases = fixture_cases()
        fp64, bf16 = compare_indicator(cases[0])
        check_replay(cases)
    print(f"Generated exact stock and three-world mass profiles passed. Explicit softmax max error FP64={fp64:.4g}, BF16={bf16:.4g}.")
