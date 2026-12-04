"""Invented CPU fixtures for strict custody, vocabulary closure and BF16 physics."""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn

import opportunity_contract as spec
from native_write_observation import ObserveNativeWrite
from reduce_opportunity import check_accounting, check_fit, cross_fit
from run_opportunity import assemble, backbone_only, capture, close_readout
from write_geometry import Cell, anchor_digest, common_target, measure_match, require_stock_anchor, withdrawal


PIN = "1" * 64


def rejects(callback):
    try:
        callback()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid fixture was accepted")


def synthetic_route():
    weights = torch.zeros((1, 4, 12), dtype=torch.float32)
    membership = [[0, 4, 8, 9], [0, 1, 4, 5], [8, 9, 10, 11], [8, 9, 10, 11]]
    for h, keys in enumerate(membership):
        weights[0, h, keys] = .25
    route = SimpleNamespace(selected=weights > 0, allowed=torch.ones_like(weights, dtype=torch.bool),
                            values=torch.arange(12, dtype=torch.bfloat16).view(1, 12, 1).expand(1, 12, 64))
    return SimpleNamespace(route=route, final_weights=weights)


def test_geometry():
    tape = synthetic_route()
    observed = withdrawal(tape, range(4), range(4, 8))
    assert observed.retained_both and observed.shared_background and observed.backgroundless_heads == 1
    assert torch.equal(observed.delta[:, 0, 0], torch.tensor([[2.125] * 16, [1.125] * 16], dtype=torch.float64))
    assert not bool(observed.delta[:, 0, 1:].any())
    permuted = withdrawal(tape, range(4, 8), range(4))
    assert torch.equal(permuted.delta, observed.delta.flip(0))
    altered = synthetic_route()
    altered.final_weights[0, 0, 0] = .30
    rejects(lambda: withdrawal(altered, range(4), range(4, 8)))
    rejects(lambda: withdrawal(tape, range(4), range(3, 7)))

    stock = torch.tensor([[4., 0., 0.]], dtype=torch.bfloat16)
    same_radial = tuple(torch.tensor([row], dtype=torch.bfloat16) for row in [[4, 1, 0], [4, 0, 1]])
    opposite_radial = tuple(torch.tensor([row], dtype=torch.bfloat16) for row in [[5, 0, 0], [3, 0, 0]])
    good = measure_match(stock, same_radial, 1., 12.)
    assert good[:2] == (True, True) and good[2]["radial_cosine_gap"] == 0.
    assert measure_match(stock, opposite_radial, 1., 12.) == (True, False, None)
    tiny = (stock.float() + 0.00001).to(torch.bfloat16)
    assert tiny[0, 0] == stock[0, 0]
    rounded_to_no_op = (stock.float() + torch.tensor([[0.00001, 0., 0.]])).to(torch.bfloat16)
    assert measure_match(stock, (rounded_to_no_op, same_radial[0]), 1., 12.) == (False, False, None)
    unequal = torch.tensor([[4., 0., 1.046875]], dtype=torch.bfloat16)
    assert measure_match(stock, (same_radial[0], unequal), 1., 12.)[:2] == (True, True)
    unequal = torch.tensor([[4., 0., 1.0546875]], dtype=torch.bfloat16)
    assert measure_match(stock, (same_radial[0], unequal), 1., 12.) == (False, False, None)

    cells = [Cell(True, True, 0, 12., (2., 3.))] * spec.CELLS
    assert common_target(cells) == ([True] * 4, 1., 12.)
    cells[4] = Cell(True, True, 0, 120., (2., 3.))
    assert common_target(cells) == ([True, True, True, False], 1., 120.)
    cells[6] = Cell(True, True, 0, 120., (0., 3.))
    assert common_target(cells)[0] == [True, True, False, False]


class FakeBackbone(nn.Module):
    def __init__(self, adapters):
        super().__init__()
        self.adapters = nn.ModuleList(adapters)
        self.embedding = nn.Embedding(256, 32, dtype=torch.bfloat16)
        self.calls = 0

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
        self.calls += 1
        assert not use_cache and past_key_values is None and attention_mask.all()
        assert torch.equal(position_ids[0], torch.arange(input_ids.shape[-1]))
        x = self.embedding(input_ids)
        for adapter in self.adapters:
            x = adapter(x)
        return SimpleNamespace(last_hidden_state=x, past_key_values=None)


class FakeModel(nn.Module):
    def __init__(self, adapters):
        super().__init__()
        self.model = FakeBackbone(adapters)
        self.lm_head = nn.Linear(32, 256, bias=False)
        self.config = SimpleNamespace(hidden_size=32)

    def forward(self, data):
        return self.lm_head(data)


class FakeStack:
    def __init__(self, adapters):
        self.modules = adapters

    def reset(self):
        self.context(None, False)

    def context(self, mask, cache):
        for adapter in self.modules:
            adapter.mask = mask
            adapter.cache_enabled = cache
            adapter.cache = None


@contextmanager
def cpu_bf16():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        yield


@torch.inference_mode()
def test_guarded_native():
    # Real original LiveTokenAdapter with generated weights and token IDs.
    from kam_live_token_factorial import LiveTokenAdapter

    torch.manual_seed(123)
    adapters = tuple(LiveTokenAdapter(32, ("top4-linear", "top4-silu")[i % 2], 31 + i) for i in range(4))
    for adapter in adapters:
        adapter.up.weight.normal_(std=.1)
    model = FakeModel(adapters).eval()
    stack = FakeStack(adapters)
    observers = tuple(ObserveNativeWrite(adapter) for adapter in adapters)
    with close_readout(model) as guard:
        rejects(lambda: model(torch.zeros((1, 32))))
        rejects(lambda: model.lm_head(torch.zeros((1, 32))))
        rejects(lambda: torch.nn.functional.linear(torch.zeros((1, 32)), model.lm_head.weight))
        assert guard.attempts == 3 and model.model.calls == 0
    original = model.lm_head
    with close_readout(model) as guard:
        for width in (20, 25):
            ids = torch.arange(width, dtype=torch.long).reshape(1, -1)
            mask = torch.ones_like(ids, dtype=torch.bool)
            plain = backbone_only(model, stack, ids, mask, cpu_bf16)
            observed, probes = capture(model, stack, ids, mask, cpu_bf16, observers)
            repeated, second = capture(model, stack, ids, mask, cpu_bf16, observers)
            detached = backbone_only(model, stack, ids, mask, cpu_bf16)
            assert torch.equal(plain.view(torch.uint8), detached.view(torch.uint8))
            assert torch.equal(plain.view(torch.uint8), observed.view(torch.uint8))
            assert torch.equal(observed.view(torch.uint8), repeated.view(torch.uint8))
            for first, later in zip(probes, second, strict=True):
                assert anchor_digest(first) == anchor_digest(later)
                require_stock_anchor(first)
            before = model.model.calls
            from write_geometry import candidate
            d = torch.zeros_like(probes[0].final_value, dtype=torch.float64)
            d[..., 0] = 8
            result = candidate(probes[0], d, .5)
            assert result.dtype == torch.bfloat16 and not torch.equal(result, probes[0].final_residual)
            assert model.model.calls == before
        assert guard.attempts == 0
    assert model.lm_head is original and len(model._forward_pre_hooks) == 0


def make_wire():
    rows = []
    for i in (1, 2):
        views = []
        for mirror in (0, 1):
            if mirror == 0:
                body = [12, 13, 14, 15, 22, 23, 24, 25] + [66] * i
                evidence, null = list(range(5, 9)), list(range(9, 13))
            else:
                body = [66] * i + [22, 23, 24, 25, 12, 13, 14, 15]
                evidence, null = list(range(9 + i, 13 + i)), list(range(5 + i, 9 + i))
            views.append({"tokens": [*spec.old.HEADER, *body, 25759, 25, *spec.old.SUFFIX],
                          "evidence": evidence, "same_article": null})
        rows.append({"id": f"{i:064x}", "presentations": views})
    return {"study": spec.WIRE, "protocol_sha256": PIN, "prior_handoff_sha256": spec.PRIOR_HANDOFF,
            "prior_wire_sha256": PIN, "prior_owner_sha256": PIN, "rows": rows}


def test_io():
    wire = make_wire()
    checked, widths = spec.check_wire(wire, PIN, families=2)
    ids = [row["id"] for row in checked["rows"]]
    for edit in (
        lambda item: item["rows"].reverse(),
        lambda item: item["rows"][0].update(id=ids[1]),
        lambda item: item["rows"][0]["presentations"].pop(),
        lambda item: item["rows"][0]["presentations"][0].update(gold_option=0),
        lambda item: item["rows"][0]["presentations"][0].update(same_article=list(range(5, 9))),
        lambda item: item["rows"][0]["presentations"][1]["tokens"].__setitem__(6, 44),
        lambda item: item.update(prior_owner_sha256="wrong"),
    ):
        altered = deepcopy(wire)
        edit(altered)
        rejects(lambda: spec.check_wire(altered, PIN, families=2))
    with TemporaryDirectory() as temp:
        file = Path(temp) / "source"
        file.write_bytes(spec.old.canon(wire))
        file.chmod(0o600)
        assert spec.wire_rows(file, sha256(file.read_bytes()).hexdigest(), PIN, families=2)[1] == widths
        rejects(lambda: spec.wire_rows(file, PIN, PIN, families=2))
        accounting = Path(temp) / "accounting"
        accounting.write_text("513|COMPLETED|0:0|cpu=4,gres/gpu=1|uf-dsi|hpg\n")
        assert check_accounting(accounting, sha256(accounting.read_bytes()).hexdigest(), "513")["account"] == "uf-dsi"
        rejects(lambda: check_accounting(accounting, sha256(accounting.read_bytes()).hexdigest(), "514"))

    cell = Cell(True, True, 0, 12., (2., 3.))
    checked_metric = {"target_over_native": 1. / 12., "evidence_norm_over_target": 1.,
                      "null_norm_over_target": 1., "norm_gap_over_target": 0., "radial_cosine_gap": 0.}
    first = {(i, site, m): (cell, bytes(32)) for i in range(2) for site in range(4) for m in range(spec.CELLS)}
    target = {(i, site): ([True] * 4, 1., 12.) for i in range(2) for site in range(4)}
    tapes = {}
    for seed in spec.SEEDS:
        second = {key: (True, True, checked_metric) if key[:2] in (
            {(0, 0), (0, 1), (1, 2)} if seed == spec.SEEDS[0] else {(0, 1)}
        ) else (True, False, None) for key in first}
        rows, summary, dose, heads = assemble(checked["rows"], first, target, second)
        assert rows[0]["nominated_site"] == (7 if seed == spec.SEEDS[0] else 15)
        line = {"seed": seed}
        tape = {"study": spec.TAPE, **line, "job_id": "73", "rows": rows}
        pin = sha256(spec.old.canon(tape)).hexdigest()
        receipt = {"study": spec.WORKER, "phase": "fit", **line, "job_id": "73", "array_index": spec.SEEDS.index(seed),
                   "families": 2, "presentations": 4, "stock_passes": 2, "guards": spec.GUARDS, "canary_sha256": PIN,
                   "summary": summary, "dose": dose, "heads_without_background": heads, "tape_sha256": pin}
        assert check_fit(receipt, tape, line, ids, PIN, "73")[1] == (
            {ids[0], ids[1]} if seed == spec.SEEDS[0] else {ids[0]})
        bad = deepcopy(tape)
        bad["rows"][0]["nominated_site"] = 31
        rejects(lambda: check_fit(receipt, bad, line, ids, PIN, "73"))
        bad = deepcopy(receipt)
        bad["dose"]["radial_cosine_gap"]["count"] += 1
        rejects(lambda: check_fit(bad, tape, line, ids, PIN, "73"))
        bad = deepcopy(receipt)
        bad["guards"]["answers_opened"] = True
        rejects(lambda: check_fit(bad, tape, line, ids, PIN, "73"))
        tapes[seed] = tape
    joint = cross_fit(tapes, ids)
    assert joint["eligible_families"] == 1 and joint["fits_with_complete_site_histogram"]["1"] == 1
    rejects(lambda: cross_fit(tapes, list(reversed(ids))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_geometry()
    test_guarded_native()
    test_io()
    print("Invented centroid, actual BF16 live-token backbone, no-answer guards and sealed reduction passed.")
