"""Generated test of the full 19-arm band worker and Flash replay ABI."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import torch

from band_flash import (
    ARMS, BANDS, DEVELOPMENT_SHA256, LEGACY_ARMS, LAYERS, SEEDS, STOCK, WORLDS, attention_type,
    pass_public_held_gate, score_case, signed_margin_words,
)
from edge_read import receiver_edit, same_words, splice, zero_senders
from layer_band import layer_action
from native_intervene import raw_margins
from preoption_patch import sham_patch


HEADS, KV_HEADS, DIMENSION, WIDTH = 4, 2, 4, 7
RECEIVER = 5


def native_read(module, q, k, v, mask, *, dropout, scaling, **kwargs):
    assert mask is None and module.is_causal and not dropout and not kwargs
    keys = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
    values = v.repeat_interleave(HEADS // KV_HEADS, dim=1)
    logits = (q.float() @ keys.float().transpose(-1, -2)) * scaling
    denied = torch.ones(WIDTH, WIDTH, dtype=torch.bool).triu(1)
    return ((logits.masked_fill(denied, -torch.inf).softmax(dim=-1) @ values.float())
            .transpose(1, 2).contiguous().bfloat16(), None)


class DummyAttentionDispatch:
    def __init__(self, model):
        self.original = native_read
        self.in_hook = False

    @contextmanager
    def installed(self):
        if self.in_hook:
            raise AssertionError("duplicate dummy hook context")
        self.in_hook = True
        try:
            yield
        finally:
            self.in_hook = False


def phase_forwards(case, hook):
    generator = torch.Generator().manual_seed(700371)
    operands = [
        tuple(torch.randn(2, WIDTH, heads, DIMENSION, generator=generator).bfloat16().transpose(1, 2)
              for heads in (HEADS, KV_HEADS, KV_HEADS))
        for _ in LAYERS
    ]
    modules = [SimpleNamespace(layer_idx=index, is_causal=True) for index in LAYERS]

    def run(tokens, mask, independent_legacy=None):
        assert tuple(tokens.shape) == (2, WIDTH) and mask.dtype == torch.bool and mask.all()
        carry = tokens.float()[:, :, None, None].expand(2, WIDTH, HEADS, DIMENSION) / 64
        for module, (q, k, v) in zip(modules, operands, strict=True):
            current = carry.bfloat16().transpose(1, 2)
            q = q + current
            v = v + current[:, :KV_HEADS]
            if hook.in_hook:
                output, _ = hook.forward(module, q, k, v, None, scaling=.5)
            else:
                stock, _ = native_read(module, q, k, v, None, dropout=0., scaling=.5)
                output = stock
                if independent_legacy in ("all_layer_cut", "all_layer_rotated_removal"):
                    zero, _ = native_read(module, q, k, zero_senders(v, case["evidence"]), None, dropout=0., scaling=.5)
                    proposal = receiver_edit(stock, zero, RECEIVER)
                    if independent_legacy == "all_layer_rotated_removal":
                        proposal, _ = sham_patch(stock[:, RECEIVER:], proposal)
                    output = splice(stock, proposal, RECEIVER)
            carry = (carry + output.float()) * .15
        return (carry[:, -1, 0, :2].contiguous() * 128).round() / 128

    return run


def fixture():
    case = {"id": "generated", "width": WIDTH, "receiver": RECEIVER, "evidence": (1, 2),
            "worlds": [[[1, 2 + world, 3, 4, 5, 6, 7], [1, 2 + world, 3, 4, 5, 7, 6]]
                       for world in range(WORLDS)]}
    hook = attention_type(DummyAttentionDispatch, head_layout=(HEADS, KV_HEADS, DIMENSION))(None)
    run = phase_forwards(case, hook)
    reference = []
    for pairs in case["worlds"]:
        ids = torch.tensor(pairs)
        mask = torch.ones_like(ids, dtype=torch.bool)
        reference.append({arm: raw_margins(run(ids, mask, independent_legacy=arm)) for arm in LEGACY_ARMS})
    flash = [row[STOCK] for row in reference]
    result = score_case(case, flash, reference, run, hook, nullcontext, raw_margins, same_words, "cpu",
                        check_self=True)
    assert len(ARMS) == 19 and len(BANDS) == 4 and len(result["worlds"]) == WORLDS
    assert set(result) == {"id", "width", "senders", "receivers", "worlds"}
    for world in result["worlds"]:
        assert set(world) == {"margins", "audit"} and set(world["margins"]) == set(world["audit"]) == set(ARMS)
        for name, (arm, band) in ARMS.items():
            audits = world["audit"][name]
            assert len(audits) == len(LAYERS)
            for layer, audit in enumerate(audits):
                action = layer_action(arm, layer, band)
                assert audit["action"] == action
                if action != "native":
                    assert audit["unregistered_receiver_words_exact"] is True
                    assert len(audit["geometry"]["issued_l2"]) == 2
    assert signed_margin_words([-0., 1.]) != signed_margin_words([0., 1.])

    def shifted(tokens, mask):
        native = run(tokens, mask)
        if hook.in_hook and hook.arm == STOCK:
            # A change shared by both logits must fail the exact stock gate.
            shifted_logits = native + 2.
            assert raw_margins(shifted_logits) == raw_margins(native)
            return shifted_logits
        return native

    try:
        score_case(case, flash, reference, shifted, hook, nullcontext, raw_margins, same_words, "cpu",
                   check_self=False)
    except ValueError as error:
        assert "terminal A/B words" in str(error)
    else:
        raise AssertionError("changed hooked terminal words were accepted")
    bad = [{**row, "all_layer_cut": [100., 100.]} for row in reference]
    try:
        score_case(case, flash, bad, run, hook, nullcontext, raw_margins, same_words, "cpu", check_self=False)
    except ValueError as error:
        assert "archived development margins" in str(error)
    else:
        raise AssertionError("a mismatched legacy all-layer arm was accepted")


def fixture_gate():
    passing = {"study": "kam-wikisql-held-flash-edge-owner-grade-v1", "decision": "held_primary_pass",
               "treatment_interpreted": True, "development_receipt_sha256": DEVELOPMENT_SHA256,
               "fixed_seeds": SEEDS, "paired_components": 48, "primary_check": {"generated": True},
               "fidelity": {"generated": True}, "stock_competence": {"passed": True},
               "contrasts": {"evidence_removal_loss_beyond_rotated_sham": {
                   "factual_and_changed": {"mean": .5, "mean_by_seed": [.4, .5, .6],
                                           "paired_95_interval": [.3, .7]}}}}
    pass_public_held_gate(passing)
    try:
        pass_public_held_gate(passing | {"decision": "held_stock_stop"})
    except ValueError:
        pass
    else:
        raise AssertionError("a stopped public gate authorized native development")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        fixture_gate()
        fixture()
    print("Generated layered BF16 Flash replay ABI, 19 arms, signed margins, exact stock, archival controls, and gate passed.")
