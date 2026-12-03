"""Generated test of exact post-adapter taps, one-site edits and dose controls."""

from types import SimpleNamespace

import torch

from residual_patch import ADAPTER_LAYERS, LAYERS, adapter_map, control_patch, fact_geometry, patch_audit, run_tapped


class ToyBlock(torch.nn.Module):
    def forward(self, hidden_states):
        return hidden_states + 0.125, "unmodified auxiliary output"


class ToyAdapter(torch.nn.Module):
    backend = "sparse"

    def forward(self, states):
        return states + 0.25


def stack_fixture():
    blocks = torch.nn.ModuleList([ToyBlock() for _ in range(32)])
    adapters = torch.nn.ModuleList([ToyAdapter() for _ in ADAPTER_LAYERS])
    handles = []
    for index, adapter in zip(ADAPTER_LAYERS, adapters, strict=True):
        def attach(module, inputs, output, chosen=adapter):
            return chosen(output[0]), output[1]
        handles.append(blocks[index].register_forward_hook(attach))
    stack = SimpleNamespace(active=True, handles=handles, modules=adapters)
    model = SimpleNamespace(model=SimpleNamespace(layers=blocks))
    original = torch.ones(2, 6, 8, dtype=torch.bfloat16)

    def forward():
        states = original
        for index, block in enumerate(blocks):
            states, auxiliary = block(hidden_states=states) if index % 2 else block(states)
            assert auxiliary == "unmodified auxiliary output"
        return states

    return model, stack, forward


def check_boundary():
    model, stack, forward = stack_fixture()
    attached = adapter_map(model, stack)
    before = forward()
    rows = (1, 3, 5)
    captured_output, captures, audit = run_tapped(model, attached, {layer: rows for layer in LAYERS}, forward)
    assert torch.equal(before, captured_output) and audit["prior_adapter_ingress_exact"]
    for layer in LAYERS:
        saved = captures[layer]
        patch = saved[:, 1:2] + 0.5
        issued_output, issued_reference, audit = run_tapped(
            model, attached, {layer: rows}, forward, edit=(layer, (3,), patch, saved))
        assert torch.equal(issued_reference[layer], saved)
        assert (issued_output[:, 3] - before[:, 3] == 0.5).all()
        assert torch.equal(issued_output[:, (0, 1, 2, 4, 5)], before[:, (0, 1, 2, 4, 5)])
        assert audit["unrelated_rows_exact"] and audit["suffix_ingress_exact"]
        unchanged, _, _ = run_tapped(
            model, attached, {layer: rows}, forward, edit=(layer, rows, saved, saved))
        assert torch.equal(unchanged, before)
    assert torch.equal(forward(), before)
    assert sum(len(module._forward_hooks) for module in model.model.layers) == len(ADAPTER_LAYERS)


def check_control():
    rng = torch.Generator().manual_seed(829130)
    for rows in (1, 5):
        recipient = torch.randn(2, rows, 96, generator=rng).bfloat16()
        donor = recipient + torch.randn(2, rows, 96, generator=rng).bfloat16() / 2
        patch = control_patch(recipient, donor)
        audit = patch_audit(recipient, donor, patch)
        assert all(audit["within_one_percent_raw_norm"])
        assert max(abs(x) for x in audit["cosine_to_flash_delta"]) < .01
        if rows == 1:
            no_patch = control_patch(recipient, recipient)
            assert torch.equal(no_patch, recipient)
            assert patch_audit(recipient, recipient, no_patch)["issued_over_raw_norm"] == [None, None]


def check_geometry():
    zeros = torch.zeros(2, 3, 2, dtype=torch.bfloat16)
    bank = {
        role: {
            mode: {layer: zeros + scale for layer in LAYERS}
            for mode, scale in (("flash", flash), ("protected", protected))
        } for role, flash, protected in (("factual", 0, 0), ("changed", 2, 3), ("sham", 1, 0))
    }
    pack = {"selected": (1, 3, 5), "sites": {"cell": (1, 3), "answer": (5,)}}
    readout = fact_geometry(bank, pack)
    assert readout["8"]["cell"] == {"f_sq": 32., "p_sq": 72., "dot_fp": 48.,
                                    "flash_sham_sq": 8., "protected_sham_sq": 0.}
    assert readout["24"]["answer"]["dot_fp"] == 24.


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        check_boundary()
        check_control()
        check_geometry()
    print("Generated residual taps, exact one-site isolation, BF16-dose controls and fact geometry passed.")
