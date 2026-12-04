"""Generated CPU tests for the native pre-clip trace and safe failure reporting."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from fixture_verify_native_restart_canary import fake_stack, fixture_prefix_reuse, loss_fixture, original_batch, synthetic_fit
import trace_native_restart_canary as trace


def fails(function, kind, detail):
    try:
        function()
    except kind as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"expected safeguard {detail}")


class Rejected(torch.autograd.Function):
    @staticmethod
    def forward(_ctx, value):
        return value.clone()

    @staticmethod
    def backward(_ctx, *_grad):
        raise RuntimeError("fixture_backward does not have a deterministic implementation, private-test-placeholder")


def structures():
    model = SimpleNamespace(resets=0, closed=0, active=False)
    layout = trace.commissioning.parameters(hidden=8, width=4, bottleneck=2, sites=2)
    fit = synthetic_fit(model, layout)
    tape, _ = trace.v1.packed_batch(original_batch, torch.device("cpu"))
    device = torch.device("cpu")
    rng_state = lambda: (torch.get_rng_state(),)

    def fingerprint(state):
        return trace.commissioning.check_adapter(state, layout)

    def amplified(model, stack, packed, kl, phase):
        ce, divergence = loss_fixture(model, stack, packed, kl, phase)
        return 100. * ce, divergence

    old_clip = torch.nn.utils.clip_grad_norm_
    before_native_clip = []

    def inspected_clip(params, *args, **kwargs):
        before_native_clip.append(tuple(p.grad.detach().clone() for p in params))
        return old_clip(params, *args, **kwargs)

    def call(replica, *, mode="default", criterion=amplified):
        return trace.traced_restore(fit, tape, model, fake_stack, criterion, fixture_prefix_reuse, fingerprint, layout,
                                    replica, device=device, rng_setup=torch.manual_seed, rng_words=rng_state,
                                    last_layer=7, mode=mode)[0]

    with patch.object(torch.nn.utils, "clip_grad_norm_", inspected_clip):
        first, second = call(0), call(1)
    assert model.resets == model.closed == 2 and not model.active
    assert first.step.losses[-1].item() > 1.
    for pair, expected in zip((first, second), before_native_clip, strict=True):
        assert all(trace.v1.same_words(a, b) for a, b in zip(pair.gradients, expected, strict=True))
    assert trace.pair_summary(first, second, layout)["strict_pair_exact"]
    control, _ = trace.v1.exact_restore_and_step(fit, tape, model, fake_stack, amplified, fixture_prefix_reuse,
                                                fingerprint, layout, 0, device=device, rng_setup=torch.manual_seed,
                                                rng_words=rng_state, last_layer=7)
    trace.v1.compare(first.step, control)

    def refuses_at_backward(model, stack, packed, kl, phase):
        ce, divergence = loss_fixture(model, stack, packed, kl, phase)
        return Rejected.apply(ce), divergence

    refusal = call(0, mode="deterministic", criterion=refuses_at_backward)
    assert refusal.unsupported == {"phase": "backward", "status": "pytorch_strict_determinism_rejected_operation",
                                   "runtime_named_operation": "fixture_backward"}
    assert refusal.forward is not None and refusal.gradients is None and refusal.step is None
    incomplete = trace.pair_summary(refusal, refusal, layout)
    assert not incomplete["strict_pair_exact"] and incomplete["updated_words"] is None
    assert "private-test-placeholder" not in trace.commissioning.canon(incomplete).decode()
    fails(lambda: call(0, criterion=refuses_at_backward), RuntimeError, "does not have a deterministic implementation")
    assert model.resets == model.closed == 5 and not model.active
    return first


def handoff(first):
    original = first.forward
    altered = (original[0].clone(), torch.tensor(0.), original[-1].clone())
    key, other = b"0" * 32, b"1" * 32
    names = ("731201-top4-linear", "731201-top4-silu")
    default = {names[0]: trace.sealed_forward(original, key, names[0]), names[1]: None}
    next = {names[0]: trace.sealed_forward(altered, key, names[0]), names[1]: None}
    verdict = trace.cross_mode(default, next)
    assert verdict["fits_with_both_forward_traces"] == 1
    assert verdict["equality_by_state"][names[0]] == {"ce": True, "kl": False, "combined_loss": True}
    assert verdict["equality_by_state"][names[1]] is None
    assert trace.sealed_forward(original, other, names[0]) != default[names[0]]
    assert not any(pin in trace.commissioning.canon(verdict).decode() for pin in default[names[0]].values())
    with TemporaryDirectory() as tmp:
        pathname = Path(tmp) / "key"
        pathname.write_bytes(key)
        pathname.chmod(0o600)
        assert trace.read_key(pathname) == key
        pathname.chmod(0o644)
        fails(lambda: trace.read_key(pathname), ValueError, "invalid owner custody")


if __name__ == "__main__":
    torch.manual_seed(178)
    torch.set_num_threads(1)
    handoff(structures())
    print("Generated exact pre-clip capture, successful and rejected update, and private cross-mode comparisons passed.")
