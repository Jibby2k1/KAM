"""Invented CPU checks for exact batch packing, independent restore and no-export safeguards."""

from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import torch
from torch import nn

from fixture_verify_live_token_restart import ToyLiveAdapter, restart_state
import verify_live_token_restart as commissioning
import verify_native_restart_canary as canary


def fails(function, detail):
    try:
        function()
    except ValueError as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"expected canary safeguard: {detail}")


def original_batch(streams, starts, offsets):
    return torch.cat([tokens[positions[:, None] + offsets].long()
                      for tokens, positions in zip(streams, starts, strict=True)])


def fake_stack(model, seed, _arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        modules = nn.ModuleList([ToyLiveAdapter(), ToyLiveAdapter()])

    def reset():
        model.resets += 1

    def close():
        model.closed += 1

    return SimpleNamespace(modules=modules, close=close, reset=reset)


@contextmanager
def fixture_prefix_reuse(model, stack, site):
    assert site == 7 and model.active is False
    model.active = True
    try:
        yield
    finally:
        model.active = False


def loss_fixture(model, stack, packed, weight, phase):
    assert model.active and weight == .5 and phase == 0
    assert torch.equal(packed, canary.invented_words())
    magnitude = torch.stack([p.square().mean() for p in stack.modules.parameters()]).mean()
    return magnitude + .017, magnitude * .021


def synthetic_fit(model, layout):
    seed, arm = 731201, "top4-linear"
    restart, snapshot, training = restart_state(seed, arm, layout, commissioning.TRAINING)
    initial_stack = fake_stack(model, seed, arm)
    start_hash = commissioning.check_adapter(initial_stack.modules.state_dict(), layout)
    for receipt in (restart, snapshot, training):
        receipt["identity"]["initial_sha256"] = start_hash
    approved = {"exposure_sha256": training["identity"]["exposure_sha256"],
                "checkpoints": {str(x["step"]): x["adapter_sha256"] for x in training["history"]}}
    structural = commissioning.check_restart(restart, snapshot, training, seed, arm, approved, layout)
    file = BytesIO()
    torch.save(restart, file)
    return canary.Fit(seed, arm, training["identity"], file.getvalue(), structural)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(319)
    require_cpu = lambda: (torch.get_rng_state().clone(),)
    layout = commissioning.parameters(hidden=8, width=4, bottleneck=2, sites=2)
    model = SimpleNamespace(resets=0, closed=0, active=False)
    fit = synthetic_fit(model, layout)
    tape, digest = canary.packed_batch(original_batch, torch.device("cpu"))
    assert digest == "4673a91a4d765e728e7f672ca2fb21f74a28976fa3ad83950a7c9136b7145d62"
    fails(lambda: canary.packed_batch(lambda *x: original_batch(*x).flip(0), torch.device("cpu")),
          "packing drifted")

    def attempt(replica, *, hypothesis=loss_fixture, checked_fit=fit):
        return canary.exact_restore_and_step(checked_fit, tape, model, fake_stack, hypothesis, fixture_prefix_reuse,
                                            lambda state: commissioning.check_adapter(state, layout), layout, replica,
                                            device=torch.device("cpu"), rng_setup=torch.manual_seed, rng_words=require_cpu,
                                            last_layer=7)

    a, rng_a = attempt(0)
    b, rng_b = attempt(1)
    assert not canary.same_words(rng_a[0], rng_b[0])
    assert model.resets == model.closed == 2 and model.active is False
    canary.compare(a, b)
    assert set(row["step"].item() for row in a.optimizer["state"].values()) == {257.}

    def stochastic(model, stack, packed, weight, phase):
        torch.rand(())
        return loss_fixture(model, stack, packed, weight, phase)

    fails(lambda: attempt(0, hypothesis=stochastic), "consumed the tested default RNG")
    bad_ref = canary.Fit(fit.seed, fit.arm, fit.identity, fit.raw,
                         {**fit.archived_hashes, "current_adamw_state_fingerprint_sha256": "1" * 64})
    fails(lambda: attempt(1, checked_fit=bad_ref), "exact admitted step-256")
    assert model.resets == model.closed == 4 and model.active is False

    changed = deepcopy(b)
    changed.losses[1].fill_(7.)
    fails(lambda: canary.compare(a, changed), "loss or clipping words differ")
    changed = deepcopy(b)
    changed.adapter[layout[0][0]].view(-1)[0] = 0.
    fails(lambda: canary.compare(a, changed), "adapter words differ")
    changed = deepcopy(b)
    changed.optimizer["state"][0]["exp_avg"].fill_(0.)
    fails(lambda: canary.compare(a, changed), "AdamW words differ")
    assert not canary.same_words(torch.tensor(0.), torch.tensor(-0.))
    print("Invented exact pack, repeat restores, native step order, RNG guard and post-step word comparisons passed.")


if __name__ == "__main__":
    run()
