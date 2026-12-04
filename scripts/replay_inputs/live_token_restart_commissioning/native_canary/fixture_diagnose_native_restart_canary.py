"""Invented finite BF16/FP32 representations exercise the V2 diagnostic independently."""

from copy import deepcopy

import torch

import diagnose_native_restart_canary as v2


def fails(function, detail):
    try:
        function()
    except ValueError as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"expected safeguard: {detail}")


def toy():
    layout = (("0.out.weight", (3,)), ("0.up.weight", (2,)))
    adapter = {name: torch.ones(shape) * (i + 1) for i, (name, shape) in enumerate(layout)}
    group = {"param_groups": [{"lr": 8e-6, "fused": True, "params": [0, 1]}],
             "state": {i: {"step": torch.tensor(257.), "exp_avg": torch.ones(shape),
                            "exp_avg_sq": torch.ones(shape)} for i, (_, shape) in enumerate(layout)}}
    losses = (torch.tensor(3., dtype=torch.bfloat16), torch.tensor(.013), torch.tensor(3.01), torch.tensor(5.))
    return layout, v2.original.StepResult(adapter, group, losses)


def word_arithmetic():
    positive = torch.tensor([1., 0., 2.])
    up = torch.nextafter(positive, torch.tensor(float("inf")))
    row = v2.tensor_difference(positive, up)
    assert row["words_differing"] == 3 and row["max_ulp_difference_compatible"] == 1
    assert row["max_abs_difference_compatible"] == 2. ** -22
    assert v2.tensor_difference(-positive, -up)["max_ulp_difference_compatible"] == 1
    mixed = v2.tensor_difference(torch.tensor([-0., 0.]), torch.tensor([0., -0.]))
    assert mixed["words_differing"] == 2 and mixed["max_ulp_difference_compatible"] == 0
    assert mixed["max_abs_difference_compatible"] == 0.
    # Both the two zeros and movement across zero must implement the declared ordered-bit convention.
    a = torch.tensor([-32767, 16256, -16512], dtype=torch.int16).view(torch.bfloat16)
    b = torch.tensor([1, 16257, -16511], dtype=torch.int16).view(torch.bfloat16)
    bf16 = v2.tensor_difference(a, b)
    assert bf16["words_differing"] == 3 and bf16["max_ulp_difference_compatible"] == 2
    assert bf16["max_abs_difference_compatible"] == .0078125
    overflow = v2.tensor_difference(torch.tensor([-torch.finfo(torch.float32).max]), torch.tensor([torch.finfo(torch.float32).max]))
    assert overflow["max_abs_difference_compatible"] == 2. * float(torch.finfo(torch.float32).max)
    assert overflow["max_ulp_difference_compatible"] > 2**31
    mismatch = v2.tensor_difference(torch.tensor(1.), torch.tensor(1., dtype=torch.bfloat16))
    assert mismatch["tensors_with_incompatible_representation"] == mismatch["tensors_differing"] == 1
    assert mismatch["words_compared"] == 0 and mismatch["max_abs_difference_compatible"] is None
    fails(lambda: v2.tensor_difference(torch.tensor(float("inf")), torch.tensor(1.)), "outside the original finite")


def observation():
    layout, original = toy()
    yes = v2.fit_diagnostics(original, deepcopy(original), layout=layout)
    assert yes["strict_pair_exact"] and yes["first_observed_difference_stage"] == "exact"
    loss = deepcopy(original)
    loss.losses[1].fill_(.05)
    clip = deepcopy(original)
    clip.losses[-1].fill_(6.)
    post = deepcopy(original)
    post.adapter[layout[0][0]][0] = 3.
    post.optimizer["state"][1]["exp_avg_sq"][1] = .25
    no = [v2.fit_diagnostics(original, pair, layout=layout) for pair in (loss, clip, post)]
    assert [row["first_observed_difference_stage"] for row in no] == [
        "forward_loss_scalars", "gradient_clip_scalar", "post_update_parameters_or_optimizer"]
    assert no[0]["metrics"]["ce"]["all_words_equal"] and not no[0]["metrics"]["kl"]["all_words_equal"]
    assert no[1]["metrics"]["exp_avg_sq"]["all_words_equal"]
    assert no[2]["metrics"]["adapter"]["words_differing"] == no[2]["metrics"]["exp_avg_sq"]["words_differing"] == 1
    assert no[2]["metrics"]["step"]["all_words_equal"]
    states = dict(zip((f"{seed}-{arm}" for seed, arm in v2.commissioning.FITS), (yes, no[0], no[1], yes, no[2], yes), strict=True))
    aggregate = v2.roster_diagnostics(states)
    assert len(aggregate["per_fixed_state"]) == 6 and aggregate["strict_exact_pairs"] == 3
    assert aggregate["technical_status"] == "strict_exact_replay_failed" and not aggregate["strict_technical_gate_passed"]
    assert aggregate["across_all_states"]["adapter"]["tensors_checked"] == 12
    assert aggregate["across_all_states"]["adapter"]["tensors_differing"] == 1
    assert aggregate["across_all_states"]["clip_norm"]["tensors_differing"] == 1
    assert aggregate["across_all_states"]["exp_avg_sq"]["max_abs_difference_compatible"] == .75
    assert "0.out.weight" not in v2.commissioning.canon(aggregate).decode()
    states.pop(next(iter(states)))
    fails(lambda: v2.roster_diagnostics(states), "requires every fixed model state")


if __name__ == "__main__":
    torch.set_num_threads(1)
    word_arithmetic()
    observation()
    print("Generated ULP, signed zero, per-stage mismatch and complete six-state aggregate checks passed.")
