"""Generated-only CPU replay covering native KAM routing, dot SDPA and transported AdamW."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
from sys import argv

import torch
from torch import nn
from torch.nn import functional as F

from gauge import GaugeAdamW, displacement, original_state, recipe_scales, update_geometry
from kam_pretrained_adapters import ResidualAdapter

ROWS, WIDTH, HIDDEN = 3, 9, 96
SEED, WARM, STEPS = 195123, 6, 12
MODES = ("reference", "shifted-native", "shifted-canonical", "reference-canonical", "balanced-native")


def new(arm, dtype):
    return nn.ModuleList(ResidualAdapter(HIDDEN, arm, SEED + i).to(dtype=dtype) for i in range(2))


def forward(modules, x, mask, amp, *, monitor=False):
    if amp:
        x = x.to(torch.bfloat16)
    route = []
    hooks = []
    for layer in modules:
        layer.mask = mask
        if monitor and layer.arm == "kam":
            def capture(_, args):
                route.append(args[1].indices.detach().clone())
            hooks.append(layer.experts.register_forward_pre_hook(capture))
    try:
        with (torch.autocast("cpu", dtype=torch.bfloat16) if amp else nullcontext()):
            for layer in modules:
                x = layer(x)
        return x, route
    finally:
        for handle in hooks:
            handle.remove()


def max_diff(a, b):
    return max(float((x.detach().double() - y.detach().double()).abs().max())
               for x, y in zip(a, b, strict=True))


def exact(a, b):
    return all(x.dtype == y.dtype and x.shape == y.shape and
               torch.equal(x.detach().reshape(-1).contiguous().view(torch.uint8),
                           y.detach().reshape(-1).contiguous().view(torch.uint8))
               for x, y in zip(a, b, strict=True))


def case(arm, amp):
    dtype = torch.float32 if amp else torch.float64
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    batches = [tuple(torch.randn((ROWS, WIDTH, HIDDEN), dtype=dtype, generator=generator)
                     for _ in range(2)) for _ in range(WARM + STEPS + 1)]
    mask = torch.arange(WIDTH)[None, :] >= torch.tensor([2, 0, 4])[:, None]
    base = new(arm, dtype)
    old = torch.optim.AdamW(base.parameters(), lr=.003, weight_decay=.01, fused=False, foreach=False)
    for x, expected in batches[:WARM]:
        old.zero_grad(set_to_none=True)
        got, _ = forward(base, x, mask, amp)
        F.mse_loss(got.to(dtype), expected).backward()
        torch.nn.utils.clip_grad_norm_(base.parameters(), 0.05, error_if_nonfinite=True)
        old.step()
    moments = original_state(old, WARM)
    assert any(float(p["exp_avg"].norm()) > 0 for p in moments["state"].values())
    assert all(float(layer.up.weight.detach().norm()) > 0 for layer in base)

    modules = {mode: deepcopy(base) for mode in MODES}
    optim = {mode: GaugeAdamW(net, moments, mode, native_fused=False, expected_step=WARM)
             for mode, net in modules.items()}
    reference, shifted, canonical = [optim[a] for a in MODES[:3]]
    starts = reference.unscaled_state()
    start_moments = [tuple(t for row in x.unscaled_moments() for t in row) for x in optim.values()]
    assert all(exact(starts, x.unscaled_state()) for x in optim.values())
    assert all(exact(start_moments[0], values) for values in start_moments[1:])
    x, y = batches[-1]
    initial = {key: forward(net, x, mask, amp, monitor=True) for key, net in modules.items()}
    start_diff = {key: max_diff([v[0]], [initial["reference"][0]]) for key, v in initial.items()}
    assert all(max_diff([v[0]], [initial["reference"][0]]) < (1e-11 if not amp else 2e-5)
               for v in initial.values())
    assert all(exact(initial["reference"][1], v[1]) for v in initial.values())

    latest = {}
    first = {}
    for age, (x, y) in enumerate(batches[WARM:-1], 1):
        for mode, record in optim.items():
            record.zero_grad()
            pred, _ = forward(modules[mode], x, mask, amp)
            F.mse_loss(pred.to(dtype), y).backward()
            norm, coefficient = record.step(.001, max_norm=.0001)
            latest[mode] = (float(norm), float(coefficient))
        if age == 1:
            assert all(a[1] < 1 for a in latest.values())
            assert max(x[1] for x in latest.values()) - min(x[1] for x in latest.values()) < 2e-7
            ref_step, shift_step = [displacement(starts, r.unscaled_state()) for r in (reference, shifted)]
            matched, first = update_geometry(ref_step, shift_step)
            assert first["treatment_step_cosine"] < .995
            assert abs(first["reference_step_l2"] - first["matched_step_l2"]) < 1e-8
            first["clipping"] = latest.copy()
            first["canonical_update_max_abs_difference"] = max_diff(reference.unscaled_state(),
                                                                    canonical.unscaled_state())
            assert any(float(q.abs().max()) > 0 for q in matched)
    state_diff = max_diff(reference.unscaled_state(), canonical.unscaled_state())
    moment_diff = max_diff([r[i] for r in reference.unscaled_moments() for i in (1, 2)],
                           [r[i] for r in canonical.unscaled_moments() for i in (1, 2)])
    assert state_diff < (1e-11 if not amp else 1e-5)
    assert moment_diff < (1e-11 if not amp else 1e-5)
    x, _ = batches[-1]
    final = {key: forward(net, x, mask, amp, monitor=True) for key, net in modules.items()}
    final_diff = {key: max_diff([primary[0]], [final["reference"][0]]) for key, primary in final.items()}
    assert final_diff["shifted-canonical"] < (1e-11 if not amp else 1e-5)
    assert final_diff["shifted-native"] > 2e-4
    assert exact(final["shifted-canonical"][1], final["reference"][1])
    assert exact(optim["reference-canonical"].unscaled_state(), reference.unscaled_state())
    assert exact([final["reference-canonical"][0]], [final["reference"][0]])
    assert all(float(s[0]) == WARM + STEPS for record in optim.values() for s in record.unscaled_moments())
    return {
        "native_arm": arm,
        "cpu_autocast_bf16": amp,
        "initial_max_abs_residual_diff": start_diff,
        "initial_route_sets_match": True,
        "final_max_abs_residual_diff": final_diff,
        "unscaled_canonical_state_max_abs_error": state_diff,
        "unscaled_canonical_adam_moment_max_abs_error": moment_diff,
        "first_step_canonical_clipping_and_geometry": first,
        "balanced_scales": recipe_scales(base, "balanced-native"),
        "native_optimizer_state_warm_steps_and_continuation": [WARM, STEPS],
        "same_nonzero_adamw_moments_and_steps_at_origin": True,
        "native_and_gauge_canonical_bitwise_state": exact(reference.unscaled_state(), canonical.unscaled_state()),
        "native_and_gauge_canonical_bitwise_residual": exact([final["reference"][0]], [final["shifted-canonical"][0]]),
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = [case(arm, amp) for arm in ("kam", "dot") for amp in (False, True)]
    wrapper = Path(__file__).with_name("gauge.py")
    with wrapper.open("rb") as f:
        wrapper_sha = file_digest(f, "sha256").hexdigest()
    receipt = {"device": "cpu", "torch": str(torch.__version__), "generator_seed": SEED,
               "generated_only": True, "runtime_arms": results, "gauge_source_sha256": wrapper_sha,
               "real_checkpoint_opened": False, "holdout_opened": False, "gpu_forwards": 0}
    with Path(argv[1]).open("x") as f:
        json.dump(receipt, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
