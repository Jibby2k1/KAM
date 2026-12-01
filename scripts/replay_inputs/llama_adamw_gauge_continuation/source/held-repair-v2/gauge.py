"""Coordinate transforms and matched AdamW continuation for native residual adapters."""
from collections import OrderedDict
from copy import deepcopy
from math import log2

import torch
from torch import nn


def inner_parameter(adapter):
    if adapter.arm == "kam":
        return "experts.values"
    if adapter.arm == "dot":
        return "out.weight"
    raise ValueError("expected a native KAM or dot residual adapter")


def recipe_scales(adapters, mode):
    """Return one positive scale per named Parameter, frozen from the checkpoint."""
    scales = OrderedDict((key, 1.0) for key, _ in adapters.named_parameters())
    for site, adapter in enumerate(adapters):
        inside = inner_parameter(adapter)
        exponent = 0
        if mode in ("shifted-native", "shifted-canonical"):
            exponent = 2
        elif mode == "balanced-native":
            p = dict(adapter.named_parameters())
            inner, outer = [float(p[name].detach().double().square().mean().sqrt())
                            for name in (inside, "up.weight")]
            if not 0 < min(inner, outer):
                raise ValueError("balance requires nonzero trained factors")
            exponent = max(-3, min(3, round(0.5 * log2(outer / inner))))
        elif mode not in ("reference", "reference-canonical"):
            raise ValueError(mode)
        a = 2.0**exponent
        scales[f"{site}.{inside}"] = a
        scales[f"{site}.up.weight"] = 1 / a
    return scales


def original_state(optimizer, expected_step):
    """Check complete nonzero-age AdamW state with the historical single param group."""
    state = optimizer.state_dict()
    groups = state["param_groups"]
    assert len(groups) == 1
    parameters = groups[0]["params"]
    assert len(set(parameters)) == len(parameters) and set(parameters) == set(state["state"])
    assert not groups[0]["amsgrad"] and not groups[0]["maximize"]
    for index in parameters:
        item = state["state"][index]
        assert set(item) == {"step", "exp_avg", "exp_avg_sq"}
        assert float(item["step"]) == expected_step
    return state


@torch.no_grad()
def transform_loaded_moments(optimizer, pairs, scales):
    for (name, p), scale in zip(pairs, scales.values(), strict=True):
        slot = optimizer.state[p]
        assert slot["exp_avg"].shape == slot["exp_avg_sq"].shape == p.shape, name
        slot["exp_avg"].mul_(1 / scale)
        slot["exp_avg_sq"].mul_(1 / (scale * scale))


@torch.no_grad()
def set_tensors(pairs, values, scales):
    for (name, p), value in zip(pairs, values, strict=True):
        p.copy_(value * scales[name])


class GaugeAdamW:
    """Use common-coordinate clipping and either native or pulled-back optimizer steps."""

    def __init__(self, adapters, payload, mode, *, native_fused, expected_step):
        self.adapters = adapters
        self.pairs = tuple(adapters.named_parameters())
        self.scales = recipe_scales(adapters, mode)
        self.canonical = mode in ("reference-canonical", "shifted-canonical")
        if self.canonical:
            self.masters = tuple(nn.Parameter(p.detach().clone()) for _, p in self.pairs)
        else:
            self.masters = tuple(p for _, p in self.pairs)
        self.optimizer = torch.optim.AdamW(self.masters, fused=native_fused, foreach=False)
        self.optimizer.load_state_dict(deepcopy(payload))
        group = self.optimizer.param_groups[0]
        group["fused"] = native_fused
        group["foreach"] = False
        original_state(self.optimizer, expected_step)
        with torch.no_grad():
            if not self.canonical:
                for name, p in self.pairs:
                    p.mul_(self.scales[name])
                transform_loaded_moments(self.optimizer, self.pairs, self.scales)
            else:
                set_tensors(self.pairs, self.masters, self.scales)

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)
        if self.canonical:
            for _, p in self.pairs:
                p.grad = None

    def unscaled_state(self):
        return tuple(p.detach() / self.scales[name] for name, p in self.pairs)

    def unscaled_moments(self):
        output = []
        for (name, _), p in zip(self.pairs, self.masters, strict=True):
            a = 1 if self.canonical else self.scales[name]
            item = self.optimizer.state[p]
            output.append((item["step"].detach().clone(),
                           item["exp_avg"].detach() * a,
                           item["exp_avg_sq"].detach() * (a * a)))
        return tuple(output)

    @torch.no_grad()
    def step(self, lr, *, max_norm=1.0):
        """Log the pre-clip canonical norm. All recipes clip in these same coordinates."""
        assert torch.isfinite(torch.tensor(lr)) and lr > 0 and max_norm > 0
        canonical_grads = []
        for name, p in self.pairs:
            assert p.grad is not None, name
            canonical_grads.append(p.grad * self.scales[name])
        device, dtype = canonical_grads[0].device, canonical_grads[0].dtype
        assert all(x.device == device and x.dtype == dtype for x in canonical_grads)
        total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(q)
                                                       for q in canonical_grads]))
        coefficient = (max_norm / (total + 1e-6)).clamp(max=1)
        for (name, _), master, grad in zip(self.pairs, self.masters, canonical_grads, strict=True):
            scale = 1.0 if self.canonical else self.scales[name]
            master.grad = grad.mul(coefficient / scale)
        self.optimizer.param_groups[0]["lr"] = lr
        self.optimizer.step()
        if self.canonical:
            set_tensors(self.pairs, self.masters, self.scales)
        return total, coefficient


def displacement(first, second):
    return tuple(y - x for x, y in zip(first, second, strict=True))


def update_geometry(reference, treatment):
    """CPU/diagnostic only: compare canonical directions at the same starting point."""
    def product(a, b):
        return sum((x.double() * y.double()).sum() for x, y in zip(a, b, strict=True))

    ref_norm = product(reference, reference).sqrt()
    alt_norm = product(treatment, treatment).sqrt()
    assert 0 < ref_norm and 0 < alt_norm
    cosine = product(reference, treatment) / (ref_norm * alt_norm)
    ratio = ref_norm / alt_norm
    matched = tuple(value * ratio.to(dtype=value.dtype) for value in treatment)
    return matched, {"reference_step_l2": float(ref_norm), "treatment_step_l2": float(alt_norm),
                     "treatment_step_cosine": float(cosine), "matched_step_l2": float(product(matched, matched).sqrt())}
