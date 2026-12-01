"""Use a realized optimizer displacement and match the comparison rotation geometry."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Options:
    minimum_conflict_cosine: float
    minimum_projected_direction_norm: float
    noise_tangent_floor: float
    postcast_relative_norm_tol: float
    postcast_angle_cosine_tol: float
    postcast_guard_dot_normalized_tol: float


@dataclass(frozen=True)
class Rotation:
    reason: str
    target: torch.Tensor
    placebo: torch.Tensor
    tangent_fallback: bool = False
    prospective_cosine: float | None = None


def tangent_noise(u, noise, floor):
    tangent = noise - torch.dot(u, noise) * u
    if float(tangent.norm()) > floor:
        return tangent / tangent.norm(), False
    # Least-aligned coordinate is deterministic, including exact ordinal ties.
    base = torch.zeros_like(u)
    base[torch.argmin(u.abs())] = 1
    tangent = base - torch.dot(u, base) * u
    assert float(tangent.norm()) > floor
    return tangent / tangent.norm(), True


def rotate(delta, guard, noise, config):
    if delta.ndim != 1 or delta.shape != guard.shape or delta.shape != noise.shape:
        raise ValueError("expected identically sized flat displacement, guard and noise")
    if delta.numel() == 0 or not all(t.is_floating_point() for t in (delta, guard, noise)):
        raise ValueError("expected nonempty real-valued vectors")
    d, g, n = (v.detach().to(torch.float64) for v in (delta, guard, noise))
    if not all(bool(torch.isfinite(x).all()) for x in (d, g, n)):
        raise ValueError("nonfinite update input")
    r, q = d.norm(), g.norm()
    if not bool(torch.isfinite(r)) or not bool(torch.isfinite(q)):
        raise ValueError("nonfinite update or guard norm")
    if float(r) == 0.0:
        return Rotation("zero-step", d, d)
    if float(q) == 0.0:
        return Rotation("zero-guard", d, d)
    u, h = d / r, g / q
    bad = torch.dot(u, h)
    if float(bad) <= config.minimum_conflict_cosine:
        return Rotation("no-positive-conflict", d, d)
    tangent_length = (u - bad * h).norm()
    if float(tangent_length) <= config.minimum_projected_direction_norm:
        return Rotation("near-collinear", d, d)
    v = (u - bad * h) / tangent_length
    cosine = torch.dot(u, v)
    orthogonal, fallback = tangent_noise(u, n, config.noise_tangent_floor)
    placebo = cosine * u + (1 - cosine.square()).clamp(min=0).sqrt() * orthogonal
    return Rotation("edited", r * v, r * placebo, fallback, float(cosine))


def flatten(chunks):
    return torch.cat([x.detach().reshape(-1).to(torch.float64) for x in chunks])


def measured(proposal, committed, guard):
    def safe_cos(a, b):
        den = a.norm() * b.norm()
        return float(torch.dot(a, b) / den) if float(den) else 0.0

    before, after = float(proposal.norm()), float(committed.norm())
    return {
        "proposal_l2": before,
        "committed_l2": after,
        "relative_norm_error": abs(after - before) / before if before else 0.0,
        "angle_cosine": safe_cos(proposal, committed),
        "normalized_guard_dot": safe_cos(guard, committed),
        "plain_guard_dot": float(torch.dot(guard, committed)),
    }


@torch.no_grad()
def commit(parameters, before, projected, choice):
    if choice not in ("native", "target", "angle-placebo"):
        raise ValueError(choice)
    if choice != "native" and projected.reason == "edited":
        displacement = projected.target if choice == "target" else projected.placebo
        sizes = [p.numel() for p in parameters]
        for p, original, delta in zip(parameters, before, displacement.split(sizes), strict=True):
            p.copy_(original.double() + delta.reshape_as(original))
    return flatten(tuple(p.detach().double() - old.double()
                         for p, old in zip(parameters, before, strict=True)))
