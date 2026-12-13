"""Projection of probability vectors onto a segment in a fixed Fisher metric."""

import torch


def project(C, D, P, B):
    """Return Q, t, raw_t and squared Fisher residual for each vocabulary row.

    Inputs share shape (..., V) and contain normalized float64 probabilities.
    B must be strictly positive. Call audit_projection for numerical checks.
    With identical endpoints both reported coefficients are zero by convention.
    """
    if C.ndim == 0 or C.shape[-1] == 0:
        raise ValueError("Expected at least one vocabulary entry")
    for x in (C, D, P, B):
        if x.dtype != torch.float64:
            raise TypeError("Projection requires torch.float64 inputs")
        if x.shape != C.shape or x.device != C.device:
            raise ValueError("All inputs must have identical shapes and devices")

    # Scale the whitened axis before squaring to keep very short axes measurable.
    root = B.sqrt()
    axis = (D - C) / root
    scale = axis.abs().amax(dim=-1)
    degenerate = scale == 0
    safe_scale = torch.where(degenerate, 1.0, scale)
    unit = axis / safe_scale.unsqueeze(-1)
    target = ((P - C) / root) / safe_scale.unsqueeze(-1)
    dot = (target * unit).sum(dim=-1)
    norm2 = unit.square().sum(dim=-1)
    raw_t = dot / torch.where(degenerate, 1.0, norm2)
    t = raw_t.clamp(0.0, 1.0)
    # Preserve tiny positive endpoint probabilities even when D is much smaller.
    weight = t.unsqueeze(-1)
    Q = (1.0 - weight) * C + weight * D
    residual2 = ((P - Q) / root).square().sum(dim=-1)
    return Q, t, raw_t, residual2


@torch.no_grad()
def audit_projection(C, D, P, B, result):
    """Check a chunk of strictly positive forecasts. Raises on a failed check."""
    Q, t, raw_t, residual2 = result
    if Q.shape != C.shape or any(x.shape != C.shape[:-1] for x in result[1:]):
        raise ValueError("Projection output shape mismatch")

    def close(a, b):
        return torch.isclose(a, b, rtol=1e-11, atol=1e-12).all()

    direction = D - C
    residual = P - Q
    # Half the negative derivative of the squared error at the returned point.
    slope = ((residual / B) * direction).sum(-1)
    # Allow absolute roundoff in the forecasts, scaled by the local weights.
    magnitude = (((P + Q) / B) * direction.abs()).sum(-1)
    tol = 1e-11 * magnitude + 1e-14
    same = (C == D).all(-1)
    again = project(C, D, Q, B)[0]
    checks = {
        "positive": torch.stack([(x > 0).all() for x in (C, D, P, B, Q)]).all(),
        "normalization": torch.stack([
            ((x.sum(-1) - 1).abs() <= 1e-11).all() for x in (C, D, P, B, Q)
        ]).all(),
        "finite": torch.stack([torch.isfinite(x).all() for x in (*result, slope, tol)]).all(),
        "clip": (t == raw_t.clamp(0.0, 1.0)).all(),
        "coincident": ((~same) | (raw_t == 0)).all(),
        "segment": close(Q, torch.lerp(C, D, t.unsqueeze(-1))),
        "idempotence": close(again, Q),
        "restoration": close(Q + residual, P),
        "distance": close(residual2, ((residual / B) * residual).sum(-1)),
        "nonnegative": (residual2 >= 0).all(),
        "left or interior": ((t == 1) | (slope <= tol)).all(),
        "right or interior": ((t == 0) | (slope >= -tol)).all(),
    }
    flags = torch.stack(list(checks.values())).tolist()
    failed = [k for k, ok in zip(checks, flags) if not ok]
    if failed:
        raise AssertionError("Projection check failed for " + ", ".join(failed))
