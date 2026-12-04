"""Find a finite same-norm probability edit with fixed evidence mass."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MassNeutralControl:
    status: str
    requested_norm: float
    ray_ceiling: float | None = None
    probabilities: np.ndarray | None = None
    write_delta: np.ndarray | None = None


def mass_neutral_control(probabilities, evidence, projected_values, target_write):
    """Compute a sufficient numerical control on four positive probabilities.

    The four projected values already include any fixed linear output map.
    This is a float64 check before issuing native attention. A missed ray does
    not rule out other rays when both basis writes are orthogonal to the target.
    """
    q = np.asarray(probabilities, dtype=np.float64)
    group = np.asarray(evidence)
    values = np.asarray(projected_values, dtype=np.float64)
    target = np.asarray(target_write, dtype=np.float64)
    if (q.shape != (4,) or group.shape != (4,) or group.dtype != np.bool_
            or values.ndim != 2 or values.shape[0] != 4 or values.shape[1] < 2
            or target.shape != (values.shape[1],)
            or not all(np.isfinite(item).all() for item in (q, values, target))
            or (q <= 0).any() or not np.isfinite(q.sum())):
        raise ValueError("control needs four positive weights and finite projected value vectors")

    dose = float(np.linalg.norm(target))
    if not np.isfinite(dose):
        raise ValueError("nonfinite target norm")
    if dose == 0.0:
        return MassNeutralControl("zero_target", dose)
    if group.all() or not group.any():
        return MassNeutralControl("pure_support", dose)

    basis = []
    mapped = []
    identity = np.eye(4)
    for members in (np.flatnonzero(group), np.flatnonzero(~group)):
        reference = members[0]
        for index in members[1:]:
            basis.append(identity[index] - identity[reference])
            mapped.append(values[index] - values[reference])
    basis = np.stack(basis)
    mapped = np.stack(mapped)
    if not np.isfinite(mapped).all():
        raise ValueError("nonfinite projected value differences")
    longest = np.abs(mapped).max()
    if longest == 0.0:
        return MassNeutralControl("degenerate_write_plane", dose)
    scaled = mapped / longest
    spectrum = np.linalg.svd(scaled, compute_uv=False)
    if spectrum[-1] <= 1e-10 * spectrum[0]:
        return MassNeutralControl("degenerate_write_plane", dose)

    a, b = scaled @ (target / dose)
    if a == b == 0.0:
        directions = ((basis[0], mapped[0]), (basis[1], mapped[1]))
    else:
        norm = np.hypot(a, b)
        coefficients = np.array([b / norm, -a / norm])
        directions = ((coefficients @ basis, coefficients @ mapped),)

    def capacity(direction):
        weights, write = direction
        write_norm = float(np.linalg.norm(write))
        positive = float(np.min(q[weights < 0] / -weights[weights < 0]))
        negative = float(np.min(q[weights > 0] / weights[weights > 0]))
        ray = write_norm * max(positive, negative)
        return ray, weights if positive >= negative else -weights, write if positive >= negative else -write

    ray, weights, write = max(map(capacity, directions), key=lambda result: result[0])
    if not np.isfinite(ray):
        return MassNeutralControl("numerical_guard", dose)
    if dose >= ray:
        return MassNeutralControl("outside_selected_ray", dose, ray)

    step = dose / np.linalg.norm(write)
    updated = q + step * weights
    observed_update = updated - q
    realized_write = observed_update @ (values - values[0])
    relative_norm = np.linalg.norm(realized_write) / dose
    orthogonality = np.dot(realized_write / dose, target / dose)
    mass_atol = 8.0 * abs(np.spacing(q.sum()))
    if (not (updated > 0).all() or not np.isfinite(realized_write).all()
            or abs(observed_update.sum()) > mass_atol or abs(observed_update[group].sum()) > mass_atol
            or abs(relative_norm - 1.0) > 1e-8 or abs(orthogonality) > 1e-8):
        return MassNeutralControl("numerical_guard", dose, ray)
    return MassNeutralControl("qualified_float64", dose, ray, updated, realized_write)
