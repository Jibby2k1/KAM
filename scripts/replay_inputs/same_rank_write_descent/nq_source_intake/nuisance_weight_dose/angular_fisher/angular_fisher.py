"""Solve the two-coordinate equal-angle quadratic and report its numerical certificate."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CircleMinimum:
    coordinates: np.ndarray
    shift: float
    cost: float
    stationarity_residual_l1: float
    shifted_eigenvalue_deficit: float
    numerical_gap_bound: float


def circle_minimum(matrix, linear):
    """Minimize xᵀ H x + 2 lᵀ x on the two-coordinate unit circle."""
    matrix = np.asarray(matrix, dtype=np.float64)
    linear = np.asarray(linear, dtype=np.float64)
    if (matrix.shape != (2, 2) or linear.shape != (2,) or not np.isfinite(matrix).all()
            or not np.isfinite(linear).all() or not np.array_equal(matrix, matrix.T)):
        raise ValueError("expected a finite symmetric two-coordinate quadratic")

    scale = float(max(abs(matrix).max(), abs(linear).max()))
    if scale == 0.:
        return CircleMinimum(np.array([1., 0.]), 0., 0., 0., 0., 0.)
    coefficient, slope = matrix / scale, linear / scale
    values, axes = np.linalg.eigh(coefficient)
    rotated = axes.T @ slope
    gaps = values - values[0]
    floors = 16. * np.finfo(np.float64).eps
    bottom = gaps <= floors
    regular = np.zeros(2, dtype=np.float64)
    regular[~bottom] = -rotated[~bottom] / gaps[~bottom]
    if np.linalg.norm(rotated[bottom]) <= floors and np.linalg.norm(regular) <= 1.:
        # At the least PSD shift, complete the norm in an unconstrained bottom eigenspace.
        direction = axes @ regular
        minimizers = axes[:, bottom]
        projector = minimizers @ minimizers.T
        axis = projector[:, int(np.argmax(np.diag(projector)))]
        direction += np.sqrt(max(0., 1. - regular @ regular)) * axis / np.linalg.norm(axis)
        delta = 0.
    else:
        # On the positive-shift branch, the secular equation is monotone.
        lo, hi = 0., max(1., 2. * np.linalg.norm(rotated))
        for _ in range(120):
            mid = (lo + hi) / 2.
            if np.linalg.norm(rotated / (gaps + mid)) > 1.:
                lo = mid
            else:
                hi = mid
        delta = (lo + hi) / 2.
        direction = axes @ (-rotated / (gaps + delta))
    direction /= np.linalg.norm(direction)
    scaled_shift = float(delta - values[0])
    residual = float(np.abs(coefficient @ direction + scaled_shift * direction + slope).sum())
    deficit = max(0., -float(values[0] + scaled_shift))
    shift = float(scale * scaled_shift)
    cost = float(direction @ matrix @ direction + 2. * linear @ direction)
    return CircleMinimum(direction, shift, cost, residual * scale, deficit * scale,
                         4. * (residual + deficit) * scale)


def same_angle_minimum(fisher, alignment):
    """Coordinates (g,u,v) are orthonormal. Fix <g,d>=alignment and ||d||=1."""
    fisher = np.asarray(fisher, dtype=np.float64)
    if (fisher.shape != (3, 3) or not np.isfinite(fisher).all()
            or not np.array_equal(fisher, fisher.T) or not 0. <= alignment < 1.):
        raise ValueError("expected a finite symmetric Gram and an interior slope match")
    perpendicular = np.sqrt((1. - alignment) * (1. + alignment))
    quadratic = circle_minimum((perpendicular * perpendicular) * fisher[1:, 1:],
                               alignment * perpendicular * fisher[1:, 0])
    direction = np.r_[alignment, perpendicular * quadratic.coordinates]
    return direction, float(direction @ fisher @ direction), quadratic


def choose_in_nominal_span(ideal_gram, chord_fisher):
    """Return coefficients in the saved full/protected/sham directions.

    The Fisher matrix is a represented secant estimate assigned to those
    nominal axes. The resulting candidate still needs physical verification.
    """
    ideal_gram = np.asarray(ideal_gram, dtype=np.float64)
    chord_fisher = np.asarray(chord_fisher, dtype=np.float64)
    for matrix in (ideal_gram, chord_fisher):
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix, matrix.T)):
            raise ValueError("expected symmetric finite three-coordinate Grams")
    if not np.allclose(np.diag(ideal_gram), 1., rtol=0., atol=1e-10):
        raise ValueError("the saved directions must have unit norm")
    if not np.isclose(ideal_gram[0, 1], ideal_gram[0, 2], rtol=0., atol=1e-10):
        raise ValueError("the saved protected and sham directions must match alignment")
    ideal_spectrum = np.linalg.eigvalsh(ideal_gram)
    if ideal_spectrum[0] <= 1e-8 * ideal_spectrum[-1]:
        raise ValueError("the nominal span does not identify three stable axes")
    transform = np.linalg.cholesky(ideal_gram).T
    inverse = np.linalg.solve(transform, np.eye(3))
    fisher = inverse.T @ chord_fisher @ inverse
    fisher = (fisher + fisher.T) / 2.
    scale = np.max(np.abs(fisher))
    if scale == 0. or np.linalg.eigvalsh(fisher)[0] < -1e-10 * scale:
        raise ValueError("expected nonzero predictive energy and a positive semidefinite Gram")
    coordinates, cost, certificate = same_angle_minimum(fisher, ideal_gram[0, 1])
    coefficients = inverse @ coordinates
    return coefficients, cost, certificate
