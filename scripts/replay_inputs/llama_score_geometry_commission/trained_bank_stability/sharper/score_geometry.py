"""Weighted score coordinates and predictive Fisher comparisons for a fixed bank."""

import numpy as np


def weighted_affine_basis(probability, keys):
    """Return the whitened constant and retained affine span."""
    p = np.asarray(probability, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    if k.ndim != 2 or p.shape != (len(k),) or not np.isfinite(k).all():
        raise ValueError("invalid fixed bank")
    if not np.isfinite(p).all() or np.any(p <= 0) or not np.isclose(p.sum(), 1., rtol=0, atol=2e-14):
        raise ValueError("strictly positive normalized score anchor required")
    p = p / p.sum()
    root = np.sqrt(p)
    matrix = np.column_stack((root, root[:, None] * (k - p @ k)))
    # Put the constant first, then use an SVD to decide the centered key rank.
    left, singular, _ = np.linalg.svd(matrix[:, 1:], full_matrices=False)
    threshold = 64 * np.finfo(float).eps * max(matrix.shape) * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    return root, np.column_stack((root, left[:, :rank])), rank


def score_spaces(probability, keys):
    """Return orthonormal affine and residual coordinates after removing constants."""
    root, affine, rank = weighted_affine_basis(probability, keys)
    basis, _ = np.linalg.qr(affine, mode="complete")
    if rank == 0 or rank == len(root) - 1:
        raise ValueError("both score spaces must be present")
    return basis[:, 1:rank+1] / root[:, None], basis[:, rank+1:] / root[:, None]


def project_score_residual(probability, keys, direction):
    root, affine, _ = weighted_affine_basis(probability, keys)
    whitened = root * direction
    return (whitened - affine @ (affine.T @ whitened)) / root


def common_dose(probability, directions, rms, finite_cap):
    """Use a common symmetric dose feasible for every proposed unit direction."""
    p = np.asarray(probability, dtype=np.float64)
    h = np.asarray(directions, dtype=np.float64)
    if rms <= 0 or finite_cap <= 0 or not np.isfinite(h).all():
        raise ValueError("positive finite dose limits and directions required")
    if np.max(np.abs(p @ h)) > 1e-10 or np.max(np.abs(p @ h**2 - 1)) > 1e-10:
        raise ValueError("paired directions must be centered unit-RMS")
    return min(rms, finite_cap / np.max(np.abs(h)))


def leading_fisher_mode(output_p, logit_jacobian):
    """Peak sensitivity in a declared orthonormal score basis."""
    p = np.asarray(output_p, dtype=np.float64)
    jacobian = np.asarray(logit_jacobian, dtype=np.float64)
    if (jacobian.ndim != 2 or p.shape != (len(jacobian),) or not np.isfinite(jacobian).all()
            or np.any(p < 0) or not np.isclose(p.sum(), 1., rtol=0, atol=2e-14)):
        raise ValueError("invalid predictive Fisher operands")
    centered = jacobian - (p @ jacobian)[None, :]
    _, singular, vectors = np.linalg.svd(np.sqrt(p)[:, None] * centered, full_matrices=False)
    direction = vectors[0]
    return singular[0], direction if direction[np.argmax(np.abs(direction))] >= 0 else -direction


def tilted_distribution(probability, shift):
    score = np.log(probability) + shift
    weight = np.exp(score - score.max())
    return weight / weight.sum()


def target_gain(probability, logit_edit, target):
    """Exact target correction, forward KL cost, and held NLL gain."""
    p, d = np.asarray(probability, dtype=np.float64), np.asarray(logit_edit, dtype=np.float64)
    anchor = np.max(d)
    log_ratio = anchor + np.log(p @ np.exp(d - anchor))
    mean = p @ d
    return (d[target] - mean, log_ratio - mean, d[target] - log_ratio)
