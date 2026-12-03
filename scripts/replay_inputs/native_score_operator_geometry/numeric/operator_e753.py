"""Label-free maximum stock-weighted score-to-write response."""
import math

import numpy as np

ARMS = ("affine_top", "non_affine_top", "energy_residual")


def need(check, reason):
    if not check:
        raise ValueError("e753-" + reason)


def normalized(score, p):
    centered = score - p @ score
    norm = math.sqrt(float(p @ centered**2))
    need(norm > 1e-12, "nonzero-score-direction")
    return centered / norm


def principal_roles(keys, stock, values, projection, mass, chart, energy):
    p = stock / stock.sum()
    root = np.sqrt(p)
    u = root[:, None] * chart.scores
    need(np.linalg.norm(u.T @ u - np.eye(u.shape[1]), ord=np.inf) < 1e-7
         and np.max(np.abs(root @ u)) < 1e-8, "orthonormal-whitened-key-chart")
    ov = (projection @ values.T).T
    centered = ov - p @ ov
    jacobian = mass * centered.T * root
    _, s_a, v_a = np.linalg.svd(jacobian @ u, full_matrices=False)
    complement = jacobian - (jacobian @ u) @ u.T
    _, s_r, v_r = np.linalg.svd(complement, full_matrices=False)
    need(min(s_a[0], s_r[0]) > 1e-10, "nondegenerate-operator-directions")
    affine_query = chart.query_lifts @ v_a[0]
    affine = normalized((keys - keys[0]) @ affine_query, p)
    orthogonal = v_r[0] - u @ (u.T @ v_r[0])
    residual = normalized(orthogonal / root, p)
    original = normalized(energy, p)
    directions = np.stack((affine, residual, original))
    tangent = directions @ (p[:, None] * centered) * mass
    tangent_l2 = np.linalg.norm(tangent, axis=1)
    need(np.max(np.abs(directions @ p)) < 1e-8
         and np.max(np.abs((directions**2) @ p - 1)) < 1e-8
         and np.max(np.abs(u.T @ (root[:, None] * directions[1:].T))) < 2e-7
         and max(abs(tangent_l2[0] - s_a[0]), abs(tangent_l2[1] - s_r[0])) < 1e-8
         and tangent_l2[2] <= s_r[0] + 1e-8, "reconstructed-dose-subspace-and-singular-value")
    return directions, tangent_l2
