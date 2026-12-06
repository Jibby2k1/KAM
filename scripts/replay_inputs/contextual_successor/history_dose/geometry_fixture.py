"""Numerically audit the crossed unit-vector decomposition."""
import numpy as np

rng = np.random.default_rng(472617)
vectors = rng.normal(size=(4, 128, 768))
vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
q_full, q_short, k_full, k_short = vectors
dot = lambda a,b: np.einsum("nd,nd->n",a,b)
interaction = (dot(q_full,k_full)-dot(q_short,k_full)
               -dot(q_full,k_short)+dot(q_short,k_short))
np.testing.assert_allclose(interaction,dot(q_full-q_short,k_full-k_short),rtol=0,atol=1e-14)
print("128-dimensionality-matched cases satisfy the crossed cosine decomposition within 1e-14.")
