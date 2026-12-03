"""Generated controls for the paired score and output analysis."""
import numpy as np

from score_geometry import (common_dose, leading_fisher_mode, project_score_residual,
                            score_spaces, target_gain, tilted_distribution)

p = np.array([1, 3, 2, 10]) / 16
k = np.array([[-1, 0], [0, 1], [1, 1], [2, 0]])
a, r = score_spaces(p, k)
np.testing.assert_allclose(p @ a, 0, atol=1e-14)
np.testing.assert_allclose(p @ r, 0, atol=1e-14)
np.testing.assert_allclose(a.T @ (p[:, None] * a), np.eye(2), atol=1e-14)
np.testing.assert_allclose(a.T @ (p[:, None] * r), 0, atol=1e-14)
test_score = np.array([2., 1., 9., -2.])
np.testing.assert_allclose(project_score_residual(p, k, test_score),
                           r @ (r.T @ (p * test_score)), atol=1e-14)
directions = np.column_stack((a[:, 0], r[:, 0]))
dose = common_dose(p, directions, rms=.25, finite_cap=.125)
assert np.max(np.abs(dose * directions)) <= .125000000001
np.testing.assert_allclose(p @ (dose * directions)**2, dose**2, atol=1e-14)

logit_matrix = np.array([[1., 0.], [-1., 0.], [0., 2.], [0., -2.]])
output = np.full(4, .25)
s, axis = leading_fisher_mode(output, logit_matrix)
np.testing.assert_allclose([s, *axis], [np.sqrt(2), 0, 1], atol=1e-14)
np.testing.assert_allclose(leading_fisher_mode(output, logit_matrix + 3)[0], s, atol=1e-14)
delta = np.array([.5, -.25, .125, -.5])
correction, cost, gain = target_gain(p, delta, 2)
assert cost > 0
np.testing.assert_allclose(correction - cost, gain, atol=1e-14)
np.testing.assert_allclose(np.log(tilted_distribution(p, delta)[2] / p[2]), gain, atol=1e-14)
print("Checked score subspaces, a common signed score cap, Fisher response, and held loss identity.")
