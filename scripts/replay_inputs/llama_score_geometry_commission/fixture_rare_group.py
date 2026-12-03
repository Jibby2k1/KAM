"""Verify matched initial masses and conditioning on a known bank."""

import numpy as np

from rare_group import highest_stock_split, hold_conditional, interventions, score_diagnostics

p = np.array([.40, .01, .30, .01, .28])
q = np.array([.16, .30, .27, .04, .23])
rare = np.array([0., 1., 0., 1., 0.])
fixed = hold_conditional(p, q, rare)
np.testing.assert_allclose(fixed @ rare, .02, atol=1e-15)
np.testing.assert_allclose(fixed[rare==1]/.02, q[rare==1]/.34, atol=1e-15)
np.testing.assert_allclose(fixed[rare==0]/.98, q[rare==0]/.66, atol=1e-15)
control = highest_stock_split(p, np.array([True, True, True, True, False]), .02)
np.testing.assert_allclose(control, [.05, 0., 0., 0., 0.], atol=1e-15)
np.testing.assert_allclose(p @ control, p @ rare, atol=1e-15)
arms, group, dose = interventions(p, np.array([0., 10., 0., 10., 0.]), [(0, 4)], 1., .5)
assert dose == .05
np.testing.assert_allclose(group, rare, atol=1e-15)
np.testing.assert_allclose(np.log(arms["energy"][1]/arms["energy"][0]) - np.log(p[1]/p[0]), .5)
np.testing.assert_allclose(arms["rare_mass_held"] @ rare, .02, atol=1e-15)
np.testing.assert_allclose(score_diagnostics(p, arms["energy"]), [np.sqrt(.02 * .98) * .5, .5])
np.testing.assert_allclose(score_diagnostics(p, arms["rare_mass_held"]), [0., 0.], atol=1e-15)
print("Checked conditional preservation, equal stock mass, and finite score cap.")
