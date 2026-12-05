"""Construct linear, symmetric and mixed finite responses on the fixed aggregate shape."""
import unittest

import numpy as np

from signed_disturbance import aggregate, channels


class Fixture(unittest.TestCase):
    def test_channels(self):
        one = channels(np.array([2., 2., 2., -2.]), np.array([-2., 2., 0., 4.]))
        np.testing.assert_array_equal(one["odd_magnitude"], [2., 0., 1., 3.])
        np.testing.assert_array_equal(one["even_magnitude"], [0., 2., 1., 1.])
        np.testing.assert_array_equal(one["excess_even_magnitude"], [0., 2., 0., 0.])
        np.testing.assert_array_equal(one["disturbance"], [2., 2., 1., 3.])
        np.testing.assert_array_equal(one["strict_even_fraction"], [False, True, False, False])

    def test_full_paired_roster(self):
        stock = np.full((24, 3, 2, 3), 2.)
        edited = np.full((24, 3, 2, 3, 2, 3), 2.)
        # Protected responds in the same direction at both signs. Sham responds in opposite directions.
        edited[..., 1, :, 2] += .25
        edited[..., 2, 0, 2] += .5
        edited[..., 2, 1, 2] -= .5
        result = aggregate(stock, edited, np.full((24, 3), 2.), np.zeros((24, 3, 2, 3, 2)),
                           ["2k-4k"]*12 + ["4k-8k"]*12)
        for route in result["contrasts"].values():
            self.assertEqual(route["odd_magnitude"]["sham_minus_protected"], .5)
            self.assertEqual(route["excess_even_magnitude"]["sham_minus_protected"], -.25)
            self.assertEqual(route["disturbance"]["sham_minus_protected"], .25)
        self.assertEqual(result["bootstrap"]["simultaneous_half_width"], 0.)

if __name__ == "__main__":
    unittest.main()
