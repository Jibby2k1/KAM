from unittest import TestCase, main

import numpy as np

from grade_evidence_specific import BANDS, DIRECTIONS, GEOMETRY, METRICS, ROUTES, grade


class EvidenceSpecificGradeTest(TestCase):
    def setUp(self):
        self.stock = np.full((*GEOMETRY, 3), 2.)
        self.edited = np.full((*GEOMETRY, 3, 2, 3), 2.)
        self.untouched = np.full((24, 3), 3.)
        self.kl = np.zeros((*GEOMETRY, 3, 2))
        self.bands = [BANDS[0]] * 12 + [BANDS[1]] * 12
        protected, sham = (DIRECTIONS.index(x) for x in ("protected", "sham"))
        self.edited[..., protected, 0, :2] = 1.9
        self.edited[..., protected, 1, :2] = 2.1
        self.edited[..., sham, 0, :2] = 1.92
        self.edited[..., sham, 1, :2] = 2.08
        self.edited[..., sham, 0, 2] = 1.9
        self.edited[..., sham, 1, 2] = 2.1

    def test_known_whole_cohort_effect(self):
        report = grade(self.stock, self.edited, self.untouched, self.kl, self.bands)
        for route in ROUTES:
            values = [report["paired_primary_effects"][f"{route}.{metric}"]["mean"] for metric in METRICS]
            np.testing.assert_allclose(values, (.10, .02, .10, .12), rtol=0, atol=1e-12)
            self.assertTrue(report["decision"]["by_route"][route]["passes_registered_route_test"])
        self.assertFalse(report["decision"]["independent_confirmation_authorized"])

    def test_removed_even_disturbance_is_not_erased(self):
        protected = DIRECTIONS.index("protected")
        self.edited[..., protected, :, 2] = 2.15
        report = grade(self.stock, self.edited, self.untouched, self.kl, self.bands)
        for route in ROUTES:
            result = report["decision"]["by_route"][route]
            self.assertFalse(result["conditions"]["protected_removed_disturbance_reduced"])
            self.assertFalse(result["passes_registered_route_test"])
        self.assertAlmostEqual(report["native_signed_gain_route_direction_view"][0][protected][2], 0.)

    def test_noninferiority_boundary_requires_margin(self):
        protected = DIRECTIONS.index("protected")
        self.edited[..., protected, 0, :2] = 1.95
        self.edited[..., protected, 1, :2] = 2.05
        report = grade(self.stock, self.edited, self.untouched, self.kl, self.bands)
        self.assertFalse(report["decision"]["by_route"]["top4-odd"]["conditions"]
                         ["protected_evidence_present_gain_preserved_vs_sham"])

    def test_no_partial_role(self):
        with self.assertRaises(ValueError):
            grade(self.stock[:-1], self.edited, self.untouched, self.kl, self.bands)
        with self.assertRaises(ValueError):
            grade(self.stock, self.edited, self.untouched, self.kl, [BANDS[0]] * 24)

    def test_invalid_native_scores(self):
        self.edited[0, 0, 0, 0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            grade(self.stock, self.edited, self.untouched, self.kl, self.bands)


if __name__ == "__main__":
    main()
