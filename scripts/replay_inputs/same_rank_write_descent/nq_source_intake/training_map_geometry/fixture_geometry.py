from hashlib import sha256
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from measure_trajectory import read_private
from trajectory_geometry import AGES, angle, distances, maps, pairwise_distances, radius_to_connect, route_geometry


class TrajectoryGeometryFixture(unittest.TestCase):
    def setUp(self):
        self.basis = torch.eye(4, 2, dtype=torch.float64)
        self.coefficients = {age: torch.eye(2, dtype=torch.float32) * age for age in AGES}

    def test_coordinate_gauge(self):
        transform = torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float32)
        original = maps(self.basis, self.coefficients, width=4, rank=2)
        rotated = maps(self.basis @ transform.double(),
                       {age: transform.T @ value for age, value in self.coefficients.items()},
                       width=4, rank=2)
        for age in AGES:
            torch.testing.assert_close(original[age], rotated[age], rtol=0, atol=0)
        summary = distances(rotated)
        self.assertAlmostEqual(summary["endpoint_over_sampled_path"], 1)
        self.assertAlmostEqual(summary["snapshots"]["32"]["singular_energy_participation"], 2)
        self.assertIsNone(summary["snapshots"]["0"]["singular_energy_participation"])
        self.assertAlmostEqual(summary["segments"]["16-32"]["length_per_exposure"], math.sqrt(2))

    def test_route_geometry_distinguishes_scale_and_direction(self):
        original = maps(self.basis, self.coefficients, width=4, rank=2)
        orthogonal = maps(self.basis.roll(2, 0), self.coefficients, width=4, rank=2)
        separate = route_geometry(original, orthogonal)
        self.assertEqual(separate["same_age"]["32"]["direction_angle_degrees"], 90)
        self.assertAlmostEqual(separate["normalized_closed_distance_graph"]["separation_window_width"], math.sqrt(2))
        matrix = separate["normalized_closed_distance_graph"]["normalized_frobenius_distance"]
        self.assertEqual(len(matrix), 8)
        self.assertEqual(matrix[0][0], 0)
        self.assertAlmostEqual(matrix[0][3], 0)
        self.assertAlmostEqual(matrix[0][7], math.sqrt(2))
        self.assertEqual(matrix[0][7], matrix[7][0])
        rescaled = route_geometry(original, {age: point * 2 for age, point in original.items()})
        self.assertGreater(rescaled["same_age"]["32"]["frobenius_distance"], 0)
        self.assertAlmostEqual(rescaled["normalized_closed_distance_graph"]["separation_window_width"], 0)

    def test_radius_and_degenerate_checkpoints(self):
        points = [torch.tensor([position], dtype=torch.float64) for position in (1, 0, 3, 7)]
        self.assertEqual(radius_to_connect(pairwise_distances(points)), 4)
        original = maps(self.basis, self.coefficients, width=4, rank=2)
        with_zero = original | {4: original[0]}
        result = route_geometry(original, with_zero)
        self.assertIsNone(result["normalized_closed_distance_graph"])
        self.assertIsNone(angle(original[0], original[8]))

    def test_bad_basis_and_zero_anchor(self):
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            maps(2 * self.basis, self.coefficients, width=4, rank=2)
        with self.assertRaisesRegex(ValueError, "common map"):
            maps(self.basis, self.coefficients | {0: self.coefficients[4]}, width=4, rank=2)

    def test_private_hash_and_permissions(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "tape"
            source.write_bytes(b"generated sealed bytes")
            source.chmod(0o600)
            digest = sha256(source.read_bytes()).hexdigest()
            self.assertEqual(read_private(source, digest), b"generated sealed bytes")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                read_private(source, "e" * 64)
            source.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "owner-only"):
                read_private(source, digest)


if __name__ == "__main__":
    unittest.main()
