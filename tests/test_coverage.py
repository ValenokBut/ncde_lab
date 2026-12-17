import unittest

import numpy as np

from ncde.bounds.coverage import (
    calculate_radii,
    dense_signed_areas,
    dido_arc,
    gen_completions,
)
from ncde.bounds.dido import DidoGeometry


class CertificateGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = DidoGeometry("cpu", steps=45001)

    def test_dido_witness_saturates_support(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            d = rng.normal(size=3)
            L = np.linalg.norm(d) * rng.uniform(1.05, 3.0)
            c = rng.normal(size=3)
            w = np.array([c[2], -c[1], c[0]])
            p = dido_arc(np.zeros(3), d, w, L, 256, 1)
            x = dido_arc(np.zeros(3), d, w, L, 256, -1)
            a = dense_signed_areas(p, [0, 256])[0]
            b = dense_signed_areas(x, [0, 256])[0]
            expected = float(
                calculate_radii(
                    self.geo,
                    np.stack((np.zeros(3), d)),
                    np.array([1.0]),
                    np.array([L]),
                    c[None, None, :],
                    "cpu",
                )[0][0]
            )
            self.assertAlmostEqual(float(np.dot(c, a)) / expected, 1.0, delta=0.001)
            self.assertAlmostEqual(float(np.dot(c, b)) / expected, -1.0, delta=0.001)
            self.assertLessEqual(
                np.linalg.norm(np.diff(p, axis=0), axis=-1).max() * 256, L * (1 + 1e-8)
            )

    def test_witness_preserves_knots_and_speed(self):
        pts = np.array([[0, 0, 0], [1, 0.2, -0.1], [1.2, 0.9, 0.4], [1.5, 0.9, 1.3]], float)
        h = np.array([0.2, 0.3, 0.5])
        L = np.array([11.0, 10.0, 10.0])
        rng = np.random.default_rng(5)
        c = rng.normal(size=(len(h), 3))
        P, labels, max_ratio = gen_completions(pts, L, h, c, 32, 2, seed=8)
        self.assertEqual(P.shape, (6, 3 * 32 + 1, 3))
        self.assertLessEqual(max_ratio, 1.00001)
        np.testing.assert_allclose(
            P[:, ::32], np.broadcast_to(pts, (len(P), len(pts), 3)), atol=1e-6
        )
        self.assertEqual(labels[0], "directed_plus")

    def test_area_inversion_and_speed_feasibility(self):
        path = np.array([[0.0, 0.0, 0.0], [0.3, 0.3, 0.0], [0.7, 0.3, 0.0], [1, 0.0, 0.0]])
        a = dense_signed_areas(path, [0, 3])[0]
        self.assertLess(float(a[0]), 0.0)
        # Collapsing speed budget to the secant length forces R=0.
        R, _ = calculate_radii(
            self.geo,
            path[[0, 3]],
            np.array([1.0]),
            np.array([1.0]),
            np.array([[[1.0, 0.0, 0.0]]]),
            "cpu",
        )
        self.assertLessEqual(float(R[0]), 1e-10)

    def test_3d_area_is_independent_of_translation(self):
        s = np.linspace(0, 1, 100)
        p = np.stack([s, np.sin(np.pi * s) * 0.2, s * s], axis=1)
        left = dense_signed_areas(p, [0, 99])
        right = dense_signed_areas(p + np.array([10, -4, 8]), [0, 99])
        np.testing.assert_allclose(left, right, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
