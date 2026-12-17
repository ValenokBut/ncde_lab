import unittest

import numpy as np
import torch

from ncde.robustness import epsilon as ae


class ToyCDE(torch.nn.Module):
    """Smooth two-class area-dependent black box to test white-box PGD."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        dx = x[:, 1:, :] - x[:, :-1, :]
        area = (x[:, :-1, 0] * dx[:, :, 1] - x[:, :-1, 1] * dx[:, :, 0]).sum(1)
        z = area + self.dummy * 0
        return torch.stack((z + 0.01, -z - 0.01), dim=1)


class Tests(unittest.TestCase):
    def test_derivative_bounds(self):
        u = np.linspace(0, 1, 100001)
        self.assertAlmostEqual(float(np.max(ae.phi(u))), 1.0, places=6)
        self.assertLess(float(np.max(np.abs(ae.phi_d1(u)))), ae.PHI_D1)
        self.assertLess(float(np.max(np.abs(ae.phi_d2(u)))), ae.PHI_D2)
        self.assertAlmostEqual(float(ae.phi_d1(0)), 0)
        self.assertAlmostEqual(float(ae.phi_d2(1)), 0)

    def test_knots_fixed_and_ball(self):
        rng = np.random.default_rng(42)
        q = 6
        g = 4
        ref = torch.from_numpy(rng.normal(size=(2, g * q + 1, 3)).astype(np.float32))
        h = np.array([[0.15, 0.20, 0.25, 0.40], [0.15, 0.20, 0.25, 0.40]])
        caps = torch.tensor(ae.positive_caps(h, 0.1, 12.0, 800.0), dtype=torch.float32)
        gen = torch.Generator("cpu")
        gen.manual_seed(1245)
        a = ae.random_ball(caps, gen, torch.device("cpu"))
        pert = ae.attack_coefficients_bump(ref, a, q) - ref
        np.testing.assert_array_equal(pert[:, ::q, :].numpy(), np.zeros((2, g + 1, 3)))
        self.assertLessEqual(float(pert.norm(dim=-1).max()), 0.1000001)
        self.assertTrue(bool((a.norm(dim=-1) <= caps + 1e-8).all()))

    def test_attack_gradient(self):
        model = ToyCDE().eval()
        ref = torch.zeros((2, 13, 3))
        ref[:, :, 0] = torch.linspace(0, 1, 13)
        label = torch.tensor([0, 0])
        caps = torch.full((2, 3), 0.15)
        pred, bad, flip, worst, lg = ae.attack_batch(
            model, ref, label, caps, q=4, steps=4, restarts=2, nrandom=2, rand_seed=34
        )
        self.assertEqual(pred.shape, (2,))
        self.assertEqual(worst.shape, (2,))
        self.assertTrue(np.all(np.isfinite(worst)))
        self.assertTrue(np.all(pred == 0))
        self.assertTrue(np.any(flip))


if __name__ == "__main__":
    unittest.main()
