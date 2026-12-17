import unittest

import numpy as np
import torch

from ncde.bounds import diagnose as d
from ncde.bounds.acceleration import sparse_accel_proxy
from ncde.paths import phi_d2


class ToyField(torch.nn.Module):
    def forward(self, z):
        # d z0 = dX0; d z1=z0 dX1; only nonzero bracket [V0,V1]=(0,1)
        ans = torch.zeros((*z.shape[:-1], 2, 3), dtype=z.dtype, device=z.device)
        ans[..., 0, 0] = 1
        ans[..., 1, 1] = z[..., 0]
        return ans

    def all_brackets(self, z):
        ans = torch.zeros((3, 2), dtype=z.dtype, device=z.device)
        ans[0, 1] = 1.0
        return ans


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.field = ToyField()

    def integrate(self, x, return_states=False, max_dx=None):
        z = torch.zeros((x.shape[0], 2), dtype=x.dtype, device=x.device)
        states = [z]
        for diff in torch.diff(x, dim=1).unbind(dim=1):
            z = torch.stack(
                [z[:, 0] + diff[:, 0], z[:, 1] + (z[:, 0] + diff[:, 0] / 2) * diff[:, 1]], dim=1
            )
            states.append(z)
        logits = torch.stack([z[:, 1], torch.zeros_like(z[:, 1])], dim=-1)
        return (states, logits) if return_states else logits


class TestGeometry(unittest.TestCase):
    def test_accel_bound_for_exact_bump(self):
        # Smooth chord + bump: area is exactly alpha*integral(phi)*u wedge d
        rng = np.random.default_rng(42)
        h = 0.25
        for _ in range(25):
            chord = rng.normal(size=3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            coeff = rng.normal(size=(1, 1, 3))
            alpha = float(rng.uniform(0.005, 0.2))
            true_area = (
                alpha
                * (16 / 35.0)
                * np.array(
                    [
                        u[0] * chord[1] - u[1] * chord[0],
                        u[0] * chord[2] - u[2] * chord[0],
                        u[1] * chord[2] - u[2] * chord[1],
                    ]
                )
            )
            true = float(np.dot(coeff[0, 0], true_area))
            M = 24 * alpha / h**2
            # 5 dense nodes: total time 0.25: delta index 1/4 -> h=.25
            bound = d.R_accel(np.array([[0, 0, 0], chord]), np.array([0, 1]), 5, coeff, M)[0][0]
            self.assertLessEqual(abs(true), bound + 1e-10)

    def test_bump_derivatives(self):
        s = np.linspace(0, 1, 100001)
        self.assertLessEqual(float(np.abs(phi_d2(s)).max()), 24.00001)
        self.assertAlmostEqual(float(np.trapezoid(d.phi(s), s)), 16 / 35.0, places=8)
        self.assertEqual(d.phi(0), 0)
        self.assertEqual(d.phi(1), 0)

    def test_loop_versus_analytic_bracket(self):
        model = ToyModel().double()
        obs = np.array([[0.0, 0.0, 0.0], [0.25, 0.1, 0.0], [0.5, 0.1, 0.0]])
        # For toy model c=1 constant at any gap; +/- loops give mplus-mminus=2*eps^2.
        p = d.loop_added_path(obs, 0, 0, 1, 0.04, 1)
        m = d.loop_added_path(obs, 0, 0, 1, 0.04, -1)
        a = d.margin(d.run_logits(model, p, "cpu", torch.float64), 0, 1)
        b = d.margin(d.run_logits(model, m, "cpu", torch.float64), 0, 1)
        self.assertAlmostEqual((a - b) / (2 * 0.04**2), 1.0, places=9)

    def test_accel_calibration_positivity(self):
        x = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0], [3, 1, 0]], float)
        self.assertGreater(d.digital_accel(x), 0.0)
        idx = np.array([0, 1, 3])
        self.assertGreater(sparse_accel_proxy(x[idx], idx, len(x)), 0.0)


if __name__ == "__main__":
    unittest.main()
