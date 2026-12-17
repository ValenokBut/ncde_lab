import unittest

import numpy as np
import torch

from ncde.active import methods as active
from ncde.bounds.support import Certificate3D, Skeleton
from ncde.model import NeuralCDE
from ncde.robustness import robust


class FrozenFidelity(unittest.TestCase):
    def test_original_joint_and_multiclass(self):
        torch.manual_seed(55)
        m = NeuralCDE(classes=4, hidden=12, width=16, max_dx=0.35).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        x = np.array([[0.15, -0.12, 0.13], [0.23, -0.03, 0.22], [0.17, 0.02, 0.14]], np.float32)
        idx = np.array([0, 20, 40], dtype=np.int64)
        t = idx / 40
        cert = Certificate3D(m, device="cpu", dido_steps=1001)
        sk = Skeleton(torch.tensor(idx), torch.tensor(x, requires_grad=True), 41)
        core = cert.core(sk)
        pair = tuple(map(int, core.logits.topk(2).indices.tolist()))
        ctx = active.DidoContext(cert.dido, t, np.array([12.0, 12.0]), 12.0)
        scores, info = active.score_policies(
            m, x, t, idx, 3, torch.device("cpu"), core.logits.detach().numpy(), ctx, pair, cert, 41
        )
        _, local = cert.local(sk, torch.tensor([12.0, 12.0]), pair)
        mc, _ = cert.multiclass_score(sk, torch.tensor([12.0, 12.0]), gamma=0.5, tau=1.0)
        np.testing.assert_allclose(
            scores["joint_fixed"], local["joint"].detach().numpy(), rtol=1e-5
        )
        np.testing.assert_allclose(
            scores["joint_current"], local["joint"].detach().numpy(), rtol=1e-5
        )
        np.testing.assert_allclose(scores["joint_multiclass"], mc.detach().numpy(), rtol=1e-5)
        np.testing.assert_allclose(scores["max_area"], local["area"].detach().numpy(), rtol=1e-5)
        self.assertIn("uniform", scores)
        self.assertIn("gp_variance", scores)

    def test_bump_budget_and_knot_invariance(self):
        a = np.zeros((1, 2, 3), np.float32)
        a[0, :, 1] = 0.05
        ref = torch.zeros(1, 9, 3)
        aug = robust.bump_add(ref, torch.tensor(a), q=4)
        np.testing.assert_allclose(aug[:, ::4].numpy(), ref[:, ::4].numpy(), atol=1e-8)
        u = np.linspace(0, 1, 10001)
        self.assertLess(float(np.max(abs(robust.c2_phi_prime(u)))), robust.PHI_MAX_D1)
        self.assertLess(float(np.max(abs(robust.c2_phi_d2(u)))), robust.PHI_MAX_D2)

    def test_interval_encloses_random_bumps(self):
        torch.manual_seed(2)
        m = NeuralCDE(classes=4, hidden=8, width=12, max_dx=0.35).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        ref = torch.zeros(1, 9, 3)
        for k in range(9):
            ref[0, k, :] = torch.tensor([0.01 * k, 0.004 * k, -0.004 * k])
        caps = torch.tensor([[0.005, 0.005]])
        with torch.no_grad():
            expected = m.integrate(ref).argmax(1)
            safe, fixed, width, lo, hi = robust.interval_cert_batched(
                m, ref, caps, 4, expected, 0.005, return_bounds=True
            )
            self.assertTrue(bool(fixed[0]))
            for _ in range(10):
                alpha = torch.randn(1, 2, 3)
                alpha = robust.project_alpha(alpha, caps)
                logits = m.integrate(robust.bump_add(ref, alpha, 4))
                self.assertTrue(bool(((logits >= lo - 1e-3) & (logits <= hi + 1e-3)).all()))


if __name__ == "__main__":
    unittest.main()
