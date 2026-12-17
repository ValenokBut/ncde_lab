import unittest

import numpy as np
import torch

from ncde.active.methods import PILOT as POLICIES
from ncde.active.methods import (
    DidoContext,
    hermite_area,
    lie4_area,
    make_hermite,
    make_hermite_hybrid_batch,
    make_linear_reference,
    native_interpolate,
    old_dido_scores,
    select_gap,
)
from ncde.active.methods import pilot_scores as score_policies
from ncde.active.run import choose_test_ids, execute_case
from ncde.bounds.dido import DidoGeometry
from ncde.bounds.support import joint_support
from ncde.model import NeuralCDE


class TestArea(unittest.TestCase):
    def test_quadratic_exact_irregular(self):
        # X(t)=(t,t^2,3t+2t^2): area01 = h**3/6 per interval
        for t in (np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.08, 0.3, 0.8, 1.0])):
            x = np.stack((t, t * t, 3 * t + 2 * t * t), axis=-1)
            true = np.stack(
                (np.diff(t) ** 3 / 6, np.diff(t) ** 3 / 3, -0.5 * np.diff(t) ** 3), axis=-1
            )
            got = lie4_area(x, t)
            np.testing.assert_allclose(got[:, :2], true[:, :2], atol=1e-12, rtol=1e-10)
            # 12 derivative: 1*(3+4t) - 2t*(1)=3+2t etc gives area ~? use numerical hermite as reference
            herm = make_hermite(t, x)
            ref = hermite_area(t, x, herm)
            np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-10)

    def test_boundary_and_zero(self):
        t = np.array([0.0, 0.3, 1.0])
        x = np.column_stack([t, t, t])
        assert (lie4_area(x, t) == 0).all()
        x[1, 2] += 1.0
        assert np.linalg.norm(lie4_area(x, t)) > 0

    def test_hybrid_knots_unchanged(self):
        t = np.array([0.0, 0.25, 0.5, 1.0])
        x = np.column_stack([t, t * t, np.cos(t)])
        q = 7
        lin = make_linear_reference(t, x, q)
        hyb = make_hermite_hybrid_batch(t, x, q, lin, make_hermite(t, x))
        self.assertEqual(hyb.shape, (3, 3 * q + 1, 3))
        for row in hyb:
            np.testing.assert_allclose(row[::q], x, atol=1e-6)


class TestModel(unittest.TestCase):
    def test_full_score_and_three_step(self):
        model = NeuralCDE(classes=4, hidden=5, width=9, max_dx=0.8, min_substeps=1)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        t = np.array([0.0, 0.5, 1.0])
        x = np.stack([t, t * t, np.cos(3 * t)], axis=1).astype("float32")
        z = native_interpolate(t, x, "cubic", 25)
        with torch.no_grad():
            logits = model.integrate(torch.as_tensor(z[None])).numpy()[0]
        cfg = {"kappa": 2.0, "beta": 2.0, "q": 2.0, "global_L": 10.0}
        dc = DidoContext(DidoGeometry("cpu", steps=5001), t, np.array([10.0, 10.0]), 10.0)
        scores, meta = score_policies(
            model, x, t, np.array([0, 5, 10]), 2, torch.device("cpu"), logits, dc
        )
        self.assertEqual(set(scores), set(POLICIES))
        for k, v in scores.items():
            self.assertTrue(np.all(np.isfinite(v)), k)
        self.assertEqual(meta["c"].shape, (2, 3))
        self.assertEqual(meta["lie_areas"].shape, (2, 3))
        for k in POLICIES:
            self.assertIn(
                select_gap(k, scores, np.array([0, 5, 10]), np.random.default_rng(42)), (0, 1)
            )
        from types import SimpleNamespace

        a = SimpleNamespace(
            protocol="dido", policies=POLICIES, extra=1, grid_used=25, score_steps=2
        )
        raw = np.stack(
            [np.linspace(0, 1, 11), np.linspace(0, 1, 11) ** 2, np.cos(3 * np.linspace(0, 1, 11))],
            axis=1,
        ).astype(np.float32)
        rows, decisions = execute_case(
            model,
            raw,
            label=0,
            kind="cubic",
            device=torch.device("cpu"),
            args=a,
            sample_id=17,
            mode="mixed",
            seed=0,
            dense_logits=None,
            bound_cfg=cfg,
            dido_geometry=dc.dido,
        )
        self.assertEqual(len(rows), 2 * len(POLICIES))
        self.assertEqual(len(decisions), len(POLICIES))
        self.assertTrue(all(d["initial_3pt_fallback"] == 1 for d in decisions))
        self.assertTrue(all("dido_local_feasible" in d for d in decisions))
        self.assertTrue(all(np.isfinite(x["nll"]) for x in rows))


class TestOriginalDido(unittest.TestCase):
    def test_joint_matches_legacy_and_not_box(self):
        dido = DidoGeometry("cpu", steps=30001)
        d = np.array([[0.2, 0.1, 0.4], [0.0, 0.13, 0.0]], dtype=float)
        c = np.array([[0.4, -1.2, 3.0], [1.0, 2.0, -3.0]], dtype=float)
        t = np.array([0.0, 0.3, 1.0])
        ctx = DidoContext(dido, t, np.array([2.0, 2.0]), 2.0)
        x = np.vstack((np.zeros(3), d[0], d.sum(axis=0)))
        vals, meta = old_dido_scores(x, t, c, ctx)
        original = joint_support(
            dido, torch.tensor(d), torch.tensor(np.diff(t) * 2), torch.tensor(c)
        )
        np.testing.assert_allclose(vals["dido_joint_local"], original.numpy(), rtol=1e-8, atol=1e-9)
        self.assertTrue(meta["local_feasible"])
        self.assertTrue((vals["dido_box_local"] + 1e-8 >= vals["dido_joint_local"]).all())

    def test_infeasible_legacy_fallback_to_longest(self):
        t = np.array([0.0, 0.3, 1.0])
        x = np.array([[0, 0, 0], [0.4, 0.1, 0.0], [0.5, 0.1, 0.0]])
        ctx = DidoContext(DidoGeometry("cpu", steps=5001), t, np.array([0.01, 0.01]), 0.01)
        vals, meta = old_dido_scores(x, t, np.ones((2, 3)), ctx)
        self.assertFalse(meta["local_feasible"])
        np.testing.assert_array_equal(vals["dido_joint_local"], np.diff(t))
        self.assertFalse(meta["global_feasible"])

    def test_paired_expanded_sample_cohort(self):
        original = np.random.default_rng(20261201).choice(1400, size=48, replace=False)
        assert set(original).issubset(set(choose_test_ids(1400, 500)))
        assert len(choose_test_ids(1400, 500)) == 500
        assert choose_test_ids(1400, 500) == choose_test_ids(1400, 500)


if __name__ == "__main__":
    unittest.main()
