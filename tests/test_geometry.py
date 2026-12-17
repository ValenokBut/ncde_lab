import numpy as np
import torch

from ncde.robustness.geometry import (
    bump_add,
    dense_train_bounds,
    phi,
    phi_d1,
    phi_d2,
    prepare_one,
    profile_bounds_check,
)


def test_phi_endpoint_c2():
    for fun in (phi, phi_d1, phi_d2):
        assert abs(fun(0.0)) < 1e-12 and abs(fun(1.0)) < 1e-12
    assert (
        abs(np.trapezoid(phi(np.linspace(0, 1, 10001)), np.linspace(0, 1, 10001)) - 16 / 35) < 1e-10
    )
    u = np.linspace(0, 1, 10001)
    assert max(abs(phi_d1(u))) < 4
    assert max(abs(phi_d2(u))) < 64


def fixture():
    t = np.linspace(0, 1, 81)
    x = np.stack(
        [np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), 0.3 * np.sin(4 * np.pi * t)], -1
    ).astype("float32")
    limits = dense_train_bounds([x] * 3)
    return prepare_one(x, 0, 9, "uniform", 1, 6, limits, rho=0.4)


def test_interpolates_knots_and_bounds():
    pp = fixture()
    g = len(pp.amp)
    d = pp.base.shape[1]
    rng = np.random.default_rng(2)
    coeff = rng.normal(size=(g, d))
    coeff = coeff / np.linalg.norm(coeff, axis=-1, keepdims=True) * pp.amp[:, None] * 0.8
    assert profile_bounds_check(pp, coeff)
    x = bump_add(torch.tensor(pp.base)[None], torch.tensor(coeff, dtype=torch.float32)[None], 6)[
        0
    ].numpy()
    assert np.array_equal(x[::6], pp.base[::6])
    assert np.all(np.linalg.norm(x - pp.base, axis=-1) <= pp.rho + 1e-5)
    # dense numerical derivative check, with conservative analytic feasibility.
    from scipy.interpolate import CubicSpline

    t = pp.times
    cs = CubicSpline(t, pp.base[::6], axis=0, bc_type="natural")
    for j in range(g):
        u = np.linspace(0, 1, 300)
        dt = t[j + 1] - t[j]
        derivative = cs(t[j] + u * dt, 1) + coeff[j][None, :] * phi_d1(u)[:, None] / dt
        acceleration = cs(t[j] + u * dt, 2) + coeff[j][None, :] * phi_d2(u)[:, None] / dt**2
        assert np.max(np.linalg.norm(derivative, axis=-1)) <= pp.L * 1.0001
        assert np.max(np.linalg.norm(acceleration, axis=-1)) <= pp.M * 1.0001


def test_zero_perturbation_identity():
    pp = fixture()
    base = torch.tensor(pp.base, dtype=torch.float32)[None]
    assert torch.equal(base, bump_add(base, torch.zeros((1, len(pp.amp), 3)), 6))
