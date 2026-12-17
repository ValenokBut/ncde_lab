"""C2 natural-cubic interpolation plus endpoint- and C2-matched geometric bumps.

This module guarantees each constructed path interpolates exactly and satisfies
explicit *chosen* per-sample L and M bounds. These bounds are NOT certified bounds
on the unknown physical signal. They are calibrated on TRAIN ONLY and enlarged
if necessary to contain the canonical reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from ncde.data import init_indices
from ncde.paths import phi as phi
from ncde.paths import phi_d1 as phi_d1
from ncde.paths import phi_d2 as phi_d2

PHI_D1_BOUND = 4.0  # rigorous upper bounds for 64*u^3*(1-u)^3
PHI_D2_BOUND = 64.0


@dataclass
class Prepared:
    base: np.ndarray  # [Q,d], sampled natural cubic spline
    amp: np.ndarray  # [G], safe C2 bump amplitude per gap
    weighted_dx: np.ndarray  # [G,d], integral phi*base'(u)/integral phi
    indices: np.ndarray  # sparse original indices
    times: np.ndarray  # [G+1] in [0,1]
    L: float
    M: float
    L_base: float
    M_base: float
    rho: float
    label: int


def dense_train_bounds(paths, quantile=0.95):
    """TRAIN-only empirical derivative scales. No test data inspected."""
    speeds, accels = [], []
    for x in paths:
        n = len(x)
        speeds.append(np.max(np.linalg.norm(np.diff(x, axis=0), axis=-1)) * (n - 1))
        accels.append(np.max(np.linalg.norm(np.diff(x, n=2, axis=0), axis=-1)) * (n - 1) ** 2)
    return {
        "L_train_q": float(np.quantile(speeds, quantile)),
        "M_train_q": float(np.quantile(accels, quantile)),
        "train_quantile": float(quantile),
        "n_train": len(paths),
    }


def prepare_one(
    path,
    label,
    n_obs,
    regime,
    sample_seed,
    microsteps,
    limits,
    rho=0.25,
    speed_slack=0.2,
    accel_slack=0.2,
    indices_override=None,
):
    x = np.asarray(path, dtype=np.float64)
    ix = (
        init_indices(len(x), n_obs, regime, sample_seed)
        if indices_override is None
        else np.asarray(indices_override, dtype=int)
    )
    if len(ix) != n_obs or ix[0] != 0 or ix[-1] != len(x) - 1 or not np.all(np.diff(ix) > 0):
        raise ValueError(
            "indices_override must be increasing, contain endpoints, and have n_obs entries"
        )
    ts = ix.astype(np.float64) / (len(x) - 1)
    ys = x[ix]
    cs = CubicSpline(ts, ys, axis=0, bc_type="natural")
    g = len(ix) - 1
    d = x.shape[-1]
    assert microsteps >= 2
    u = np.arange(microsteps, dtype=np.float64) / microsteps
    # cs.c has shape [degree+1,g,d], local time variable s=(t-ti)
    h = np.diff(ts)
    a = cs.c[0] * h[:, None] ** 3
    b = cs.c[1] * h[:, None] ** 2
    c = cs.c[2] * h[:, None]
    dd = cs.c[3]
    # Degree-2 derivative's Bernstein control points bound the derivative
    # norm everywhere on each interval (convexity of the Euclidean norm).
    ctrl = np.stack([c, c + b, c + 2 * b + 3 * a], axis=1) / h[:, None, None]
    Lb = float(np.linalg.norm(ctrl, axis=-1).max())
    # Acceleration is affine in u; its max norm is at an endpoint.
    acc = np.stack([2 * b, 2 * b + 6 * a], axis=1) / h[:, None, None] ** 2
    Mb = float(np.linalg.norm(acc, axis=-1).max())
    L = max(float(limits["L_train_q"]), Lb * (1.0 + speed_slack), 1e-5)
    M = max(float(limits["M_train_q"]), Mb * (1.0 + accel_slack), 1e-5)
    # Since phi'(u) <= 4, phi''(u) <= 64, these amplitudes ensure
    # ||X'|| <= L and ||X''|| <= M by the triangle inequality.
    al = (L - Lb) * h / PHI_D1_BOUND
    am = (M - Mb) * h * h / PHI_D2_BOUND
    amplitude = np.maximum(np.minimum(np.minimum(al, am), float(rho)), 0.0)
    piece = (
        (a[:, None, :] * u[None, :, None] + b[:, None, :]) * u[None, :, None] + c[:, None, :]
    ) * u[None, :, None] + dd[:, None, :]
    baseline = np.concatenate([piece.reshape(g * microsteps, d), ys[-1:]], axis=0)
    # Integral with Gauss-Legendre quadrature (degree <= 7: exact at n=5)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    v = (nodes + 1) / 2
    ww = weights / 2
    deriv = (
        3 * a[:, None, :] * v[None, :, None] ** 2
        + 2 * b[:, None, :] * v[None, :, None]
        + c[:, None, :]
    )
    norm = float(np.sum(ww * phi(v)))
    wdx = np.einsum("j,gjd->gd", ww * phi(v), deriv) / norm
    # Make the observed knot identity exactly floating-point reproducible.
    baseline[::microsteps, :] = ys
    return Prepared(
        baseline.astype("float32"),
        amplitude.astype("float32"),
        wdx.astype("float32"),
        ix,
        ts,
        L,
        M,
        Lb,
        Mb,
        float(rho),
        int(label),
    )


def prepare_split(
    paths, labels, n_obs, regime, seed, microsteps, limits, rho, speed_slack=0.2, accel_slack=0.2
):
    return [
        prepare_one(
            x,
            int(y),
            n_obs,
            regime,
            int(seed + i * 701 + n_obs * 53),
            microsteps,
            limits,
            rho,
            speed_slack,
            accel_slack,
        )
        for i, (x, y) in enumerate(zip(paths, labels))
    ]


def pack_batch(prepared, ids, device):
    pp = [prepared[int(i)] for i in ids]
    return dict(
        base=torch.from_numpy(np.stack([p.base for p in pp])).to(device),
        amp=torch.from_numpy(np.stack([p.amp for p in pp])).to(device),
        wdx=torch.from_numpy(np.stack([p.weighted_dx for p in pp])).to(device),
        y=torch.tensor([p.label for p in pp], dtype=torch.long, device=device),
    )


def bump_add(base, coeff, microsteps, profile="symmetric"):
    """Coefficient vector per gap, C2 bump zero to second derivative at knots.

    base: [B,G*q+1,d], coeff: [B,G,d].
    """
    b, g, d = coeff.shape
    q = microsteps
    if base.shape != (b, g * q + 1, d):
        raise ValueError(f"Unexpected shape base={base.shape}, coeff={coeff.shape}, q={q}")
    u = torch.arange(q, device=base.device, dtype=base.dtype) / q
    ph = 64.0 * u**3 * (1 - u) ** 3
    if profile == "antisymmetric":
        # phi*(2u-1), with safety factor .5: derivatives <= (4+2)/2=3
        # and second derivatives <= (64+4*4)/2=40.
        ph = 0.5 * ph * (2 * u - 1)
    elif profile != "symmetric":
        raise ValueError(profile)
    offset = (
        (coeff[:, :, :, None] * ph[None, None, None, :]).permute(0, 1, 3, 2).reshape(b, g * q, d)
    )
    offset = torch.cat([offset, torch.zeros_like(base[:, :1, :])], dim=1)
    return base + offset


def uniform_sphere_coeffs(amp, rng, n_views=1, active_fraction=1.0):
    b, g = amp.shape
    raw = rng.normal(size=(n_views, b, g, 3)).astype("float32")
    raw = raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), 1e-10)
    masks = (rng.random((n_views, b, g)) < active_fraction).astype("float32")
    return torch.from_numpy(raw * masks[..., None]).to(amp.device) * amp[None, :, :, None]


def profile_bounds_check(prepared, coeff, microsteps=6, factor=1.0002):
    """Exact conservative feasibility verification from C2 profile bounds."""
    a = np.asarray(coeff, dtype=np.float64)
    if a.shape != (len(prepared.amp), prepared.base.shape[1]):
        return False
    if not np.all(np.linalg.norm(a, axis=-1) <= prepared.amp * (1 + 1e-5) + 1e-7):
        return False
    dt = np.diff(prepared.times)
    if (
        prepared.L_base + np.max(PHI_D1_BOUND * np.linalg.norm(a, axis=-1) / dt)
        > factor * prepared.L + 1e-6
    ):
        return False
    if (
        prepared.M_base + np.max(PHI_D2_BOUND * np.linalg.norm(a, axis=-1) / dt**2)
        > factor * prepared.M + 1e-6
    ):
        return False
    if np.max(np.linalg.norm(a, axis=-1)) > prepared.rho * (1 + 1e-5) + 1e-6:
        return False
    return True


def prepare_given_indices(
    path, label, indices, microsteps, limits, rho, speed_slack=0.2, accel_slack=0.2
):
    return prepare_one(
        path,
        label,
        len(indices),
        "uniform",
        0,
        microsteps,
        limits,
        rho,
        speed_slack,
        accel_slack,
        indices_override=indices,
    )
