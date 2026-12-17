"""Only linear and natural-cubic interpolation of observed 3D paths.

Input timestamps are the original recorded sample indices normalized to [0,1].
All raw points are used when nobs=None ('full'), even when the CDE solver
later integrates on a fixed numerical quadrature mesh.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from ncde.data import init_indices

NOBS = (5, 8, 13, 17)


def choose_indices(n: int, nobs: int | None, regime: str, seed: int) -> np.ndarray:
    if nobs is None or nobs >= n:
        return np.arange(n, dtype=np.int64)
    return init_indices(n, int(nobs), regime, seed)


def interpolate_at(
    path: np.ndarray, indices: np.ndarray, query: np.ndarray, kind: str
) -> np.ndarray:
    """Return [len(query),3]; knots always belong to the true path."""
    x = np.asarray(path, dtype=np.float64)
    ix = np.asarray(indices, dtype=np.int64)
    ts = ix / (len(path) - 1)
    q = np.asarray(query, dtype=np.float64)
    if kind == "linear":
        y = np.stack([np.interp(q, ts, x[ix, j]) for j in range(x.shape[1])], axis=-1)
    elif kind == "cubic":
        y = CubicSpline(ts, x[ix], axis=0, bc_type="natural")(q)
    else:
        raise ValueError(f"Unknown interpolation: {kind}")
    return y.astype(np.float32)


def fixed_grid_control(path, indices, kind, grid: int):
    return interpolate_at(path, indices, np.linspace(0, 1, grid, dtype=np.float64), kind)


def batched_fixed(paths, labels, kind, grid: int, nobs: int | None, regime: str, seed: int):
    out = []
    for i, x in enumerate(paths):
        ix = choose_indices(len(x), nobs, regime, seed + 7919 * i + 31 * (nobs or 0))
        out.append(fixed_grid_control(x, ix, kind, grid))
    return np.stack(out), np.asarray(labels, dtype=np.int64)


def mixed_training_epoch(paths, full, epoch: int, seed: int, kind: str, grid: int):
    """Per example, uniform random choice in {full,5,8,13,17}; random interior observations."""
    rng = np.random.default_rng(seed * 1000003 + epoch * 10007 + 412)
    choices = rng.integers(0, 5, len(paths))
    out = full.copy()
    for i, choice in enumerate(choices):
        if choice == 0:
            continue
        nobs = NOBS[choice - 1]
        # Random endpoints kept; random times, not random order.
        indices = choose_indices(len(paths[i]), nobs, "irregular", int(rng.integers(1, 2**31 - 1)))
        out[i] = fixed_grid_control(paths[i], indices, kind, grid)
    return out, choices


def observed_reference(path, nobs: int, regime: str, seed: int, kind: str, steps_per_gap: int):
    """CDE reference and exact indices at every observed knot, for adjoint coefficients."""
    ix = choose_indices(len(path), nobs, regime, seed)
    ts = ix / (len(path) - 1)
    gap_t = np.diff(ts)
    u = np.arange(steps_per_gap, dtype=np.float64) / steps_per_gap
    grid = np.concatenate([(ts[:-1, None] + gap_t[:, None] * u[None, :]).ravel(), ts[-1:]])
    # The source observations are explicitly restored at exact knot coordinates.
    ref = interpolate_at(path, ix, grid, kind)
    ref[::steps_per_gap] = np.asarray(path)[ix]
    y = np.asarray(path, dtype=np.float64)[ix]
    if kind == "linear":
        wdx = np.diff(y, axis=0)
    else:
        cs = CubicSpline(ts, y, axis=0, bc_type="natural")
        nodes, weights = np.polynomial.legendre.leggauss(10)
        v = (nodes + 1) / 2
        ww = weights / 2
        ph = phi(v)
        d = cs((ts[:-1, None] + gap_t[:, None] * v[None, :]).ravel(), 1).reshape(
            len(gap_t), len(v), -1
        )
        wdx = np.einsum("j,gjd,g->gd", ww * ph, d, gap_t) / (16 / 35)
    return dict(
        control=ref.astype("float32"), index=ix, times=ts, lengths=gap_t, wdx=wdx.astype("float32")
    )


def bump_amplitude(lengths, cap=0.25, reference_h=0.125):
    """Fixed, explicit perturbation protocol. NOT a physical L/M certificate.

    Smooth C2 bump amplitudes shrink quadratically with time-gap length.
    Same amplitude protocol for linear/cubic references, all training types.
    """
    h = np.asarray(lengths, dtype=np.float64)
    return np.asarray(cap * np.minimum(1.0, (h / reference_h) ** 2), dtype=np.float32)


def phi(u):
    return 64.0 * (u**3) * ((1.0 - u) ** 3)


def phi_d1(u):
    return 192.0 * u**2 * (1.0 - u) ** 2 * (1.0 - 2.0 * u)


def phi_d2(u):
    return 384.0 * u * (1 - u) * (1 - 5 * u + 5 * u * u)


def bump_basis(steps_per_gap: int, device, dtype):
    import torch

    u = torch.arange(steps_per_gap, device=device, dtype=dtype) / steps_per_gap
    return phi(u)


def add_bumps(ref, coeff, q: int):
    """Differentiable C2 perturbation; exact zero value/d1/d2 at observed knots.
    ref [B,G*q+1,d], coeff [B,G,d].
    """
    import torch

    B, G, D = coeff.shape
    if ref.shape != (B, G * q + 1, D):
        raise ValueError((ref.shape, coeff.shape, q))
    phi = bump_basis(q, ref.device, ref.dtype)
    offset = (
        (coeff[:, :, :, None] * phi[None, None, None, :]).permute(0, 1, 3, 2).reshape(B, G * q, D)
    )
    return ref + torch.cat([offset, torch.zeros_like(ref[:, :1])], dim=1)
