"""Normalized magnetic traces and weighted line integrals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

METHODS = ("longest", "max_area", "max_r_high", "weighted_gap", "random")
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(40)
QUAD_U = (GAUSS_X + 1.0) / 2.0
QUAD_W = GAUSS_W / 2.0


def dido_area(length: float, chord: float) -> float:
    """Max |area between open 2D curve and chord| at arc length <= length.

    Circular arc can be > a semicircle. Units: (normalized driver)^2.
    """
    length = float(length)
    chord = float(chord)
    if not math.isfinite(length) or not math.isfinite(chord):
        raise ValueError("Nonfinite Dido inputs")
    if length < 0 or chord < 0:
        raise ValueError("Negative Dido inputs")
    if length == 0:
        if chord > 1e-12:
            raise ValueError("Impossible positive chord with zero length")
        return 0.0
    ratio = chord / length
    if ratio > 1.0 + 1e-9:
        raise ValueError(
            f"Infeasible chord/length={ratio:.17g}; chord={chord:.17g}; length={length:.17g}"
        )
    ratio = min(ratio, 1.0)
    if ratio >= 1.0 - 1e-13:
        return 0.0
    if ratio <= 1e-13:
        return length * length / (4.0 * math.pi)

    # sinc(theta/2) decreases from 1 to 0 for theta in (0, 2*pi).
    def f(theta: float) -> float:
        return 2.0 * math.sin(theta / 2.0) / theta - ratio

    theta = brentq(f, 1e-10, 2.0 * math.pi, xtol=1e-13)
    return length * length * (theta - math.sin(theta)) / (2.0 * theta * theta)


def integrate_area(b: np.ndarray, h: np.ndarray) -> float:
    """Area integral over the closed polyline. Inputs are normalized coordinates."""
    db = np.diff(b)
    return float(np.sum(0.5 * (h[:-1] + h[1:]) * db))


def local_closed_path(b: np.ndarray, h: np.ndarray):
    """Return length-1025 closed path from 1024 cyclic samples."""
    if b.shape != (1024,) or h.shape != (1024,):
        raise ValueError("Expected 1024 B and 1024 H samples per cycle")
    if not (np.isfinite(b).all() and np.isfinite(h).all()):
        raise ValueError("Nonfinite waveform")
    return np.concatenate((b, b[:1])), np.concatenate((h, h[:1]))


def weighted_w(b_physical: np.ndarray, bcrit: float) -> np.ndarray:
    """Prespecified high-flux emphasis; 0.05 <= w <= 1, smooth in B."""
    u = (np.asarray(b_physical) ** 2 - bcrit**2) / (0.20 * bcrit**2)
    return 0.05 + 0.95 * expit(u)


@lru_cache(maxsize=1)
def _fixed_weight_primitive_table():
    """Fixed, data-independent quadrature table for the high-flux primitive.

    In u=|B|/Bcrit coordinates, w(u) is universal.  The slopes of this
    piecewise-linear primitive lie in [0.05, 1] BY CONSTRUCTION.  That
    enforces |G(b2)-G(b1)| <= |b2-b1| (up to floating-point rounding),
    which the old 40-point integral-from-zero did not guarantee.

    Crucially, the table does NOT use the test waveform or hidden samples:
    G(b) depends only on the queried scalar b and frozen physical weight.
    """
    knots = np.linspace(0.0, 4.0, 32769, dtype=np.float64)
    w = 0.05 + 0.95 * expit((knots * knots - 1.0) / 0.20)
    step = knots[1] - knots[0]
    increments = step * (w[1:] + w[:-1]) * 0.5
    primitive = np.concatenate(([0.0], np.cumsum(increments)))
    return knots, primitive


def primitive_G(b_normalized: np.ndarray, bscale: float, bcrit: float) -> np.ndarray:
    """Pointwise, monotone, 1-Lipschitz approximation to int_0^b w(s_B*v)dv.

    Integrate a fixed dimensionless table, independent of the dense path.
    Above |B|=4 Bcrit, w(B)=1 to double precision (error < 1e-32),
    so the tail is extended linearly with slope exactly one.
    """
    b = np.asarray(b_normalized, dtype=np.float64)
    if not np.isfinite(b).all() or not (
        np.isfinite(bscale) and bscale > 0 and np.isfinite(bcrit) and bcrit > 0
    ):
        raise ValueError("Invalid inputs to primitive_G")
    knots, primitive = _fixed_weight_primitive_table()
    u = np.abs(b) * (bscale / bcrit)
    values = np.interp(np.minimum(u, 4.0), knots, primitive)
    values += np.maximum(u - 4.0, 0.0)
    return np.copysign(values * (bcrit / bscale), b)


def physical_high_integral(
    b: np.ndarray, h: np.ndarray, bscale: float, hscale: float, bcrit: float
) -> float:
    """Weighted line integral on the ORIGINAL X-polyline; accurate quadrature."""
    db = np.diff(b)
    dh = np.diff(h)
    bu = b[:-1, None] + db[:, None] * QUAD_U
    hu = h[:-1, None] + dh[:, None] * QUAD_U
    val = np.sum(hu * weighted_w(bu * bscale, bcrit) * QUAD_W, axis=1)
    return float(np.sum(db * val) * bscale * hscale)


def dense_speed(b: np.ndarray, h: np.ndarray) -> float:
    # Unit phase time: each edge is one 1/1024 fraction of a cycle.
    return float(1024.0 * np.max(np.hypot(np.diff(b), np.diff(h))))


def initial_knots(n_init_gaps: int) -> list[int]:
    if n_init_gaps < 2 or 1024 % n_init_gaps:
        raise ValueError("--init-gaps must divide 1024 and be at least 2")
    return [int(v) for v in np.linspace(0, 1024, n_init_gaps + 1)]


def observed_secant_max(b: np.ndarray, h: np.ndarray, knots: list[int]) -> float:
    return max(
        1024.0 * math.hypot(float(b[e] - b[s]), float(h[e] - h[s])) / (e - s)
        for s, e in zip(knots[:-1], knots[1:])
    )


@dataclass(frozen=True)
class Calibration:
    bscale: float
    hscale: float
    bcrit: float
    q_slack: float
    alpha: float
    n_scale: int
    n_L: int
    reference_full: float
    reference_high: float


def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    # Standard split-conformal upper order statistic (at finite discretized resolution).
    n = len(residuals)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ValueError("Not enough calibration examples for requested alpha")
    return float(max(0.0, np.partition(residuals, k - 1)[k - 1]))


def calibrate(B: np.ndarray, H: np.ndarray, args) -> Calibration:
    nscale = args.scale_count
    if nscale <= 0 or len(B) - nscale <= 0:
        raise ValueError("Invalid --scale-count")
    bscale = float(np.quantile(np.abs(B[:nscale]), 0.95))
    hscale = float(np.quantile(np.abs(H[:nscale]), 0.95))
    if bscale <= 1e-12 or hscale <= 1e-12:
        raise ValueError("Degenerate calibration scales")
    bcrit = float(np.quantile(np.abs(B[:nscale]), 0.80))
    bcrit = max(bcrit, bscale * 1e-4)
    knots = initial_knots(args.init_gaps)
    residuals = []
    for i in range(nscale, len(B)):
        b, h = local_closed_path(B[i] / bscale, H[i] / hscale)
        observed = observed_secant_max(b, h, knots)
        residuals.append(max(0.0, dense_speed(b, h) - observed))
    q = conformal_quantile(np.asarray(residuals), args.alpha)
    W_full = []
    W_high = []
    for i in range(nscale):
        b, h = local_closed_path(B[i] / bscale, H[i] / hscale)
        W_full.append(integrate_area(b, h) * bscale * hscale)
        W_high.append(physical_high_integral(b, h, bscale, hscale, bcrit))
    return Calibration(
        bscale,
        hscale,
        bcrit,
        q,
        args.alpha,
        nscale,
        len(residuals),
        max(float(np.median(np.abs(W_full))), 1e-12),
        max(float(np.median(np.abs(W_high))), 1e-12),
    )


class Trace:
    def __init__(self, B, H, calib: Calibration, init_gaps: int):
        self.cal = calib
        self.b, self.h = local_closed_path(B / calib.bscale, H / calib.hscale)
        self.g = primitive_G(self.b, calib.bscale, calib.bcrit)
        self.w_nodes = weighted_w(self.b * calib.bscale, calib.bcrit)
        self.knots = initial_knots(init_gaps)
        self.L0 = observed_secant_max(self.b, self.h, self.knots) + calib.q_slack
        self.dense_L = dense_speed(self.b, self.h)
        self.W_full = integrate_area(self.b, self.h) * calib.bscale * calib.hscale
        self.W_high = physical_high_integral(
            self.b, self.h, calib.bscale, calib.hscale, calib.bcrit
        )
        self.factor = calib.bscale * calib.hscale
        self.cache = {}
        self.score_cache = {}

    def segment(self, s: int, e: int):
        # Geometric information visible at a currently observed gap.
        key = (s, e)
        if key not in self.cache:
            dt = (e - s) / 1024.0
            dx = float(self.b[e] - self.b[s])
            dy = float(self.h[e] - self.h[s])
            dg = float(self.g[e] - self.g[s])
            chord = math.hypot(dx, dy)
            chord_Y = math.hypot(dg, dy)
            wmid = float(
                weighted_w(
                    np.array((self.b[e] + self.b[s]) * 0.5 * self.cal.bscale), self.cal.bcrit
                )
            )
            center_full = 0.5 * (self.h[e] + self.h[s]) * dx * self.factor
            center_high = 0.5 * (self.h[e] + self.h[s]) * dg * self.factor
            self.cache[key] = (dt, chord, chord_Y, wmid, center_full, center_high)
        return self.cache[key]

    def local_scores(self, s: int, e: int, L: float):
        key = (s, e, L)
        if key not in self.score_cache:
            dt, chord, chord_y, wmid, _, _ = self.segment(s, e)
            R = dido_area(L * dt, chord) * self.factor
            R_high_safe = dido_area(L * dt, chord_y) * self.factor
            self.score_cache[key] = (R, R_high_safe, wmid * R)
        return self.score_cache[key]


def score_state(trace: Trace, knots: list[int], L: float) -> dict:
    C_full = 0.0
    C_high = 0.0
    R_full = 0.0
    R_high_safe = 0.0
    R_high_leading = 0.0
    for s, e in zip(knots[:-1], knots[1:]):
        _, _, _, _, v_full, v_high = trace.segment(s, e)
        C_full += v_full
        C_high += v_high
        area, safe, leading = trace.local_scores(s, e, L)
        R_full += area
        R_high_safe += safe
        R_high_leading += leading
    return {
        "full_estimate": C_full,
        "high_estimate": C_high,
        "full_abs_error": abs(trace.W_full - C_full),
        "high_abs_error": abs(trace.W_high - C_high),
        "full_radius": R_full,
        "high_safe_radius": R_high_safe,
        "high_leading_radius": R_high_leading,
    }
