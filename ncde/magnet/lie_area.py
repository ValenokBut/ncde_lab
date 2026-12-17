"""Observation-only four-knot hidden-area estimators for MagNet.

The target is F(X)=integral H*w(B) dB and the unchanged endpoint-chord
estimator is integral H dG(B) over the observed polygon; G'=w.
For Y=(G(B),H), the exact signed local missing contribution is -area(Y,
observed chord), so c=-1 in Y coordinates. In raw (B,H) coordinates,
c is approximately -w(B_mid). Never multiply the Y area by w again.

All returned estimates use only current observed knot values. Dense arrays
in Trace are accessed AT THE OBSERVED INDICES only. Cyclic neighbor slopes
on the closed waveform handle the first and last gap symmetrically.
"""

from __future__ import annotations

import numpy as np

from ncde.magnet.core import weighted_w

NEW_METHODS = ("lie4_raw_local", "lie4_y_local", "lie4_y_global", "hermite_signed_global")
_GU, _GW = np.polynomial.legendre.leggauss(12)
_GU, _GW = (_GU + 1.0) * 0.5, _GW * 0.5


def area_from_four_points(x, t, i):
    """Signed quadratic-exact chord area for gap i, irregular or uniform.

    x shape (n+1, 2), t shape (n+1,), with n>=3 observed gaps.
    For cyclic paths x[0]==x[-1] and neighboring gaps wrap around.

    a_hat = h_i^3/12 * [ (v_{i-1} wedge v_i)/(h_{i-1}+h_i)
                       + (v_i wedge v_{i+1})/(h_i+h_{i+1}) ].

    For uniform h this equals (Delta_{i-1} wedge Delta_i
                          + Delta_i wedge Delta_{i+1}) / 24.
    It is exactly the hidden chord area for every quadratic path (away
    from the cyclic closure) and is an estimator, not a worst-case bound.
    """
    xx = np.asarray(x, dtype=np.float64)
    tt = np.asarray(t, dtype=np.float64)
    if xx.ndim != 2 or xx.shape[1] != 2 or tt.ndim != 1 or len(tt) != len(xx):
        raise ValueError("x must be (n+1,2), t must be (n+1,)")
    h = np.diff(tt)
    n = len(h)
    if n < 3 or not (h > 0).all():
        raise ValueError("Need >=3 positive observed intervals")
    v = np.diff(xx, axis=0) / h[:, None]
    im = (i - 1) % n
    ip = (i + 1) % n

    def wedge(a, b):
        return a[0] * b[1] - a[1] * b[0]

    return float(
        (h[i] ** 3 / 12.0)
        * (wedge(v[im], v[i]) / (h[im] + h[i]) + wedge(v[i], v[ip]) / (h[i] + h[ip]))
    )


def observed_areas(trace, knots, space="Y"):
    """Signed areas for all gaps, units are normalized (no trace.factor)."""
    k = np.asarray(knots, dtype=np.int64)
    t = k / 1024.0
    if space == "Y":
        xy = np.column_stack((trace.g[k], trace.h[k]))
    elif space == "raw":
        xy = np.column_stack((trace.b[k], trace.h[k]))
    else:
        raise ValueError(space)
    if not np.allclose(xy[0], xy[-1], rtol=0, atol=1e-12):
        raise ValueError("Expected closed MagNet cycle (endpoint knots included)")
    return np.array([area_from_four_points(xy, t, i) for i in range(len(k) - 1)])


def predicted_chord_errors(trace, knots, method):
    """Predict signed F_true - F_chord for each gap from observable knots.

    method: 'lie4_raw_local', 'lie4_y_local', 'lie4_y_global'.
    Output is in physical target units. Quad-exact area approximation is
    leading-order only for the RAW weighted target. For Y it directly estimates
    the exact hidden Y-area but is not itself an exact area reconstruction.
    """
    if method == "lie4_raw_local":
        a = observed_areas(trace, knots, "raw")
        weights = np.array([trace.segment(s, e)[3] for s, e in zip(knots[:-1], knots[1:])])
        return -a * weights * trace.factor
    elif method in ("lie4_y_local", "lie4_y_global"):
        return -observed_areas(trace, knots, "Y") * trace.factor
    raise ValueError(method)


def observed_hermite_signed_surplus(trace, knots):
    """Signed, per-gap Hermite-predicted F - F_chord.

    Uses precisely the same Hermite construction and 12-point quadrature
    as the previously frozen quad_hermite baseline. Existing baseline does
    abs(hermite - chord); this returns its signed components.
    """
    k = np.asarray(knots, dtype=int)
    t = k / 1024.0
    h = np.diff(t)
    x = np.column_stack((trace.b[k], trace.h[k]))
    v = np.diff(x, axis=0) / h[:, None]
    n = len(h)
    result = np.empty(n, float)
    u = _GU
    b0 = (2 * u**3 - 3 * u * u + 1)[:, None]
    b1 = (u**3 - 2 * u * u + u)[:, None]
    b2 = (-2 * u**3 + 3 * u * u)[:, None]
    b3 = (u**3 - u * u)[:, None]
    db0 = (6 * u * u - 6 * u)[:, None]
    db1 = (3 * u * u - 4 * u + 1)[:, None]
    db2 = (-6 * u * u + 6 * u)[:, None]
    db3 = (3 * u * u - 2 * u)[:, None]
    for i, (s, e) in enumerate(zip(k[:-1], k[1:])):
        left = 0.5 * (v[(i - 1) % n] + v[i])
        right = 0.5 * (v[i] + v[(i + 1) % n])
        path = b0 * x[i] + b1 * h[i] * left + b2 * x[i + 1] + b3 * h[i] * right
        deriv = db0 * x[i] + db1 * h[i] * left + db2 * x[i + 1] + db3 * h[i] * right
        integrand = (
            path[:, 1] * weighted_w(path[:, 0] * trace.cal.bscale, trace.cal.bcrit) * deriv[:, 0]
        )
        herm = float(np.sum(_GW * integrand)) * trace.factor
        result[i] = herm - trace.segment(int(s), int(e))[5]
    return result


def next_gap_by_area(method, trace, knots):
    """Return midpoint index using no hidden dense samples or future outcomes.

    global score uses 3/4 local-defect removal as a QUADRATIC-path lookahead;
    it is a heuristic, not a theorem about full irregular CDE paths.
    """
    k = list(knots)
    elig = [i for i in range(len(k) - 1) if k[i + 1] - k[i] > 1]
    if not elig:
        raise ValueError("No unobserved midpoint")
    if method == "hermite_signed_global":
        e = observed_hermite_signed_surplus(trace, k)
    else:
        e = predicted_chord_errors(trace, k, method)
    if method.endswith("_global"):
        total = float(np.sum(e))
        values = np.array([abs(total) - abs(total - 0.75 * e[i]) for i in elig])
    else:
        values = np.abs(e[elig])
    j = elig[int(np.argmax(values))]
    return (k[j] + k[j + 1]) // 2
