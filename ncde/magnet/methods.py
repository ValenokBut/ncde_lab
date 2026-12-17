"""Measurement policies and the fixed high-flux target shared by both MagNet suites."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ncde.magnet.core import (
    Trace,
    calibrate,
    local_closed_path,
    observed_secant_max,
    physical_high_integral,
    score_state,
    weighted_w,
)
from ncde.magnet.lie_area import NEW_METHODS, next_gap_by_area
from ncde.magnet.prepare import hdigest

# From the T37 EXPLORATORY run's frozen calibration.json, NOT from N87 evaluation.
FROZEN_BCRIT_T = 0.04890161007642746
FROZEN_TARGET_DESCRIPTION = "w(B) = 0.05 + 0.95 sigmoid((B^2 - Bcrit^2)/(0.20 Bcrit^2))"
FROZEN_METHODS = (
    "max_r_high",
    "max_area",
    "weighted_gap",
    "longest",
    "max_safe_high",
    "weighted_curvature",
    "quad_hermite",
    "random",
)
GAUSS_U, GAUSS_W = np.polynomial.legendre.leggauss(12)
GAUSS_U = (GAUSS_U + 1.0) / 2.0
GAUSS_W = GAUSS_W / 2.0


def load_prepared(path: Path):
    with np.load(path, allow_pickle=False) as a:
        rows = {k: np.array(a[k]) for k in a.files}
    if rows["B"].ndim != 2 or rows["B"].shape != rows["H"].shape or rows["B"].shape[1] != 1024:
        raise ValueError("Expected B,H shape (N,1024)")
    if not np.isfinite(rows["B"]).all() or not np.isfinite(rows["H"]).all():
        raise ValueError("Non-finite waveforms")
    return rows


def new_material_calibration(cal, args):
    """Freeze physical target threshold; separately estimate only new-material scales and L."""

    class Args:
        scale_count = args.scale_count
        alpha = args.alpha
        init_gaps = args.init_gaps

    c = calibrate(cal["B"], cal["H"], Args)
    ref = []
    for B, H in zip(cal["B"][: args.scale_count], cal["H"][: args.scale_count]):
        b, h = local_closed_path(B / c.bscale, H / c.hscale)
        ref.append(abs(physical_high_integral(b, h, c.bscale, c.hscale, FROZEN_BCRIT_T)))
    return replace(c, bcrit=FROZEN_BCRIT_T, reference_high=max(1e-12, float(np.median(ref))))


def observed_velocities(trace: Trace, knots: list[int]):
    p = np.array([[trace.b[k], trace.h[k]] for k in knots], dtype=float)
    dt = np.diff(knots) / 1024.0
    return np.diff(p, axis=0) / dt[:, None], dt


def observed_curvature_score(trace: Trace, knots: list[int], i: int):
    slopes, dt = observed_velocities(trace, knots)
    m = len(slopes)
    here, prev, next_ = slopes[i], slopes[(i - 1) % m], slopes[(i + 1) % m]

    def turn(a, b):
        aa = np.linalg.norm(a)
        bb = np.linalg.norm(b)
        if aa < 1e-12 or bb < 1e-12:
            return 0.0
        return max(0.0, 1.0 - float(np.dot(a, b) / (aa * bb)))

    # Predeclared curvature multiplier in [1,3]; no outcome-tuned parameter.
    change = 0.5 * (turn(prev, here) + turn(here, next_))
    s, e = knots[i : i + 2]
    w = trace.segment(s, e)[3]
    return float(w * dt[i] ** 2 * (1.0 + change))


def observed_hermite_surplus(trace: Trace, knots: list[int], i: int):
    """Physics-aware interpolatory quadrature estimate using only CURRENT observed knots.

    Cubic Hermite path via adjacent observed secants. Select by estimated
    correction to Y-chord estimator, never by true hidden midpoint/error.
    """
    slopes, dt = observed_velocities(trace, knots)
    m = len(slopes)
    s, e = knots[i : i + 2]
    v = slopes[i]
    left = 0.5 * (slopes[(i - 1) % m] + v)
    right = 0.5 * (v + slopes[(i + 1) % m])
    x0 = np.array([trace.b[s], trace.h[s]], float)
    x1 = np.array([trace.b[e], trace.h[e]], float)
    u = GAUSS_U
    basis0 = (2 * u**3 - 3 * u**2 + 1)[:, None]
    basis1 = (u**3 - 2 * u**2 + u)[:, None]
    basis2 = (-2 * u**3 + 3 * u**2)[:, None]
    basis3 = (u**3 - u**2)[:, None]
    path = basis0 * x0 + basis1 * dt[i] * left + basis2 * x1 + basis3 * dt[i] * right
    deriv = (
        (6 * u * u - 6 * u)[:, None] * x0
        + (3 * u * u - 4 * u + 1)[:, None] * dt[i] * left
        + (-6 * u * u + 6 * u)[:, None] * x1
        + (3 * u * u - 2 * u)[:, None] * dt[i] * right
    )
    herm = (
        float(
            np.sum(
                GAUSS_W
                * path[:, 1]
                * weighted_w(path[:, 0] * trace.cal.bscale, trace.cal.bcrit)
                * deriv[:, 0]
            )
        )
        * trace.factor
    )
    chord = float(trace.segment(s, e)[5])
    return abs(herm - chord)


def choose_gap(method: str, trace: Trace, knots: list[int], L: float, rng):
    if method in NEW_METHODS:
        return next_gap_by_area(method, trace, knots)
    elig = [i for i, (s, e) in enumerate(zip(knots[:-1], knots[1:])) if e - s > 1]
    if not elig:
        raise ValueError("No unobserved midpoint remains")
    if method == "random":
        i = elig[int(rng.integers(len(elig)))]
        return (knots[i] + knots[i + 1]) // 2
    values = []
    for i in elig:
        s, e = knots[i : i + 2]
        dt, chord, _, wmid, _, _ = trace.segment(s, e)
        if method == "longest":
            sc = dt
        elif method == "max_area":
            sc = trace.local_scores(s, e, L)[0]
        elif method == "max_r_high":
            sc = trace.local_scores(s, e, L)[2]  # EXACT PRIOR METHOD
        elif method == "weighted_gap":
            sc = wmid * dt * dt  # EXACT PRIOR BASELINE
        elif method == "max_safe_high":
            sc = trace.local_scores(s, e, L)[1]
        elif method == "weighted_curvature":
            sc = observed_curvature_score(trace, knots, i)
        elif method == "quad_hermite":
            sc = observed_hermite_surplus(trace, knots, i)
        else:
            raise ValueError(method)
        values.append(sc)
    idx = elig[int(np.argmax(values))]
    return (knots[idx] + knots[idx + 1]) // 2


def simulate_one(trace: Trace, method: str, args, ex_index: int, mid: str):
    knots = list(trace.knots)
    observed = observed_secant_max(trace.b, trace.h, knots)
    L = max(trace.L0, observed * (1 + 1e-12))
    rng = np.random.default_rng(int(hdigest("rng", args.seed, mid, method)[:15], 16))
    errors_high = []
    errors_core = []
    exact_full = []
    safe = []
    lead = []
    points = {0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, args.max_budget}
    points = {b for b in points if b <= args.max_budget}
    recorded = []
    for budget in range(args.max_budget + 1):
        if budget > 0:
            point = choose_gap(method, trace, knots, L, rng)
            knots.append(point)
            knots.sort()
            observed = observed_secant_max(trace.b, trace.h, knots)
            L = max(trace.L0, observed * (1 + 1e-12))
        state = score_state(trace, knots, L)
        high = state["high_abs_error"] / max(abs(trace.W_high), 0.1 * trace.cal.reference_high)
        core = abs(abs(trace.W_full) - abs(state["full_estimate"])) / max(
            abs(trace.W_full), 0.1 * trace.cal.reference_full
        )
        errors_high.append(high)
        errors_core.append(core)
        exact_full.append(state["full_radius"])
        safe.append(state["high_safe_radius"])
        lead.append(state["high_leading_radius"])
        if budget in points:
            recorded.append(
                dict(
                    example_index=ex_index,
                    measurement_id=mid,
                    method=method,
                    budget=budget,
                    high_normalized_error=high,
                    core_loss_normalized_error=core,
                    high_absolute_error=state["high_abs_error"],
                    full_radius=state["full_radius"],
                    high_safe_radius=state["high_safe_radius"],
                    high_leading_radius=state["high_leading_radius"],
                    dense_discrete_covered=int(trace.dense_L <= L + 1e-10),
                    full_ref_in_interval=int(
                        state["full_abs_error"] <= state["full_radius"] + 1e-8
                    ),
                    high_ref_in_interval=int(
                        state["high_abs_error"] <= state["high_safe_radius"] + 1e-8
                    ),
                    knot_indices=";".join(map(str, knots)),
                )
            )

    def area(v):
        return float(np.trapezoid(v, dx=1.0) / args.max_budget)

    return recorded, dict(
        example_index=ex_index,
        measurement_id=mid,
        method=method,
        high_error_auc=area(errors_high),
        core_error_auc=area(errors_core),
        exact_area_radius_auc=area(exact_full),
        high_safe_radius_auc=area(safe),
        high_leading_radius_auc=area(lead),
        final_high_error=errors_high[-1],
        final_core_error=errors_core[-1],
    )


def cluster_paired(delta, groups, rng, reps=3000):
    """Cluster bootstrap/group sign-flips, group by operating conditions.

    Note: groups are approximate acquisition-condition clusters, not truly
    independent laboratories/cores. Interpret uncertainty descriptively.
    """
    unique, enc = np.unique(groups, return_inverse=True)
    k = len(unique)
    sums = np.bincount(enc, weights=delta, minlength=k)
    sizes = np.bincount(enc, minlength=k)
    reps_idx = rng.integers(k, size=(reps, k))
    avg = np.sum(sums[reps_idx], axis=1) / np.sum(sizes[reps_idx], axis=1)
    lo, hi = np.quantile(avg, [0.025, 0.975])
    signs = rng.choice(np.array([-1, 1]), size=(reps, k))
    test = np.abs(signs @ sums / len(delta))
    p = (1 + np.sum(test >= abs(float(delta.mean())))) / (reps + 1)
    return float(delta.mean()), float(lo), float(hi), float(p), int(k)


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    out = np.empty(m)
    prev = 0.0
    for j, idx in enumerate(order):
        prev = max(prev, min(1.0, (m - j) * pvals[idx]))
        out[idx] = prev
    return out.tolist()
