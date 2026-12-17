"""Post-hoc diagnostics: training-calibrated constraints and RK4 resolution.

Dense held-out paths are used ONLY here, after checkpoint selection, and never
in augmentation or sampling at inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicSpline

from ncde.robustness.geometry import prepare_split


def physical_coverage(paths, prepared, mode):
    rows = []
    for i, (raw, pp) in enumerate(zip(paths, prepared)):
        n = len(raw)
        dt = 1 / (n - 1)
        sl = np.max(np.linalg.norm(np.diff(raw, axis=0), axis=-1)) / dt
        ac = np.max(np.linalg.norm(np.diff(raw, n=2, axis=0), axis=-1)) / dt**2
        t = np.linspace(0, 1, n)
        ref = CubicSpline(pp.times, raw[pp.indices], bc_type="natural", axis=0)(t)
        max_d = float(np.linalg.norm(raw - ref, axis=-1).max())
        rows.append(
            {
                "sample_id": i,
                "regime": mode,
                "dense_speed": sl,
                "dense_acceleration": ac,
                "L_chosen": pp.L,
                "M_chosen": pp.M,
                "dense_ref_distance": max_d,
                "rho": pp.rho,
                "speed_covered": int(sl <= pp.L),
                "acceleration_covered": int(ac <= pp.M),
                "corridor_covered": int(max_d <= pp.rho),
                "all_covered": int(sl <= pp.L and ac <= pp.M and max_d <= pp.rho),
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def solver_refinement(
    model,
    paths,
    labels,
    nobs,
    regime,
    seed,
    microsteps,
    limits,
    rho,
    speed_slack,
    accel_slack,
    max_dx,
    device,
    n=64,
):
    n = min(n, len(paths))
    pp1 = prepare_split(
        paths[:n], labels[:n], nobs, regime, seed, microsteps, limits, rho, speed_slack, accel_slack
    )
    pp2 = prepare_split(
        paths[:n],
        labels[:n],
        nobs,
        regime,
        seed,
        microsteps * 2,
        limits,
        rho,
        speed_slack,
        accel_slack,
    )
    rows = []
    old_dx = model.max_dx
    try:
        for i in range(n):
            x1 = torch.from_numpy(pp1[i].base).to(device)[None]
            x2 = torch.from_numpy(pp2[i].base).to(device)[None]
            model.max_dx = max_dx
            l1 = model.integrate(x1)
            model.max_dx = max_dx * 0.5
            l2 = model.integrate(x2)
            rows.append(
                {
                    "sample_id": i,
                    "max_logit_difference": float((l1 - l2).abs().max()),
                    "class_changed": int(int(l1.argmax()) != int(l2.argmax())),
                    "mean_abs_logit_diff": float((l1 - l2).abs().mean()),
                }
            )
    finally:
        model.max_dx = old_dx
    return pd.DataFrame(rows)
