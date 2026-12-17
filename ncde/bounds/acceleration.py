"""Acceleration proxies, calibration and per-gap area support bounds."""

import math

import numpy as np

from ncde.data import init_indices

M_NAMES = (
    "accel_fit",
    "accel_cal90",
    "accel_cal95",
    "accel_cal99",
    "global_cal95",
    "global_train_max",
    "oracle_dense",
)


def digital_accel(x):
    """Finite diff acceleration for equally spaced ORIGINAL dense digital samples, time in [0,1]."""
    n = len(x)
    if n < 3:
        return 0.0
    return float(
        np.max(np.linalg.norm(np.diff(np.asarray(x, float), n=2, axis=0), axis=-1) * (n - 1) ** 2)
    )


def sparse_accel_proxy(x, idx, n):
    if len(idx) < 3:
        return 0.0
    h = np.diff(idx) / (n - 1)
    v = np.diff(np.asarray(x, float), axis=0) / h[:, None]
    curv = np.linalg.norm(np.diff(v, axis=0), axis=1) / ((h[:-1] + h[1:]) / 2.0)
    return float(np.max(curv))


def conformal_quantile(values, alpha):
    x = np.sort(np.asarray(values, float))
    k = int(math.ceil((len(x) + 1) * (1 - alpha))) - 1
    return float(x[min(max(0, k), len(x) - 1)])


def calibrate_M(data, nobs, regime, seed, n_cal):
    from sklearn.linear_model import LinearRegression

    rngseed = 20261105 + seed + 107 * nobs + int(regime == "irregular") * 311
    # Fit on TRAIN only. Each object contributes one globally valid digital max-acceleration proxy.
    feats = []
    targets = []
    for j, full in enumerate(data.train):
        idx = init_indices(len(full), min(nobs, len(full)), regime, rngseed + j * 1013)
        feats.append(sparse_accel_proxy(full[idx], idx, len(full)))
        targets.append(digital_accel(full))
    reg = LinearRegression(positive=True).fit(np.array(feats)[:, None], np.array(targets))
    k = float(max(0, reg.coef_[0]))
    b = float(max(0, reg.intercept_))
    nc = min(n_cal, len(data.cal))
    if nc < 8:
        raise ValueError("Not enough calibration trajectories")
    residuals = []
    allmax = []
    for j, full in enumerate(data.cal[:nc]):
        idx = init_indices(len(full), min(nobs, len(full)), regime, rngseed + 100000 + j * 1013)
        residuals.append(
            digital_accel(full) - k * sparse_accel_proxy(full[idx], idx, len(full)) - b
        )
        allmax.append(digital_accel(full))
    anchor = float(np.quantile(targets, 0.90))
    q95 = conformal_quantile(np.asarray(allmax) - anchor, 0.05)
    return dict(
        kappa=k,
        beta=b,
        q90=conformal_quantile(residuals, 0.10),
        q95=conformal_quantile(residuals, 0.05),
        q99=conformal_quantile(residuals, 0.01),
        global_anchor=anchor,
        global_cal95=max(0.0, anchor + q95),
        global_train_max=1.15 * max(targets),
        n_train=len(targets),
        n_cal=nc,
        median_train_M=float(np.median(targets)),
        max_train_M=float(max(targets)),
    )


def M_from(name, full, idx, cal):
    if name == "oracle_dense":
        return digital_accel(full) * 1.000001
    if name == "global_train_max":
        return cal["global_train_max"]
    if name == "global_cal95":
        return cal["global_cal95"]
    pred = cal["kappa"] * sparse_accel_proxy(full[idx], idx, len(full)) + cal["beta"]
    if name == "accel_fit":
        return max(0.0, pred)
    if name.startswith("accel_cal"):
        s = name.split("cal")[1]
        return max(0.0, pred + cal["q" + s])
    raise ValueError(name)


def R_accel(observed, idx, n, coeff, M):
    """Rigorous AREA support upper bound for ||X''||<=M, not tight and NOT certified output bound.

    Write X=chord+Y, Y(0)=Y(h)=0, ||Y||<=Mt(h-t)/2, ||Y'||<=Mh/2.
    a=∫Y∧d(chord)+.5∫Y∧dY, so |w·a|<=|w×d| M h²/12+|w|M² h⁴/32.
    """
    d = np.diff(observed.astype(float), axis=0)
    h = np.diff(idx) / (n - 1)
    w = np.stack([coeff[..., 2], -coeff[..., 1], coeff[..., 0]], axis=-1)  # [G,K,3]
    WXd = np.linalg.norm(np.cross(w, d[:, None, :]), axis=-1)
    W = np.linalg.norm(w, axis=-1)
    local = WXd * (M * h[:, None] ** 2) / 12 + W * (M * M * h[:, None] ** 4) / 32
    return local.sum(axis=0), local
