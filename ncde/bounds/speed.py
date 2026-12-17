"""Leakage-free calibration for Euclidean 3D speed bounds.

Coverage pertains to the maximum adjacent finite-difference slope of the
PREPROCESSED dense digital record, not to the unknown continuous derivative.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch

from ncde.data import dense_slope, init_indices, observed_slopes


def true_gap_slopes(path: np.ndarray, idx: np.ndarray):
    return np.array([dense_slope(path, int(a), int(b)) for a, b in zip(idx[:-1], idx[1:])])


def check_calibration_size(methods, count):
    needed = {
        "local_90": 9,
        "accel_cal90": 9,
        "local_95": 19,
        "global_cal_95": 19,
        "accel_cal95": 19,
        "global_cal95": 19,
        "accel_cal99": 99,
        "local_99": 99,
    }
    for name in methods:
        if count < needed.get(name, 0):
            raise ValueError(
                f"{name} requires at least {needed[name]} calibration paths, got {count}"
            )


def conformal_quantile(residuals, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1")
    scores = np.sort(np.asarray(residuals, float))
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return float("inf") if k > len(scores) else max(0.0, float(scores[k - 1]))


class Bounds3D:
    def __init__(self, device):
        self.device = torch.device(device)

    def fit(
        self,
        data,
        initial: int,
        regime: str,
        seed: int,
        alpha: float = 0.05,
        *,
        midpoint=False,
        train_samples=300,
    ):
        def indices(x, j):
            if midpoint:
                return first_middle_last(len(x))
            return init_indices(len(x), initial, regime, seed + int(j) * 701 + initial)

        rng = np.random.default_rng(seed + initial * 41 + (regime == "irregular") * 998)
        selected = rng.choice(
            len(data.train), size=min(train_samples, len(data.train)), replace=False
        )
        observed = []
        actual = []
        for j in selected:
            x = data.train[int(j)]
            ix = indices(x, j)
            observed.extend(observed_slopes(x[ix], ix, len(x)))
            actual.extend(true_gap_slopes(x, ix))
        a = torch.as_tensor(observed, dtype=torch.float32, device=self.device)
        b = torch.as_tensor(actual, dtype=torch.float32, device=self.device)
        raw_k = torch.nn.Parameter(torch.tensor(-0.5, device=self.device))
        raw_b = torch.nn.Parameter(torch.tensor(1.0, device=self.device))
        optim = torch.optim.Adam([raw_k, raw_b], lr=0.06)
        for _ in range(160):
            optim.zero_grad(set_to_none=True)
            kappa = 1 + torch.nn.functional.softplus(raw_k)
            beta = torch.nn.functional.softplus(raw_b)
            r = b - kappa * a - beta
            loss = torch.maximum(0.65 * r, -0.35 * r).mean() + 1e-5 * (
                kappa.square() + beta.square()
            )
            loss.backward()
            optim.step()
        kappa = float((1 + torch.nn.functional.softplus(raw_k)).detach())
        beta = float(torch.nn.functional.softplus(raw_b).detach())
        scores = []
        for j, x in enumerate(data.cal):
            ix = indices(x, j)
            sec = observed_slopes(x[ix], ix, len(x))
            real = true_gap_slopes(x, ix)
            scores.append(float(np.max(real - (kappa * sec + beta))))
        q = conformal_quantile(scores, alpha)
        globalL = 1.15 * max(dense_slope(p) for p in data.train)
        if not np.isfinite(q):
            raise RuntimeError("Calibration set too small for requested alpha")
        return {
            "kappa": kappa,
            "beta": beta,
            "q": q,
            "global_L": float(globalL),
            "alpha": alpha,
            "n_cal": len(data.cal),
            "regime": regime,
            "initial": initial,
            "discrete_speed_only": True,
        }

    def predict(self, sk, mode: str, cfg: dict):
        sec = torch.linalg.vector_norm(
            torch.diff(sk.observations.to(torch.float64), dim=0), dim=-1
        ) / torch.diff(sk.time.to(torch.float64))
        if mode == "global":
            limits = sec.new_full(sec.shape, cfg["global_L"])
        elif mode == "practical":
            limits = cfg["kappa"] * sec + cfg["beta"] + cfg["q"]
        else:
            raise ValueError(mode)
        return torch.maximum(limits, sec).to(dtype=sk.observations.dtype)


def dense_coverage(path: np.ndarray, idx: np.ndarray, L: np.ndarray):
    needed = true_gap_slopes(path, idx)
    good = needed <= L * (1 + 1e-6)
    return bool(good.all()), float(good.mean()), needed


def first_middle_last(n: int) -> np.ndarray:
    if n < 3:
        raise ValueError("Need at least 3 samples")
    return np.array([0, (n - 1) // 2, n - 1], dtype=np.int64)


def fit_bounds(
    data, seed: int = 20261105, alpha: float = 0.05, train_samples: int = 300, device="cpu"
):
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between zero and one")
    if len(data.cal) < max(3, math.ceil(1 / alpha) - 1):
        raise ValueError(f"Calibration split too small for alpha={alpha} (n_cal={len(data.cal)})")

    cfg = Bounds3D(device).fit(
        data, 3, "uniform", seed, alpha, midpoint=True, train_samples=train_samples
    )
    cfg.update(
        initial_rule="first_middle_last_floor",
        inherited_after_acquisition=True,
        seed=seed,
        n_train_selected=min(train_samples, len(data.train)),
    )
    return cfg


def initial_limits(x: np.ndarray, t: np.ndarray, cfg: dict) -> np.ndarray:
    if len(x) != 3 or len(t) != 3:
        raise ValueError("initial_limits only on original 3 knots")
    h = np.diff(t)
    sec = np.linalg.norm(np.diff(x.astype(np.float64), axis=0), axis=-1) / h
    L = cfg["kappa"] * sec + cfg["beta"] + cfg["q"]
    return np.maximum(L, sec)


def inherited_limits(
    initial_t: np.ndarray, initial_L: np.ndarray, current_t: np.ndarray
) -> np.ndarray:
    parent = np.searchsorted(initial_t, current_t[:-1], side="right") - 1
    return np.asarray(initial_L, float)[np.clip(parent, 0, len(initial_L) - 1)]


def inherited_feasibility(
    initial_t: np.ndarray, initial_L: np.ndarray, current_t: np.ndarray, current_x: np.ndarray
):
    L = inherited_limits(initial_t, initial_L, current_t)
    chord = np.linalg.norm(np.diff(current_x.astype(np.float64), axis=0), axis=-1)
    ell = L * np.diff(current_t)
    ok = chord <= ell * (1 + 1e-9) + 1e-10
    return ok, L, chord, ell


L_NAMES = (
    "secant",
    "local_fit",
    "local_90",
    "local_95",
    "local_99",
    "global_train",
    "global_cal_95",
    "oracle_dense",
)


def calibrate_L(a, data, nobs, regime, seed):
    # Train/cal split is already fixed. Reserve disjoint subsets for speed vs output calibration.
    traincal_end = min(a.cal_l_size, len(data.cal))
    chosen = getattr(a, "methods", L_NAMES)
    check_calibration_size(chosen, traincal_end)
    if set(chosen) <= {"secant", "global_train", "oracle_dense"}:
        return {"global_train": 1.15 * max(dense_slope(x) for x in data.train)}
    if traincal_end == len(data.cal) and getattr(a, "calibrate_output", False):
        raise RuntimeError("Need cal points held out for output calibration")
    ldata = dataclasses.replace(data, cal=data.cal[:traincal_end], y_cal=data.y_cal[:traincal_end])
    source_seed = seed + 20261105 + 17 * nobs + (regime == "irregular") * 101
    bs = Bounds3D(a.device)
    # Only kappa and beta are used from this fit. The selected quantiles follow below.
    c = bs.fit(ldata, nobs, regime, seed=source_seed, alpha=0.05 if traincal_end >= 19 else 0.5)
    kappa, beta = c["kappa"], c["beta"]
    residuals = []
    globals = []
    for j, xx in enumerate(ldata.cal):
        ii = init_indices(len(xx), nobs, regime, source_seed + j * 701 + nobs)
        sc = observed_slopes(xx[ii], ii, len(xx))
        rl = true_gap_slopes(xx, ii)
        residuals.append(float(np.max(rl - kappa * sc - beta)))
        globals.append(float(dense_slope(xx)))
    train_global = float(c["global_L"])
    global_anchor = np.quantile([dense_slope(x) for x in data.train], 0.9)
    methods = {
        "kappa": kappa,
        "beta": beta,
        "q90": conformal_quantile(residuals, 0.10),
        "q95": conformal_quantile(residuals, 0.05),
        "q99": conformal_quantile(residuals, 0.01),
        "global_train": train_global,
        "global_cal_95": max(
            0.0,
            float(global_anchor + conformal_quantile(np.asarray(globals) - global_anchor, 0.05)),
        ),
        "global_anchor_train90": float(global_anchor),
        "n_cal_L": len(ldata.cal),
        "n_cal_output": min(a.cal_output_size, max(0, len(data.cal) - len(ldata.cal))),
        "seed": source_seed,
        "regime": regime,
        "nobs": nobs,
        "digital_speed_only": True,
    }
    return {
        k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in methods.items()
    }


def speed_limits(name, observed, idx, full_path, cal):
    n = len(full_path)
    h = np.diff(idx) / (n - 1)
    disp = np.diff(observed.astype(float), axis=0)
    sec = np.linalg.norm(disp, axis=-1) / h
    if name == "secant":
        L = sec.copy()
    elif name == "local_fit":
        L = cal["kappa"] * sec + cal["beta"]
    elif name.startswith("local_"):
        kk = int(name.split("_")[1])
        L = cal["kappa"] * sec + cal["beta"] + cal["q" + str(kk)]
    elif name == "global_train":
        L = np.full_like(sec, cal["global_train"])
    elif name == "global_cal_95":
        L = np.full_like(sec, cal["global_cal_95"])
    elif name == "oracle_dense":
        L = true_gap_slopes(full_path, idx) * 1.000001
    else:
        raise ValueError(name)
    return np.maximum(L, sec * (1 + 1e-10)), sec, h
