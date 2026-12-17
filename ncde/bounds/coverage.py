"""Audit a leading-order radius against held-out dense recordings."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq

from ncde.bounds.dido import DidoGeometry
from ncde.bounds.speed import L_NAMES as METHODS
from ncde.bounds.speed import calibrate_L, conformal_quantile, speed_limits, true_gap_slopes
from ncde.bounds.support import Certificate3D, Skeleton, joint_support
from ncde.checkpoints import digest
from ncde.data import init_indices, load_data
from ncde.runtime import resolve_device


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        prog="python main.py coverage",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("outputs/coverage"))
    p.add_argument("--modes", type=str, default="mixed")
    p.add_argument("--interps", type=str, default="cubic")
    p.add_argument("--seeds", "--seed", type=str, default="0")
    p.add_argument("--nobs", type=str, default="9,17")
    p.add_argument("--regimes", type=str, default="irregular")
    p.add_argument("--methods", "--L-methods", type=str, default=",".join(METHODS))
    p.add_argument("--samples", type=int, default=80)
    p.add_argument("--cal-l-size", type=int, default=100)
    p.add_argument("--cal-output-size", type=int, default=60)
    p.add_argument(
        "--calibrate-output",
        action="store_true",
        help="split conformal output correction from disjoint cal subset",
    )
    p.add_argument("--alpha-out", type=float, default=0.05)
    p.add_argument("--dido-steps", type=int, default=45001)
    p.add_argument("--arc-steps", type=int, default=16)
    p.add_argument("--random-pairs", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Synthetic data and synthetic frozen model, no real conclusions",
    )
    p.add_argument(
        "--skip-probes",
        action="store_true",
        help="Only dense coverage/leading error, no extremal continuations",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument(
        "--summary-only",
        action="store_true",
        help="Only aggregate completed CSV, no model evaluation",
    )
    a = p.parse_args(argv)
    a.project = a.project.resolve()
    a.out = a.out.resolve()
    a.checkpoint_root = (
        a.project / "runs" if a.checkpoint_root is None else a.checkpoint_root
    ).resolve()
    a.device = resolve_device(a.device)
    a.modes = a.modes.split(",")
    a.interps = a.interps.split(",")
    a.seeds = [int(z) for z in a.seeds.split(",")]
    a.nobs = [int(z) for z in a.nobs.split(",")]
    a.regimes = a.regimes.split(",")
    a.methods = a.methods.split(",")
    if a.checkpoint and (a.smoke or len(a.seeds) * len(a.interps) * len(a.modes) != 1):
        p.error("A single checkpoint needs one real model.")
    if any(s not in METHODS for s in a.methods):
        raise ValueError(f"Unknown method; choose from {METHODS}")
    if any(s not in ["dense", "mixed"] for s in a.modes):
        raise ValueError("modes dense,mixed")
    if any(s not in ["linear", "cubic"] for s in a.interps):
        raise ValueError("interps linear,cubic")
    if a.arc_steps < 8 or a.samples < 1 or a.random_pairs < 0 or a.cal_l_size < 5:
        raise ValueError("Invalid sample/arc/cal params")
    return a


def canonical_json(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, indent=2)


def find_dataset(project, preferred):
    from ncde.checkpoints import resolve_data

    return resolve_data({}, preferred or project / "data" / "CharacterTrajectories.zip")


def load_model(a, ds, mode, interp, seed):
    from ncde.checkpoints import digest, load_network, select
    from ncde.model import NeuralCDE

    if a.smoke:
        torch.manual_seed(44)
        model = (
            NeuralCDE(classes=len(ds.labels), hidden=12, width=16)
            .to(a.device)
            .eval()
            .requires_grad_(False)
        )
        return model, {
            "checkpoint": "SYNTHETIC_SMOKE_ONLY",
            "hidden": 12,
            "width": 16,
            "max_dx": 0.35,
            "min_substeps": 2,
        }
    ck, cfg = select(a.checkpoint_root, mode, interp, seed, getattr(a, "checkpoint", None))
    if cfg.get("synthetic", False):
        raise ValueError("Synthetic checkpoints cannot be used with real data.")
    if cfg.get("classes", ds.labels) != ds.labels:
        raise ValueError("Checkpoint class order differs from the dataset.")
    model = load_network(ck, cfg, a.device, len(ds.labels), frozen=True)
    return model, dict(checkpoint=str(ck), sha256=digest(ck), arch="NeuralCDE")


def dense_signed_areas(full_path, idx):
    """Dense PWL signed level-two area relative to each sparse chord; [G,3]."""
    a = np.zeros((len(idx) - 1, 3), dtype=float)
    for i, (l, r) in enumerate(zip(idx[:-1], idx[1:])):
        sub = np.asarray(full_path[l : r + 1], dtype=np.float64)
        coords = sub[:-1] - sub[0]
        increments = np.diff(sub, axis=0)
        a[i, 0] = 0.5 * np.sum(coords[:, 0] * increments[:, 1] - coords[:, 1] * increments[:, 0])
        a[i, 1] = 0.5 * np.sum(coords[:, 0] * increments[:, 2] - coords[:, 2] * increments[:, 0])
        a[i, 2] = 0.5 * np.sum(coords[:, 1] * increments[:, 2] - coords[:, 2] * increments[:, 1])
    return a


def _get_plane_basis(n):
    e = np.eye(3)[np.argmin(np.abs(n))]
    a = np.cross(e, n)
    a = a / np.linalg.norm(a)
    return a, np.cross(n, a)


def _theta(ratio):
    if ratio <= 1e-11:
        return 2 * math.pi
    if ratio >= 1.0 - 1e-12:
        return 0.0
    return brentq(lambda th: 2 * math.sin(th * 0.5) / th - ratio, 1e-10, 2 * math.pi, xtol=1e-12)


def dido_arc(p0, p1, normal, length, steps=16, sign=1):
    """Max-area planar circular arc with parallel drift, exact continuous speed = length/h.

    Return equal-time sample points [steps+1, 3]. Projected area along normal is
    +/- DidoSupport(radius,long). The PWL path through returned knots is speed feasible.
    """
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    chord = np.linalg.norm(d)
    if length < chord - 1e-7:
        raise ValueError("Infeasible Dido arc")
    t = np.linspace(0, 1, steps + 1)
    if length <= chord * (1 + 1e-12) or length <= 1e-12:
        return p0[None] + t[:, None] * d
    n = np.asarray(normal, float)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        n = np.array([0.0, 0.0, 1.0])
    else:
        n /= norm
    par = float(np.dot(d, n))
    perp = d - par * n
    r = float(np.linalg.norm(perp))
    ellp = float(np.sqrt(max(0.0, length**2 - par**2)))
    if ellp < r - 1e-8:
        raise ValueError("Projected arc infeasible")
    if ellp <= r * (1 + 1e-12):
        return p0[None] + t[:, None] * d
    e1 = perp / r if r > 1e-12 else _get_plane_basis(n)[0]
    e2 = np.cross(n, e1) * float(sign)
    theta = _theta(r / ellp)
    if theta < 1e-8:
        return p0[None] + t[:, None] * d
    R = ellp / theta
    a = (t - 0.5) * theta
    ans = (
        p0[None]
        + t[:, None] * par * n[None]
        + R * (np.sin(a) + np.sin(theta / 2))[:, None] * e1[None]
        + R * (np.cos(theta / 2) - np.cos(a))[:, None] * e2[None]
    )
    ans[0] = p0
    ans[-1] = p1
    return ans


def gen_completions(
    skeleton: np.ndarray,
    L: np.ndarray,
    h: np.ndarray,
    c_top: np.ndarray,
    arc_steps: int,
    random_pairs: int,
    seed: int,
):
    """Dido +/- c-directed, plus random normal +/- Dido per gap, all feasible under L.

    All continuations match *all* skeleton knots; no hidden true data used.
    """
    g = len(h)
    dirs = np.stack([c_top[:, 2], -c_top[:, 1], c_top[:, 0]], axis=-1)
    rng = np.random.default_rng(seed)
    normals = [dirs]
    for _ in range(random_pairs):
        randomv = rng.normal(size=dirs.shape)
        randomv /= np.linalg.norm(randomv, axis=-1, keepdims=True)
        normals.append(randomv)
    paths = []
    labels = []
    validmax = []
    for j, nm in enumerate(normals):
        for sg in (+1, -1):
            parts = []
            mx = 0.0
            for i in range(g):
                arr = dido_arc(skeleton[i], skeleton[i + 1], nm[i], L[i] * h[i], arc_steps, sg)
                sp = np.linalg.norm(np.diff(arr, axis=0), axis=-1) * arc_steps / h[i]
                mx = max(mx, float(np.max(sp / L[i])) if L[i] else 0.0)
                parts.append(arr[:-1])
            joined = np.concatenate(parts + [skeleton[-1:]], axis=0)
            assert np.allclose(joined[::arc_steps], skeleton, atol=2e-6), (
                "Bad Dido knot preservation"
            )
            if mx > 1.00001:
                raise RuntimeError("Generated witness violates speed budget")
            paths.append(joined.astype(np.float32))
            labels.append(
                ("directed" if j == 0 else f"random_{j}") + ("_plus" if sg == 1 else "_minus")
            )
            validmax.append(mx)
    return np.stack(paths), labels, float(max(validmax))


def ref_line(observations, steps):
    u = np.arange(steps, dtype=float) / steps
    pieces = [
        observations[i, None] + (observations[i + 1] - observations[i])[None] * u[:, None]
        for i in range(len(observations) - 1)
    ]
    return np.concatenate(pieces + [observations[-1:]], axis=0).astype(np.float32)


def forward_logits(model, inputs, device):
    with torch.no_grad():
        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        if x.ndim == 2:
            x = x[None]
        return model.integrate(x).detach().cpu().numpy()


def compute_core(model, cert, full, idx, device):
    # This original core computes c_i= grad(logit)@ bracket at beginning of gap;
    # adjoint is calculated at the END of each sparse observed gap.
    cert.reset()
    obs = full[idx]
    sk = Skeleton(
        torch.tensor(idx, device=device, dtype=torch.long),
        torch.tensor(obs, device=device, dtype=torch.float32, requires_grad=True),
        len(full),
    )
    core = cert.core(sk)
    a = int(core.logits.argmax().item())
    rivals = np.array([k for k in range(len(core.logits)) if k != a], dtype=int)
    coeff = (core.coeff[:, a, None, :] - core.coeff[:, rivals, :]).detach().cpu().numpy()
    # Select the actual reference runner-up (no target labels/hidden samples).
    runner = int(core.logits.topk(2).indices[1].item())
    target_position = int(np.flatnonzero(rivals == runner)[0])
    return core, a, rivals, coeff, target_position


def calculate_radii(dido, obs, h, L, coeff, device):
    ds = torch.as_tensor(np.diff(obs.astype(np.float64), axis=0), device=device)
    ell = torch.as_tensor(np.asarray(L * h, dtype=np.float64), device=device)
    cs = torch.as_tensor(coeff.astype(np.float64), device=device)
    with torch.no_grad():
        rr = joint_support(dido, ds[:, None, :], ell[:, None], cs).detach().cpu().numpy()
    return rr.sum(axis=0), rr


def probe_one(a, model, cert, dido, full, idx, base, cal, name, seed, target_record=True):
    obs = np.asarray(full[idx], dtype=np.float32)
    L, sec, h = speed_limits(name, obs, idx, full, cal)
    core, anchor, rivals, coeff, top_index = base["core"]
    R, local = calculate_radii(dido, obs, h, L, coeff, a.device)
    logits_ref = base["logits_ref"]
    logits_dense = base["logits_dense"]
    mref = logits_ref[anchor] - logits_ref[rivals]
    mdense = logits_dense[anchor] - logits_dense[rivals]
    delta = np.abs(mdense - mref)
    tol = 1e-5 * (1 + np.abs(mref) + np.abs(mdense))
    dense_cov = delta <= R + tol
    speed = true_gap_slopes(full, idx)
    feasible_gap = speed <= L * (1 + 1e-6) + 1e-8
    # Exact signed areas of the known dense *piecewise-linear* path: no NCDE approximation.
    truth_area = base["true_area"]
    leading = np.einsum("gkc,gc->k", coeff, truth_area)
    leading_cov = np.abs(leading) <= R + 1e-5 * (1 + R)
    feasmax = 0.0
    probe_cov = np.nan
    actual_max = np.nan
    actual_min = np.nan
    ratio = np.nan
    cover_probe_any = np.nan
    probe_all_margins_cover = np.nan
    probe_fraction_all_margins = np.nan
    spread_witness = np.nan
    spread_with_dense = np.nan
    included_dense = bool(feasible_gap.all())
    leading_plus_ratio = np.nan
    if not a.skip_probes:
        paths, labels, feasmax = gen_completions(
            obs, L, h, coeff[:, top_index, :], a.arc_steps, a.random_pairs, seed
        )
        pred = forward_logits(model, paths, a.device)
        margins = pred[:, anchor, None] - pred[:, rivals]
        # Include linear reference (zero hidden area).
        ensemble = np.concatenate([margins, mref[None]], axis=0)
        probe_cov = float(
            np.mean(
                np.abs(ensemble[:, top_index] - mref[top_index]) <= R[top_index] + tol[top_index]
            )
        )
        cover_probe_any = bool(
            np.all(
                np.abs(ensemble[:, top_index] - mref[top_index]) <= R[top_index] + tol[top_index]
            )
        )
        by_margin = np.abs(ensemble - mref[None, :]) <= R[None, :] + tol[None, :]
        probe_all_margins_cover = bool(by_margin.all())
        probe_fraction_all_margins = float(by_margin.mean())
        actual_max = float(ensemble[:, top_index].max())
        actual_min = float(ensemble[:, top_index].min())
        spread_witness = actual_max - actual_min
        # The observed dense digital path is another admissible completion IF its
        # finite-difference speed satisfies L on every small dense segment.
        if included_dense:
            actual_max = max(actual_max, float(mdense[top_index]))
            actual_min = min(actual_min, float(mdense[top_index]))
        spread_with_dense = actual_max - actual_min
        spread = spread_with_dense
        # For L=secant the limiting geometric radius is 0; a ratio to ~0 is meaningless.
        ratio = float(spread / (2 * R[top_index])) if R[top_index] > 1e-6 else np.nan
        # In the ideal full-control path, Dido +/- arcs should saturate leading budget.
        # PWL arc sampling causes O(arc_steps^-2) area undershoot.
        aplus = dense_signed_areas(paths[0], np.arange(0, len(paths[0]), a.arc_steps))
        leadplus = float(np.sum(coeff[:, top_index, :] * aplus))
        leading_plus_ratio = leadplus / R[top_index] if R[top_index] > 1e-6 else np.nan
    else:
        spread = np.nan
    return dict(
        method=name,
        sample_id=int(base["sample_id"]),
        nobs=int(len(idx)),
        regime=base["regime"],
        model_mode=base["model_mode"],
        interp=base["interp"],
        seed=int(base["seed"]),
        anchor_class=anchor,
        runnerup_class=int(rivals[top_index]),
        true_class=int(base["true_label"]),
        speed_all=int(feasible_gap.all()),
        speed_gap_fraction=float(feasible_gap.mean()),
        max_speed_excess_ratio=float(np.max(speed / L)),
        local_L_median=float(np.median(L)),
        local_L_max=float(np.max(L)),
        R_top2=float(R[top_index]),
        R_all_mean=float(R.mean()),
        R_all_max=float(R.max()),
        dense_top2_abs_error=float(delta[top_index]),
        dense_top2_error_over_R=float(delta[top_index] / R[top_index])
        if R[top_index] > 1e-10
        else np.inf,
        dense_top2_coverage=int(dense_cov[top_index]),
        dense_all_margins_coverage=int(dense_cov.all()),
        dense_margin_coverage_fraction=float(dense_cov.mean()),
        leading_top2_signed=float(leading[top_index]),
        leading_top2_coverage=int(leading_cov[top_index]),
        leading_all_coverage=int(leading_cov.all()),
        nonlinear_remainder_top2=float((mdense - mref - leading)[top_index]),
        empirical_spread=float(spread),
        empirical_spread_witness_only=float(spread_witness),
        empirical_spread_including_dense_if_speed_feasible=float(spread_with_dense),
        dense_included_in_spread=int(included_dense),
        spread_over_2R=float(ratio),
        probe_interval_coverage_fraction=float(probe_cov),
        probe_all_covered=int(cover_probe_any) if not a.skip_probes else np.nan,
        probe_all_margins_covered=int(probe_all_margins_cover) if not a.skip_probes else np.nan,
        probe_all_margins_coverage_fraction=float(probe_fraction_all_margins),
        probe_range_min=float(actual_min),
        probe_range_max=float(actual_max),
        witness_speed_max_ratio=float(feasmax),
        witness_leading_support_ratio=float(leading_plus_ratio),
        reference_margin_top2=float(mref[top_index]),
        dense_margin_top2=float(mdense[top_index]),
        leading_positive_all=int(np.all(mref - R > 0)),
        all_target_margins_json=json.dumps([float(x) for x in mref]),
        all_dense_errors_json=json.dumps([float(x) for x in delta]),
        all_radii_json=json.dumps([float(x) for x in R]),
    )


def output_calibration(a, data, cal_config, nobs, regime, model, cert, dido, methods):
    if not a.calibrate_output:
        return {}
    from ncde.data import init_indices

    start = min(a.cal_l_size, len(data.cal))
    stop = min(start + a.cal_output_size, len(data.cal))
    if not 0 < a.alpha_out < 1:
        raise ValueError("Require 0 < alpha-out < 1")
    if stop - start < math.ceil(1 / a.alpha_out) - 1:
        raise ValueError("Too few independent records for the requested output quantile")
    residuals = {method: [] for method in methods if method != "oracle_dense"}
    model.eval()
    for j in range(start, stop):
        full = data.cal[j]
        idx = init_indices(len(full), nobs, regime, 20261105 + 7717 + j * 911 + nobs)
        core, anchor, rivals, coeff, _ = compute_core(model, cert, full, idx, a.device)
        mref = forward_logits(model, ref_line(full[idx], max(3, a.arc_steps // 2)), a.device)[0]
        mtrue = forward_logits(model, full, a.device)[0]
        errors = np.abs((mtrue[anchor] - mtrue[rivals]) - (mref[anchor] - mref[rivals]))
        for method in residuals:
            L, sec, h = speed_limits(method, full[idx], idx, full, cal_config)
            radius, _ = calculate_radii(dido, full[idx], h, L, coeff, a.device)
            residuals[method].append(float(np.max(errors - radius)))
        if (j - start + 1) % 10 == 0:
            print(f"  [OUTPUT CAL] {j - start + 1}/{stop - start}", flush=True)
    q = {k: max(0.0, conformal_quantile(v, a.alpha_out)) for k, v in residuals.items()}
    return q


def build_summary(a):
    import pandas as pd

    allcsv = sorted(a.out.glob("*/samples/*.csv"))
    if not allcsv:
        print("No completed sample CSVs", flush=True)
        return
    df = pd.concat([pd.read_csv(x) for x in allcsv], ignore_index=True)
    # Test case uniquely identified by mode,interp,seed,regime,nobs, id, method.
    key = ["model_mode", "interp", "seed", "regime", "nobs", "sample_id", "method"]
    df = df.drop_duplicates(subset=key, keep="last").sort_values(key)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "all_per_sample.csv", index=False)
    result = []
    group = ["model_mode", "interp", "seed", "regime", "nobs", "method"]
    for key, g in df.groupby(group):
        row = dict(zip(group, key), n=len(g))

        def avg(col):
            return float(
                pd.to_numeric(g[col], errors="coerce").replace([np.inf, -np.inf], np.nan).mean()
            )

        def med(col):
            values = (
                pd.to_numeric(g[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            )
            return float(values.median()) if len(values) else np.nan

        for name in [
            "speed_all",
            "speed_gap_fraction",
            "dense_top2_coverage",
            "dense_all_margins_coverage",
            "leading_top2_coverage",
            "leading_all_coverage",
            "probe_all_covered",
            "probe_interval_coverage_fraction",
            "probe_all_margins_covered",
            "probe_all_margins_coverage_fraction",
            "dense_included_in_spread",
            "dense_top2_error_over_R",
            "R_top2",
            "R_all_mean",
            "empirical_spread",
            "spread_over_2R",
            "witness_speed_max_ratio",
            "witness_leading_support_ratio",
            "nonlinear_remainder_top2",
            "output_calibrated_all_coverage",
            "output_calibrated_top2_coverage",
        ]:
            if name in g:
                row["mean_" + name] = avg(name)
        for name in [
            "R_top2",
            "empirical_spread",
            "spread_over_2R",
            "dense_top2_error_over_R",
            "nonlinear_remainder_top2",
        ]:
            row["median_" + name] = med(name)
        # Wilson confidence intervals for the observed test-sample coverage proportions.
        for col in (
            "speed_all",
            "dense_top2_coverage",
            "dense_all_margins_coverage",
            "probe_all_covered",
            "probe_all_margins_covered",
            "output_calibrated_all_coverage",
        ):
            if col not in g:
                continue
            valid = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy(float)
            if not len(valid):
                continue
            z = 1.959963984540054
            n = len(valid)
            p0 = float(valid.mean())
            den = 1.0 + z * z / n
            center = (p0 + z * z / (2 * n)) / den
            half = (z / den) * math.sqrt(p0 * (1.0 - p0) / n + z * z / (4 * n * n))
            row[col + "_wilson95_low"] = center - half
            row[col + "_wilson95_high"] = center + half
        sub = g[g.speed_all == 1]
        row["n_speed_feasible"] = len(sub)
        row["dense_top2_coverage_given_speed"] = (
            float(sub.dense_top2_coverage.mean()) if len(sub) > 0 else np.nan
        )
        row["dense_all_coverage_given_speed"] = (
            float(sub.dense_all_margins_coverage.mean()) if len(sub) > 0 else np.nan
        )
        row["leading_all_coverage_given_speed"] = (
            float(sub.leading_all_coverage.mean()) if len(sub) > 0 else np.nan
        )
        row["fraction_spread_exceeds_2R"] = (
            float(np.mean(g.spread_over_2R > 1.001)) if a.skip_probes is False else np.nan
        )
        row["nondegenerate_radius_fraction"] = float(np.mean(g.R_top2 > 1e-6))
        result.append(row)
    summary = pd.DataFrame(result)
    summary.to_csv(a.out / "summary.csv", index=False)
    if a.plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            for (mode, interp, seed, regime, nobs), ss in summary.groupby(group[:-1]):
                ss = (
                    ss.set_index("method")
                    .reindex([x for x in METHODS if x in ss.method.values])
                    .reset_index()
                )
                fig, ax = plt.subplots(1, 3, figsize=(13, 4))
                ax[0].bar(ss.method, ss.mean_dense_top2_coverage, label="Top-2 margin")
                ax[0].plot(
                    ss.method,
                    ss.mean_speed_all,
                    color="C1",
                    marker="o",
                    label="Digital speed feasible",
                )
                ax[0].legend(fontsize=8)
                ax[0].set_ylabel("Rate")
                ax[0].set_ylim(0, 1.05)
                ax[1].bar(ss.method, ss.median_spread_over_2R)
                ax[1].axhline(1, linestyle="--", linewidth=1, color="C1")
                ax[1].set_ylabel("Found diameter / (2R)")
                ax[2].bar(ss.method, ss.median_R_top2)
                ax[2].set_ylabel("Median R (top-2 margin)")
                for z in ax:
                    z.tick_params(axis="x", labelrotation=50)
                    z.grid(alpha=0.2, axis="y")
                fig.suptitle(f"{mode} {interp} seed {seed}, {nobs} {regime} observations")
                fig.tight_layout()
                fig.savefig(a.out / f"{mode}_{interp}_seed{seed}_{regime}_n{nobs}.png", dpi=180)
                plt.close(fig)
        except ImportError:
            pass
    print(
        "[SUMMARY]",
        summary[
            [
                "model_mode",
                "interp",
                "seed",
                "regime",
                "nobs",
                "method",
                "n",
                "mean_speed_all",
                "mean_dense_top2_coverage",
                "mean_dense_all_margins_coverage",
                "median_spread_over_2R",
                "median_R_top2",
            ]
        ].to_string(index=False),
        flush=True,
    )


def run(a):
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        from ncde.data import load_synthetic

        data = load_synthetic(seed=2026, extra_cal=160)
    else:
        dataset = find_dataset(a.project, a.data)
        # Same data split as the pretrained models; seed-zero models use 20261105.
        data = load_data(dataset, seed=20261105, channels=3)
        print(
            "[DATA]",
            len(data.train),
            "train",
            len(data.val),
            "val",
            len(data.cal),
            "cal",
            len(data.test),
            "test",
            data.split_kind,
            flush=True,
        )
        print("[DATA NORMALIZATION]", data.norm_mean, data.norm_std, flush=True)
    dido = DidoGeometry(a.device, steps=a.dido_steps)
    rng = np.random.default_rng(20261215)
    ids = np.sort(rng.permutation(len(data.test))[: min(a.samples, len(data.test))])
    for mode in a.modes:
        for interp in a.interps:
            for seed in a.seeds:
                model, model_cfg = load_model(a, data, mode, interp, seed)
                cert = Certificate3D(model, a.device, dido_steps=a.dido_steps)
                # Share same dido numerical inverse across all runs / all methods.
                cert.dido = dido
                for regime in a.regimes:
                    for nobs in a.nobs:
                        label = f"{mode}_{interp}_seed{seed}_{regime}_n{nobs}"
                        out = a.out / label
                        single = out / "samples"
                        single.mkdir(parents=True, exist_ok=True)
                        config = dict(
                            data_hash=None if a.smoke else digest(dataset),
                            model=model_cfg,
                            regime=regime,
                            nobs=nobs,
                            methods=a.methods,
                            ids=list(map(int, ids)),
                            data_mean=data.norm_mean,
                            data_std=data.norm_std,
                            arc_steps=a.arc_steps,
                            random_pairs=a.random_pairs,
                            dido_steps=a.dido_steps,
                            cal_l_size=a.cal_l_size,
                            cal_output_size=a.cal_output_size,
                            calibrate_output=a.calibrate_output,
                            alpha_out=a.alpha_out,
                            skip_probes=a.skip_probes,
                            smoke=a.smoke,
                        )
                        cf = out / "config.json"
                        if a.force:
                            # New configuration means old per-sample rows must not contaminate the summary.
                            for oldcsv in single.glob("*.csv"):
                                oldcsv.unlink()
                        if cf.exists() and not a.force:
                            old_cfg = json.loads(cf.read_text())
                            if old_cfg != config:
                                old_no_ids = {k: v for k, v in old_cfg.items() if k != "ids"}
                                new_no_ids = {k: v for k, v in config.items() if k != "ids"}
                                if old_no_ids != new_no_ids or not set(
                                    old_cfg.get("ids", [])
                                ).issubset(set(config["ids"])):
                                    raise RuntimeError(
                                        f"Mismatch existing experiment config at {cf}: use a new --out or --force"
                                    )
                                print(
                                    "[EXPAND] extending sample count and preserving prior completed rows",
                                    label,
                                    flush=True,
                                )
                        cf.write_text(canonical_json(config))
                        calfile = out / "L_calibration.json"
                        ofile = out / "output_calibration.json"
                        if calfile.exists() and not a.force:
                            cal = json.loads(calfile.read_text())
                        else:
                            print("[FIT L]", label, flush=True)
                            cal = calibrate_L(a, data, nobs, regime, seed)
                            calfile.write_text(canonical_json(cal))
                        if a.calibrate_output:
                            if ofile.exists() and not a.force:
                                outq = json.loads(ofile.read_text())
                            else:
                                print("[FIT OUTPUT RESIDUAL]", label, flush=True)
                                outq = output_calibration(
                                    a, data, cal, nobs, regime, model, cert, dido, a.methods
                                )
                                ofile.write_text(canonical_json(outq))
                        else:
                            outq = {}
                        count = 0
                        for t_id in ids:
                            save = single / f"{t_id:06d}.csv"
                            if save.exists() and not a.force:
                                try:
                                    old = list(csv.DictReader(save.open()))
                                    if len(old) == len(a.methods):
                                        continue
                                except (ValueError, OSError):
                                    pass
                            full = data.test[int(t_id)]
                            idx = init_indices(
                                len(full), nobs, regime, seed=20261105 + int(t_id) * 173 + nobs * 41
                            )
                            core, anchor, rivals, coeff, topix = compute_core(
                                model, cert, full, idx, a.device
                            )
                            obs = full[idx]
                            reference = forward_logits(
                                model, ref_line(obs, max(3, a.arc_steps // 2)), a.device
                            )[0]
                            dense = forward_logits(model, full, a.device)[0]
                            base = dict(
                                core=(core, anchor, rivals, coeff, topix),
                                logits_ref=reference,
                                logits_dense=dense,
                                sample_id=int(t_id),
                                true_area=dense_signed_areas(full, idx),
                                true_label=int(data.y_test[t_id]),
                                regime=regime,
                                model_mode=mode,
                                interp=interp,
                                seed=seed,
                            )
                            rows = []
                            for method in a.methods:
                                row = probe_one(
                                    a,
                                    model,
                                    cert,
                                    dido,
                                    full,
                                    idx,
                                    base,
                                    cal,
                                    method,
                                    seed=2026 + int(t_id) * 2729 + nobs * 13,
                                )
                                if method in outq:
                                    adj = outq[method]
                                    R = np.array(json.loads(row["all_radii_json"]))
                                    errors = np.array(json.loads(row["all_dense_errors_json"]))
                                    row["output_calibrated_all_coverage"] = int(
                                        np.all(errors <= R + adj + 1e-5)
                                    )
                                    row["output_calibrated_top2_coverage"] = int(
                                        errors[topix] <= R[topix] + adj + 1e-5
                                    )
                                    row["output_calibration_q"] = float(adj)
                                else:
                                    row["output_calibrated_all_coverage"] = np.nan
                                    row["output_calibrated_top2_coverage"] = np.nan
                                    row["output_calibration_q"] = np.nan
                                rows.append(row)
                            temp = save.with_suffix(".tmp")
                            with temp.open("w", newline="") as f:
                                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                                writer.writeheader()
                                writer.writerows(rows)
                            os.replace(temp, save)
                            count += 1
                            if count % 10 == 0:
                                print(f"[CASE] {label}: {count} new / {len(ids)} total", flush=True)
                        print("[DONE]", label, "new_cases", count, flush=True)
                        build_summary(a)
    build_summary(a)


def main(argv=None):
    a = parse_args(argv)
    if a.summary_only:
        if not a.out.exists():
            raise FileNotFoundError("No outputs to summarize")
        build_summary(a)
        return
    if a.smoke:
        print("[WARNING] RANDOM-INITIALIZED MODEL; NOT RESEARCH RESULTS", flush=True)
    run(a)
