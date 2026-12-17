"""Acceleration and speed diagnostics on the same held-out trajectories."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from ncde.bounds.acceleration import M_NAMES, M_from, R_accel, calibrate_M, digital_accel
from ncde.bounds.coverage import (
    calculate_radii,
    calibrate_L,
    canonical_json,
    dense_signed_areas,
    find_dataset,
    load_model,
    ref_line,
    speed_limits,
)
from ncde.bounds.dido import DidoGeometry
from ncde.bounds.speed import L_NAMES, check_calibration_size, true_gap_slopes
from ncde.bounds.support import Certificate3D, Skeleton
from ncde.data import dense_slope, init_indices, load_data, load_synthetic
from ncde.paths import phi
from ncde.runtime import resolve_device, write_csv

PHI_D2_BOUND = 25.0


def parse(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        prog="python main.py diagnostics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-root", type=Path, default=None)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("outputs/diagnostics"))
    p.add_argument("--modes", default="mixed")
    p.add_argument("--interps", default="cubic")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nobs", default="9,17,33,65")
    p.add_argument("--regime", choices=["irregular", "uniform"], default="irregular")
    p.add_argument("--samples", type=int, default=40)
    p.add_argument("--microsteps", type=int, default=16)
    p.add_argument("--alphas", default="0.2,0.1,0.05,0.02")
    p.add_argument("--loop-alphas", default="0.18,0.10,0.06,0.035")
    p.add_argument("--loop-cases", type=int, default=12)
    p.add_argument(
        "--combine-all", action="store_true", help="Combine every selected L with every selected M"
    )
    p.add_argument("--M-methods", "--m-methods", default=",".join(M_NAMES))
    p.add_argument("--L-methods", "--l-methods", default="local_95,oracle_dense")
    p.add_argument("--dido-steps", type=int, default=15001)
    p.add_argument("--cal-size", type=int, default=100)
    p.add_argument("--eval-eps", type=float, default=0.1)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--precision", choices=["float64", "float32"], default="float64")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--refine-max-dx", type=float, default=0.08)
    p.add_argument("--skip-accel-probes", action="store_true")
    p.add_argument("--skip-loop", action="store_true")
    p.add_argument(
        "--synthetic", action="store_true", help="Synthetic smoke only, no research conclusions"
    )
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    a.project = a.project.resolve()
    a.out = a.out.resolve()
    a.checkpoint_root = (
        a.project / "runs" if a.checkpoint_root is None else a.checkpoint_root
    ).resolve()
    a.device = resolve_device(a.device)
    a.dtype = torch.float64 if a.precision == "float64" else torch.float32
    a.modes = a.modes.split(",")
    a.interps = a.interps.split(",")
    a.nobs = [int(i) for i in a.nobs.split(",")]
    a.alphas = [float(i) for i in a.alphas.split(",")]
    a.loop_alphas = [float(i) for i in a.loop_alphas.split(",")]
    a.M_methods = a.M_methods.split(",")
    a.L_methods = a.L_methods.split(",")
    if a.checkpoint and (a.synthetic or len(a.interps) * len(a.modes) != 1):
        p.error("Select one real model per checkpoint")
    if any(z not in M_NAMES for z in a.M_methods):
        raise ValueError("Bad M-method")
    if any(z not in L_NAMES for z in a.L_methods):
        raise ValueError("Bad L-method")
    if not a.alphas or not a.loop_alphas or min(a.alphas) <= 0 or min(a.loop_alphas) <= 0:
        raise ValueError("alphas must be positive")
    if min(a.nobs) < 3 or a.microsteps < 4 or a.samples < 1:
        raise ValueError("Invalid nobs, samples or microsteps")
    return a


def R_speed(observed, idx, n, coeff, L, dido, device):
    h = np.diff(idx) / (n - 1)
    return calculate_radii(dido, observed, h, L, coeff, device)[0]


def chosen_target(model, cert, full, idx, device, dtype):
    obs = np.asarray(full[idx], dtype=np.float64)
    cert.reset()
    inp = torch.tensor(obs, dtype=dtype, device=device, requires_grad=True)
    sk = Skeleton(torch.as_tensor(idx, device=device, dtype=torch.long), inp, n_dense=len(full))
    core = cert.core(sk)
    a, b = map(int, core.logits.topk(2).indices.tolist())
    c = (core.coeff[:, a] - core.coeff[:, b]).detach().cpu().numpy()
    return obs, core, a, b, c


def start_coefficients(model, obs, a, b, device, dtype, refine):
    """Correct loop-insertion coefficient at START of gap: lambda_start @ [Vj,Vk](z_start).

    Unlike the frozen legacy coefficient, this transports the bracket through the
    current gap as well. This is a DIAGNOSTIC, not a silent change to Max-R.
    """
    xx = torch.tensor(obs, device=device, dtype=dtype, requires_grad=True)
    with torch.enable_grad():
        states, logits = model.integrate(xx[None], return_states=True, max_dx=refine)
        y = logits[0, a] - logits[0, b]
        gr = torch.autograd.grad(y, tuple(states[:-1]), retain_graph=False, allow_unused=False)
        with torch.no_grad():
            coeff = torch.stack(
                [z[0] @ model.field.all_brackets(states[i][0].detach()).T for i, z in enumerate(gr)]
            )
    return coeff.detach().cpu().numpy()


def run_logits(model, path, device, dtype, max_dx=None):
    inp = torch.as_tensor(np.asarray(path), device=device, dtype=dtype)
    with torch.no_grad():
        return model.integrate(inp[None], max_dx=max_dx)[0].detach().cpu().numpy()


def margin(logits, a, b):
    return float(logits[a] - logits[b])


def build_bump(obs, gap, q, u, alpha, ref_kind):
    """± perturb only one gap; all observed knots fixed."""
    n = len(obs)
    ti = np.arange(q, dtype=float) / q
    T = np.arange(n)
    if ref_kind == "linear":
        base = ref_line(obs, q).astype(float)
    elif ref_kind == "cubic":
        cs = CubicSpline(T, obs, axis=0, bc_type="natural")
        ts = np.concatenate([np.arange(j, j + 1, 1 / q) for j in range(n - 1)] + [[n - 1]])
        base = cs(ts)
    else:
        raise ValueError(ref_kind)
    d = np.zeros_like(base)
    d[gap * q : (gap + 1) * q] = alpha * phi(ti)[:, None] * u[None, :]
    return base + d, base - d, base


def direction_for_gap(c, d):
    w = np.array([c[2], -c[1], c[0]], float)
    u = np.cross(d, w)
    n = np.linalg.norm(u)
    if n < 1e-12:
        return None
    return u / n


def bump_check(model, obs, idx, c, c_start, a, b, gap, amps, q, device, dtype, refine):
    """Symmetric +/- around LINEAR reference. Reference c_old is same as in original certificate."""
    d = obs[gap + 1] - obs[gap]
    u = direction_for_gap(c[gap], d)
    if u is None:
        return []
    wedge = np.array(
        [u[0] * d[1] - u[1] * d[0], u[0] * d[2] - u[2] * d[0], u[1] * d[2] - u[2] * d[1]]
    )
    s = np.arange(q) / q
    integral_phi = float(np.sum((phi(s) + phi((np.arange(q) + 1) / q)) / 2) / q)
    rows = []
    for alpha in amps:
        plus, minus, base = build_bump(obs, gap, q, u, alpha, "linear")
        mp = margin(run_logits(model, plus, device, dtype, refine), a, b)
        mm = margin(run_logits(model, minus, device, dtype, refine), a, b)
        predicted = 2 * alpha * integral_phi * np.dot(c[gap], wedge)
        predicted_start = 2 * alpha * integral_phi * np.dot(c_start[gap], wedge)
        actual = mp - mm
        rows.append(
            dict(
                alpha=alpha,
                predicted_delta=predicted,
                predicted_start_delta=predicted_start,
                actual_delta=actual,
                signed_ratio=float(actual / predicted) if abs(predicted) > 1e-9 else np.nan,
                absolute_error=abs(actual - predicted),
                normalized_abs_error=abs(actual - predicted) / max(abs(predicted), 1e-8),
                normalized_start_abs_error=abs(actual - predicted_start)
                / max(abs(predicted_start), 1e-8),
                estimated_directional_derivative=actual / (2 * alpha),
                predicted_directional_derivative=integral_phi * np.dot(c[gap], wedge),
                gap=gap,
                interp="linear",
            )
        )
    return rows


def loop_added_path(obs, gap, j, k, alpha, sgn):
    """Insert a closed control loop at START of chosen observed gap, then traverse chord."""
    p = obs[gap].copy()
    ej = np.eye(3)[j]
    ek = np.eye(3)[k]
    if sgn == 1:
        additions = [p + alpha * ej, p + alpha * (ej + ek), p + alpha * ek, p]
    else:
        additions = [p + alpha * ek, p + alpha * (ej + ek), p + alpha * ej, p]
    return np.concatenate([obs[: gap + 1], np.asarray(additions), obs[gap + 1 :]], axis=0)


def check_loop(model, obs, cert, c, a, b, gap, pair, amps, device, dtype, refine):
    i, j = pair
    cc_index = {(0, 1): 0, (0, 2): 1, (1, 2): 2}[(i, j)]
    c_old = float(c[gap, cc_index])
    torchobs = torch.tensor(obs, device=device, dtype=dtype, requires_grad=True)
    with torch.enable_grad():
        states, logits = model.integrate(torchobs[None], return_states=True, max_dx=refine)
        y = logits[0, a] - logits[0, b]
        lam_start = torch.autograd.grad(y, states[gap], retain_graph=True)[0][0]
        lam_end = torch.autograd.grad(y, states[gap + 1], retain_graph=False)[0][0]
        with torch.no_grad():
            v0 = model.field.all_brackets(states[gap][0].detach())[cc_index]
            v1 = model.field.all_brackets(states[gap + 1][0].detach())[cc_index]
            c_start = float(torch.dot(lam_start, v0).item())
            c_end = float(torch.dot(lam_end, v0).item())
            c_end_match = float(torch.dot(lam_end, v1).item())
    out = []
    for alpha in amps:
        p = loop_added_path(obs, gap, i, j, alpha, 1)
        m = loop_added_path(obs, gap, i, j, alpha, -1)
        true = (
            margin(run_logits(model, p, device, dtype, refine), a, b)
            - margin(run_logits(model, m, device, dtype, refine), a, b)
        ) / (2 * alpha * alpha)
        out.append(
            dict(
                gap=gap,
                j=i,
                k=j,
                alpha=alpha,
                finite_diff_area_coefficient=true,
                old_end_adjoint_bracket_start=c_old,
                end_adjoint_refined_solver_bracket_start=c_end,
                start_adjoint_bracket_start=c_start,
                end_adjoint_bracket_end=c_end_match,
                abs_err_start=abs(true - c_start),
                abs_err_old=abs(true - c_old),
            )
        )
    return out


def spline_sample(obs, idx, n, q):
    t = idx / (n - 1)
    cs = CubicSpline(t, obs, axis=0, bc_type="natural")
    T = np.r_[
        np.concatenate([t[i] + np.diff(t)[i] * np.arange(q) / q for i in range(len(t) - 1)]), t[-1]
    ]
    vals = cs(T)
    h = np.diff(t)
    accel0 = cs(t[:-1], 2)
    accel1 = cs(t[1:], 2)
    maxa = np.maximum(np.linalg.norm(accel0, axis=-1), np.linalg.norm(accel1, axis=-1))
    return vals, cs, h, maxa


def accel_bump_check(model, obs, idx, n, c, a, b, gap, M, eps, q, device, dtype, refine):
    base, cs, h, amax = spline_sample(obs, idx, n, q)
    hgap = h[gap]
    slack = M - amax[gap]
    globally_admissible = bool(np.all(amax <= M * (1 + 1e-10)))
    cap = max(0.0, slack) * hgap * hgap / PHI_D2_BOUND
    alpha = min(eps, cap)
    if not globally_admissible or alpha <= 1e-10:
        return dict(
            spline_M_ref_max=float(np.max(amax)),
            spline_M_feasible=int(globally_admissible),
            alpha_allowable=float(alpha),
            accel_bump_valid=0,
            actual_margin_delta=np.nan,
            leading_area_delta=np.nan,
            area_response_ratio=np.nan,
        )
    d = obs[gap + 1] - obs[gap]
    u = direction_for_gap(c[gap], d)
    if u is None:
        return dict(
            spline_M_ref_max=float(np.max(amax)),
            spline_M_feasible=1,
            alpha_allowable=0.0,
            accel_bump_valid=0,
            actual_margin_delta=np.nan,
            leading_area_delta=np.nan,
            area_response_ratio=np.nan,
        )
    s = np.arange(q) / q
    offset = np.zeros_like(base)
    offset[gap * q : (gap + 1) * q] = alpha * phi(s)[:, None] * u[None]
    plus = base + offset
    minus = base - offset
    assert np.allclose(plus[::q], obs, atol=1e-8)
    # This bound holds for every point continuously, not just discretization nodes.
    assert amax[gap] + alpha * PHI_D2_BOUND / hgap**2 <= M + 1e-6
    mplus = margin(run_logits(model, plus, device, dtype, refine), a, b)
    mminus = margin(run_logits(model, minus, device, dtype, refine), a, b)
    # exact piecewise-linear signed-area difference of the numerically sampled cubic paths
    step_indices = np.arange(0, len(base), q)
    Aplus = dense_signed_areas(plus, step_indices)
    Aminus = dense_signed_areas(minus, step_indices)
    pred = float(np.sum(c * (Aplus - Aminus)))
    actual = mplus - mminus
    return dict(
        spline_M_ref_max=float(np.max(amax)),
        spline_M_feasible=1,
        alpha_allowable=float(alpha),
        accel_bump_valid=1,
        actual_margin_delta=float(actual),
        leading_area_delta=pred,
        area_response_ratio=actual / pred if abs(pred) > 1e-9 else np.nan,
    )


def make_summary(out):
    import pandas as pd

    cases = sorted(out.glob("*/samples/*.csv"))
    if not cases:
        print("[SUMMARY] no completed sample files", flush=True)
        return
    per = pd.concat([pd.read_csv(x) for x in cases], ignore_index=True)
    per.to_csv(out / "all_per_sample.csv", index=False)
    group = ["mode", "interp", "seed", "nobs", "regime", "method"]

    def agg(gr):
        def avg(col):
            return float(
                pd.to_numeric(gr[col], errors="coerce").replace([np.inf, -np.inf], np.nan).mean()
            )

        return pd.Series(
            dict(
                n=len(gr),
                mean_R=avg("R"),
                median_R=float(gr.R.median()),
                median_M=float(gr.M.dropna().median())
                if "M" in gr and gr.M.notna().any()
                else np.nan,
                accel_dense_covered=avg("accel_dense_feasible"),
                speed_dense_covered=avg("speed_dense_feasible"),
                dense_coverage=avg("dense_coverage"),
                leading_coverage=avg("leading_coverage"),
                coverage_given_discrete_M=(
                    float(gr.loc[gr.accel_dense_feasible == 1, "dense_coverage"].mean())
                    if (gr.accel_dense_feasible == 1).any()
                    else np.nan
                ),
                coverage_given_discrete_L=(
                    float(gr.loc[gr.speed_dense_feasible == 1, "dense_coverage"].mean())
                    if (gr.speed_dense_feasible == 1).any()
                    else np.nan
                ),
                mean_abs_dense_error=avg("abs_dense_error"),
                mean_abs_remainder=avg("abs_remainder"),
                mean_ratio_error_over_R=avg("dense_error_over_R"),
                mean_R_start=avg("R_start"),
                mean_start_coeff_vs_old_rel=avg("start_coeff_vs_old_rel"),
                dense_coverage_start=avg("dense_coverage_start"),
                mean_ratio_error_over_R_start=avg("dense_error_over_R_start"),
                mean_ref_mesh_delta=avg("ref_mesh_delta"),
                mean_ref_solver_delta=avg("ref_solver_delta"),
                mean_dense_solver_delta=avg("dense_solver_delta"),
                median_ratio_error_over_R=float(
                    pd.to_numeric(gr.dense_error_over_R, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .median()
                ),
                mean_2R=2 * avg("R"),
            )
        )

    g = per.groupby(group).apply(agg, include_groups=False).reset_index()
    g.to_csv(out / "certificate_summary.csv", index=False)
    for kind in ("bumps", "loops", "accel_bumps"):
        files = sorted(out.glob(f"*/{kind}/*.csv"))
        if files:
            df = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
            df.to_csv(out / f"{kind}_all.csv", index=False)
            if kind == "bumps":
                z = (
                    df.groupby(["mode", "interp", "nobs", "alpha"])
                    .agg(
                        n=("actual_delta", "size"),
                        median_relative_err=("normalized_abs_error", "median"),
                        median_signed_ratio=("signed_ratio", "median"),
                    )
                    .reset_index()
                )
            elif kind == "loops":
                z = (
                    df.groupby(["mode", "interp", "nobs", "alpha"])
                    .agg(
                        n=("finite_diff_area_coefficient", "size"),
                        median_abs_err_start=("abs_err_start", "median"),
                        median_abs_err_old=("abs_err_old", "median"),
                    )
                    .reset_index()
                )
            else:
                z = (
                    df.groupby(["mode", "interp", "nobs", "method"])
                    .agg(
                        n=("accel_bump_valid", "size"),
                        feasible_fraction=("accel_bump_valid", "mean"),
                        median_actual_to_pred=("area_response_ratio", "median"),
                        median_allowed_alpha=("alpha_allowable", "median"),
                    )
                    .reset_index()
                )
            z.to_csv(out / f"{kind}_summary.csv", index=False)
    # Per-method real-data error spread, not worst-case identified-set radius.
    metric = []
    for key, gr in per.groupby(group):
        e = (gr.dense_margin - gr.linear_margin).to_numpy(float)
        width = 2 * gr.R.to_numpy(float).mean()
        sigma = float(np.std(e, ddof=1)) if len(e) > 1 else float("nan")
        span90 = float(np.quantile(e, 0.95) - np.quantile(e, 0.05)) if len(e) > 1 else float("nan")
        metric.append(
            dict(
                zip(group, key),
                real_data_tightness_std=sigma / width if width > 0 else np.nan,
                real_data_tightness_p90=span90 / width if width > 0 else np.nan,
                empirical_margin_std=sigma,
                mean_interval_width=width,
            )
        )
    pd.DataFrame(metric).to_csv(out / "real_data_tightness.csv", index=False)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for (mode, interp), subset in g.groupby(["mode", "interp"]):
            fig, ax = plt.subplots(figsize=(7, 4.2))
            for method, dd in subset.groupby("method"):
                dd = dd.sort_values("nobs")
                ax.plot(dd.nobs, dd.mean_R, marker="o", label=method)
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set_xlabel("Number of observations")
            ax.set_ylabel("Mean leading radius (log-like scale)")
            ax.set_title(f"{mode} {interp}: acceleration vs speed geometry")
            ax.legend(fontsize=7, ncol=2)
            ax.grid(alpha=0.22)
            fig.tight_layout()
            fig.savefig(out / f"R_vs_observations_{mode}_{interp}.png", dpi=180)
            plt.close(fig)
        pp = out / "bumps_summary.csv"
        if pp.exists():
            bb = pd.read_csv(pp)
            for (mode, interp), subset in bb.groupby(["mode", "interp"]):
                fig, ax = plt.subplots(figsize=(6, 4))
                for nobs, dd in subset.groupby("nobs"):
                    dd = dd.sort_values("alpha")
                    ax.plot(dd.alpha, dd.median_signed_ratio, marker="o", label=f"{nobs} obs")
                ax.axhline(1, ls="--", linewidth=1)
                ax.set_xscale("log")
                ax.set_xlabel("Bump amplitude")
                ax.set_ylabel("Actual symmetric margin difference / leading prediction")
                ax.legend()
                ax.grid(alpha=0.22)
                fig.tight_layout()
                fig.savefig(out / f"bump_ratio_vs_amplitude_{mode}_{interp}.png", dpi=180)
                plt.close(fig)
    except ImportError:
        pass
    print("[RESULT] saved", out / "certificate_summary.csv", flush=True)
    print(
        g[
            [
                "mode",
                "interp",
                "nobs",
                "method",
                "n",
                "mean_R",
                "accel_dense_covered",
                "dense_coverage",
                "mean_ratio_error_over_R",
            ]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    data = (
        load_synthetic(seed=2026, channels=3, extra_cal=160)
        if a.synthetic
        else load_data(find_dataset(a.project, a.data), seed=20261105, channels=3)
    )

    # run old verified checkpoint loader, no training or silent architecture conversion
    from types import SimpleNamespace

    loading = SimpleNamespace(
        checkpoint_root=a.checkpoint_root,
        checkpoint=a.checkpoint,
        smoke=a.synthetic,
        device=a.device,
    )
    selected_ids = np.sort(
        np.random.default_rng(20261216).permutation(len(data.test))[
            : min(a.samples, len(data.test))
        ]
    )
    for mode in a.modes:
        for interp in a.interps:
            model, spec = load_model(loading, data, mode, interp, a.seed)
            model = model.to(dtype=a.dtype).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            model_digest = spec.get("sha256", "synthetic")
            dido = DidoGeometry(a.device, steps=a.dido_steps)
            cert = Certificate3D(model, a.device, dido_steps=a.dido_steps)
            for nobs in a.nobs:
                label = f"{mode}_{interp}_seed{a.seed}_n{nobs}_{a.regime}"
                out = a.out / label
                out.mkdir(parents=True, exist_ok=True)
                config = dict(
                    combine_all=a.combine_all,
                    cal_size=a.cal_size,
                    dido_steps=a.dido_steps,
                    loop_cases=a.loop_cases,
                    norm_mean=data.norm_mean,
                    norm_std=data.norm_std,
                    mode=mode,
                    interp=interp,
                    seed=a.seed,
                    regime=a.regime,
                    nobs=nobs,
                    microsteps=a.microsteps,
                    alphas=a.alphas,
                    loop_alphas=a.loop_alphas,
                    M_methods=a.M_methods,
                    L_methods=a.L_methods,
                    precision=a.precision,
                    model_digest=model_digest,
                    selected_ids=list(map(int, selected_ids)),
                    eval_eps=a.eval_eps,
                    refine_max_dx=a.refine_max_dx,
                    skip_loop=a.skip_loop,
                    skip_accel_probes=a.skip_accel_probes,
                )
                cfgpath = out / "config.json"
                if a.force:
                    for subdir in ("samples", "bumps", "loops", "accel_bumps"):
                        for oldfile in (out / subdir).glob("*.csv"):
                            oldfile.unlink()
                if cfgpath.exists() and not a.force and json.loads(cfgpath.read_text()) != config:
                    oldcfg = json.loads(cfgpath.read_text())
                    same = {k: v for k, v in oldcfg.items() if k != "selected_ids"} == {
                        k: v for k, v in config.items() if k != "selected_ids"
                    }
                    if not same or not set(oldcfg.get("selected_ids", [])).issubset(
                        set(config["selected_ids"])
                    ):
                        raise RuntimeError(
                            f"Config mismatch: {cfgpath}; use a fresh --out directory or --force"
                        )
                cfgpath.write_text(canonical_json(config))
                check_calibration_size(a.M_methods, min(len(data.cal), a.cal_size))
                mcal = calibrate_M(data, nobs, a.regime, a.seed, a.cal_size)
                (out / "M_calibration.json").write_text(canonical_json(mcal))
                # Reuse original L-calibration only if requested. Oracle L needs none.
                lcal = (
                    calibrate_L_loading(a, data, nobs)
                    if any(v not in ("global_train", "oracle_dense", "secant") for v in a.L_methods)
                    else {"global_train": 1.15 * max(dense_slope(x) for x in data.train)}
                )
                (out / "L_calibration.json").write_text(canonical_json(lcal))
                count = 0
                for sid in selected_ids:
                    sample_file = out / "samples" / f"{sid:06d}.csv"
                    if sample_file.exists() and not a.force:
                        probes_ok = (
                            a.skip_accel_probes or (out / "accel_bumps" / f"{sid:06d}.csv").exists()
                        )
                        loop_ok = (
                            a.skip_loop
                            or int(np.flatnonzero(selected_ids == sid)[0]) >= a.loop_cases
                            or (out / "loops" / f"{sid:06d}.csv").exists()
                        )
                        bumps_ok = (out / "bumps" / f"{sid:06d}.csv").exists()
                        if probes_ok and loop_ok and bumps_ok:
                            continue
                    full = data.test[int(sid)]
                    n = len(full)
                    idx = init_indices(
                        n, min(nobs, n), a.regime, 20261105 + 7717 + int(sid) * 911 + min(nobs, n)
                    )
                    obs, core, anchor, rival, c = chosen_target(
                        model, cert, full, idx, a.device, a.dtype
                    )
                    c_start = start_coefficients(
                        model, obs, anchor, rival, a.device, a.dtype, a.refine_max_dx
                    )
                    # Original convention pairs a start bracket with the end adjoint.
                    coeff = (
                        (core.coeff[:, anchor, None, :] - core.coeff[:, [rival], :])
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    coeff_start = c_start[:, None, :]
                    coeff[:, 0, :]
                    q = a.microsteps
                    lin = ref_line(obs, q)
                    margin_lin = margin(
                        run_logits(model, lin, a.device, a.dtype, a.refine_max_dx), anchor, rival
                    )
                    margin_lin_coarse = margin(
                        run_logits(model, lin, a.device, a.dtype, None), anchor, rival
                    )
                    margin_lin_doublegrid = margin(
                        run_logits(model, ref_line(obs, 2 * q), a.device, a.dtype, a.refine_max_dx),
                        anchor,
                        rival,
                    )
                    core_margin = margin(core.logits.detach().cpu().numpy(), anchor, rival)
                    m_dense = margin(
                        run_logits(model, full, a.device, a.dtype, a.refine_max_dx), anchor, rival
                    )
                    m_dense_coarse = margin(
                        run_logits(model, full, a.device, a.dtype, None), anchor, rival
                    )
                    err = m_dense - margin_lin
                    trueA = dense_signed_areas(full, idx)
                    area_leading = float(np.sum(c * trueA))
                    area_leading_start = float(np.sum(c_start * trueA))
                    remainder = err - area_leading
                    h = np.diff(idx) / (n - 1)
                    maxdense = digital_accel(full)
                    Ls = {}
                    for lm in a.L_methods:
                        L, sec, _ = speed_limits(lm, obs, idx, full, lcal)
                        Ls[lm] = L
                    rowlist = []

                    def record(name, R, R_start, M=np.nan, accel_ok=np.nan, speed_ok=np.nan):
                        rowlist.append(
                            dict(
                                mode=mode,
                                interp=interp,
                                seed=a.seed,
                                nobs=len(idx),
                                regime=a.regime,
                                sample=int(sid),
                                method=name,
                                M=M,
                                dense_discrete_M=maxdense,
                                accel_dense_feasible=accel_ok,
                                speed_dense_feasible=speed_ok,
                                R=float(R),
                                R_start=float(R_start),
                                dense_coverage=int(abs(err) <= R + 1e-7 * (1 + abs(err))),
                                leading_coverage=int(
                                    abs(area_leading) <= R + 1e-7 * (1 + abs(area_leading))
                                ),
                                abs_dense_error=abs(err),
                                abs_remainder=abs(remainder),
                                dense_error_over_R=abs(err) / R if R > 1e-10 else np.nan,
                                linear_margin=margin_lin,
                                dense_margin=m_dense,
                                core_linear_margin=core_margin,
                                core_vs_dense_reference=abs(core_margin - margin_lin),
                                ref_solver_delta=abs(margin_lin_coarse - margin_lin),
                                ref_mesh_delta=abs(margin_lin_doublegrid - margin_lin),
                                dense_solver_delta=abs(m_dense_coarse - m_dense),
                                start_coeff_vs_old_rel=float(
                                    np.linalg.norm(c_start - c) / max(np.linalg.norm(c), 1e-9)
                                ),
                                leading_start_signed=area_leading_start,
                                leading_signed=area_leading,
                                remainder_signed=remainder,
                                dense_coverage_start=int(
                                    abs(err) <= R_start + 1e-7 * (1 + abs(err))
                                ),
                                dense_error_over_R_start=abs(err) / R_start
                                if R_start > 1e-10
                                else np.nan,
                                digital_accel_only=1,
                                cert_is_leading_only=1,
                            )
                        )

                    for name in a.M_methods:
                        M = M_from(name, full, idx, mcal)
                        R = R_accel(obs, idx, n, coeff, M)[0][0]
                        R_start = R_accel(obs, idx, n, coeff_start, M)[0][0]
                        valid = bool(maxdense <= M * (1 + 1e-9))
                        record(name, R, R_start, M, int(valid))
                    for lm in a.L_methods:
                        L = Ls[lm]
                        R = R_speed(obs, idx, n, coeff, L, dido, a.device)[0]
                        R_start = R_speed(obs, idx, n, coeff_start, L, dido, a.device)[0]

                        digital_feasible = bool(
                            np.all(true_gap_slopes(full, idx) <= L * (1 + 1e-8))
                        )
                        record("speed_" + lm, R, R_start, speed_ok=int(digital_feasible))
                    # Choose a LOCAL gap where bracket predicts nonzero effect.
                    magn = []
                    for gi, d in enumerate(np.diff(obs, axis=0)):
                        direction_for_gap(c[gi], d)
                        w = np.array([c[gi, 2], -c[gi, 1], c[gi, 0]])
                        magn.append(float(np.linalg.norm(np.cross(d, w))) * (h[gi] ** 2))
                    gap = int(np.argmax(magn))
                    bump = bump_check(
                        model,
                        obs,
                        idx,
                        c,
                        c_start,
                        anchor,
                        rival,
                        gap,
                        a.alphas,
                        q,
                        a.device,
                        a.dtype,
                        a.refine_max_dx,
                    )
                    for row in bump:
                        row.update(
                            mode=mode, interp=interp, seed=a.seed, nobs=len(idx), sample=int(sid)
                        )
                    write_csv(out / "bumps" / f"{sid:06d}.csv", bump)
                    if (
                        not a.skip_loop
                        and int(np.flatnonzero(selected_ids == sid)[0]) < a.loop_cases
                    ):
                        pair = (0, 1)
                        kk = int(np.argmax(np.abs(c[gap])))
                        pair = ((0, 1), (0, 2), (1, 2))[kk]
                        loops = check_loop(
                            model,
                            obs,
                            cert,
                            c,
                            anchor,
                            rival,
                            gap,
                            pair,
                            a.loop_alphas,
                            a.device,
                            a.dtype,
                            a.refine_max_dx,
                        )
                        for row in loops:
                            row.update(
                                mode=mode,
                                interp=interp,
                                seed=a.seed,
                                nobs=len(idx),
                                sample=int(sid),
                            )
                        write_csv(out / "loops" / f"{sid:06d}.csv", loops)
                    if not a.skip_accel_probes:
                        probes = []
                        for name in a.M_methods:
                            M = M_from(name, full, idx, mcal)
                            z = accel_bump_check(
                                model,
                                obs,
                                idx,
                                n,
                                c,
                                anchor,
                                rival,
                                gap,
                                M,
                                a.eval_eps,
                                q,
                                a.device,
                                a.dtype,
                                a.refine_max_dx,
                            )
                            z.update(
                                mode=mode,
                                interp=interp,
                                seed=a.seed,
                                nobs=len(idx),
                                sample=int(sid),
                                method=name,
                                gap=gap,
                                M=M,
                            )
                            probes.append(z)
                        write_csv(out / "accel_bumps" / f"{sid:06d}.csv", probes)
                    # Intersect the two upper bounds separately on each gap.
                    combos = {
                        ("accel_cal95", "local_95"): "combined_cal95",
                        ("oracle_dense", "oracle_dense"): "combined_oracle",
                    }
                    for mx, lm in itertools.product(a.M_methods, a.L_methods):
                        if not a.combine_all and (mx, lm) not in combos:
                            continue
                        label_combo = combos.get((mx, lm), f"combined_{mx}_{lm}")
                        M = M_from(mx, full, idx, mcal)
                        L = Ls[lm]
                        _, areaM = R_accel(obs, idx, n, coeff, M)
                        _, areaMs = R_accel(obs, idx, n, coeff_start, M)
                        _, areaL = calculate_radii(dido, obs, h, L, coeff, a.device)
                        _, areaLs = calculate_radii(dido, obs, h, L, coeff_start, a.device)
                        R = float(np.minimum(areaM, areaL).sum())
                        R_start = float(np.minimum(areaMs, areaLs).sum())
                        validM = bool(maxdense <= M * (1 + 1e-9))
                        validL = bool(np.all(true_gap_slopes(full, idx) <= L * (1 + 1e-8)))
                        record(label_combo, R, R_start, M, int(validM), int(validL))
                    write_csv(sample_file, rowlist)
                    count += 1
                    if count % 10 == 0:
                        print(f"[CASE] {label} new {count} / {len(selected_ids)}", flush=True)
                print("[DONE]", label, "new_cases", count, flush=True)
                make_summary(a.out)
    make_summary(a.out)


def calibrate_L_loading(a, data, nobs):
    # Reuse the PREVIOUS experiment's train/cal method exactly.
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        device=a.device, cal_l_size=a.cal_size, cal_output_size=0, methods=a.L_methods
    )
    return calibrate_L(cfg, data, nobs, a.regime, a.seed)


def main(argv=None):
    a = parse(argv)
    if a.synthetic:
        print("[SMOKE] Synthetic model/data, not real evidence", flush=True)
    run(a)
