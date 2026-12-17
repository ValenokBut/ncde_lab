"""Compare spread of signed dense-minus-linear margins across held-out records
with mean interval width. This does not estimate a conditional diameter.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ["model_mode", "interp", "seed", "regime", "nobs", "method"]
KEY = GROUP + ["sample_id"]
INPUT_FIELDS = set(KEY) | {
    "R_top2",
    "reference_margin_top2",
    "dense_margin_top2",
    "speed_all",
    "output_calibration_q",
}
TINY = 1e-6


def load_records(directory: Path) -> pd.DataFrame:
    paths = sorted(directory.glob("*/samples/*.csv"))
    if paths:
        pieces = []
        for path in paths:
            try:
                tab = pd.read_csv(path)
                if len(tab):
                    pieces.append(tab)
            except (OSError, pd.errors.EmptyDataError, ValueError) as ex:
                print(f"[SKIP unreadable] {path}: {ex}", file=sys.stderr)
        if not pieces:
            raise ValueError("Sample CSVs found, but all were empty/unreadable")
        tab = pd.concat(pieces, ignore_index=True)
    else:
        old = directory / "all_per_sample.csv"
        if not old.exists():
            raise FileNotFoundError(f"No */samples/*.csv or all_per_sample.csv in {directory}")
        tab = pd.read_csv(old)
    missing = INPUT_FIELDS.difference(tab.columns).difference({"output_calibration_q"})
    if missing:
        raise ValueError(f"Missing expected original fields: {sorted(missing)}")
    tab = tab.drop_duplicates(KEY, keep="last").sort_values(KEY).reset_index(drop=True)
    for key in (
        "R_top2",
        "reference_margin_top2",
        "dense_margin_top2",
        "speed_all",
        "output_calibration_q",
    ):
        if key in tab:
            tab[key] = pd.to_numeric(tab[key], errors="coerce")
    tab["real_dense_signed_error"] = tab["dense_margin_top2"] - tab["reference_margin_top2"]
    tab["real_dense_abs_error"] = tab["real_dense_signed_error"].abs()
    r = tab["R_top2"].to_numpy(float)
    e = tab["real_dense_abs_error"].to_numpy(float)
    tab["real_dense_abs_error_over_R"] = np.divide(
        e, r, out=np.full_like(e, np.nan), where=r > TINY
    )
    tab.loc[tab.method == "secant", "real_dense_abs_error_over_R"] = np.nan
    tol = 1e-5 * (
        1
        + np.abs(tab["dense_margin_top2"].to_numpy(float))
        + np.abs(tab["reference_margin_top2"].to_numpy(float))
    )
    tab["real_dense_covered"] = (e <= r + tol).astype(int)
    if "dense_top2_coverage" in tab:
        verified = pd.to_numeric(tab["dense_top2_coverage"], errors="coerce")
        if bool(verified.notna().all()) and not np.array_equal(
            tab["real_dense_covered"].to_numpy(int), verified.to_numpy(int)
        ):
            raise AssertionError("Real dense coverage disagrees with existing coverage outputs")
    if "output_calibration_q" in tab:
        q = np.maximum(0.0, tab["output_calibration_q"].to_numpy(float))
        rr = r + np.nan_to_num(q, nan=0.0)
        tab["real_dense_covered_output_calibrated"] = (e <= rr + tol).astype(int)
        if "output_calibrated_top2_coverage" in tab:
            verified = pd.to_numeric(tab["output_calibrated_top2_coverage"], errors="coerce")
            available = verified.notna()
            if bool(available.any()) and not np.array_equal(
                tab.loc[available, "real_dense_covered_output_calibrated"].to_numpy(int),
                verified.loc[available].to_numpy(int),
            ):
                raise AssertionError(
                    "Output calibrated coverage disagrees with original stored CSV"
                )
    return tab


def sample_statistics(t: pd.DataFrame) -> dict:
    """One group of independent test records; not pooling different NCDEs."""
    vals = t[["real_dense_signed_error", "R_top2"]].dropna()
    vals = vals[np.isfinite(vals.real_dense_signed_error) & np.isfinite(vals.R_top2)]
    e = vals.real_dense_signed_error.to_numpy(float)
    r = vals.R_top2.to_numpy(float)
    n = len(vals)
    if not n:
        return dict(n=0)
    d = 2.0 * r
    w = float(d.mean())
    sigma = float(np.std(e, ddof=1)) if n >= 2 else float("nan")
    rmse = float(np.sqrt(np.mean(e**2)))
    q05, q95 = np.quantile(e, [0.05, 0.95])
    err_ratio = np.divide(np.abs(e), r, out=np.full_like(e, np.nan), where=r > TINY)
    valid = err_ratio[np.isfinite(err_ratio)]
    med_ratio = float(np.median(valid)) if len(valid) else float("nan")
    p90_ratio = float(np.quantile(valid, 0.9)) if len(valid) else float("nan")
    res = dict(
        n=n,
        mean_signed_error=float(e.mean()),
        std_real_dense_error=sigma,
        rmse_real_dense_error=rmse,
        mean_abs_real_dense_error=float(np.mean(np.abs(e))),
        real_dense_residual_q05=float(q05),
        real_dense_residual_q95=float(q95),
        real_dense_width_q90=float(q95 - q05),
        mean_dido_radius=float(r.mean()),
        mean_dido_width=w,
        median_dido_width=float(np.median(d)),
        real_tightness_std_over_cert_width=float(sigma / w) if w > TINY else float("nan"),
        # Spread of central 90% of real residual distribution / average certificate WIDTH.
        real_tightness_q90_width_over_cert_width=float((q95 - q05) / w)
        if w > TINY
        else float("nan"),
        # Typical per-example absolute error / its OWN certificate radius.
        real_tightness_median_abs_error_over_R=med_ratio,
        real_tightness_p90_abs_error_over_R=p90_ratio,
        # A relative metric without dropping all tiny-R examples.
        real_tightness_mean_abs_error_over_mean_R=float(np.mean(np.abs(e)) / r.mean())
        if r.mean() > TINY
        else float("nan"),
        real_dense_coverage=float(t["real_dense_covered"].mean())
        if "real_dense_covered" in t
        else float(np.mean(np.abs(e) <= r)),
        degenerate_R_fraction=float(np.mean(r <= TINY)),
    )
    return res


def bootstrap_std_width(e, r, nboot, seed):
    e = np.asarray(e, float)
    r = np.asarray(r, float)
    n = len(e)
    if n < 3 or np.mean(2 * r) <= TINY or nboot == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(math.ceil(nboot / 256)):
        draws = min(256, nboot - len(reps))
        if draws <= 0:
            break
        ix = rng.integers(0, n, size=(draws, n))
        err = e[ix]
        rr = r[ix]
        v = np.std(err, axis=1, ddof=1)
        ww = 2 * rr.mean(axis=1)
        reps.extend(np.divide(v, ww, out=np.full_like(v, np.nan), where=ww > TINY).tolist())
    good = np.asarray(reps, float)
    good = good[np.isfinite(good)]
    return (
        list(np.quantile(good, [0.025, 0.975])) if len(good) >= 30 else [float("nan"), float("nan")]
    )


def add_bootstrap_to_row(row, g, nboot, seed):
    src = g[["real_dense_signed_error", "R_top2"]].dropna().to_numpy(float)
    src = src[np.isfinite(src).all(axis=1)]
    lo, hi = (
        bootstrap_std_width(src[:, 0], src[:, 1], nboot, seed) if len(src) else (np.nan, np.nan)
    )
    row["real_tightness_std_ci95_low"] = lo
    row["real_tightness_std_ci95_high"] = hi


def draw_figures(data, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for k, g in data.groupby(GROUP[:-1]):
        vals = g.sort_values("method")
        names = vals.method.tolist()
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].bar(names, vals.real_tightness_std_over_cert_width)
        axes[0].set_ylabel("Std(real signed residuals) / mean cert WIDTH")
        axes[1].bar(names, vals.real_tightness_median_abs_error_over_R)
        axes[1].set_ylabel("Median |real error| / per-record R")
        axes[2].bar(names, vals.real_dense_coverage)
        axes[2].set_ylabel("Real dense path coverage")
        axes[2].set_ylim(0, 1.05)
        for ax in axes:
            ax.tick_params(axis="x", labelrotation=50)
            ax.grid(alpha=0.22, axis="y")
        fig.suptitle(f"Data-based tightness: {k}")
        fig.tight_layout()
        fig.savefig(out / ("real_tightness_" + "_".join(map(str, k)) + ".png"), dpi=165)
        plt.close(fig)


def run(root: Path, nboot: int, plot: bool, min_n: int, source: Path | None = None):
    root = root.resolve()
    df = load_records(source or root)
    root.mkdir(exist_ok=True, parents=True)
    df.to_csv(root / "real_tightness_per_sample.csv", index=False)
    rows = []
    for idx, (key, group) in enumerate(df.groupby(GROUP)):
        g = group.sort_values("sample_id")
        row = dict(zip(GROUP, key))
        row.update(sample_statistics(g))
        if len(g) < min_n:
            print(
                f"[WARN] {key}: only {len(g)} real dense recordings; rough distributional estimates",
                file=sys.stderr,
            )
        add_bootstrap_to_row(row, g, nboot, seed=20261215 + idx)
        feasible = g[g.speed_all == 1]
        feasible_stats = sample_statistics(feasible)
        row["n_real_speed_feasible"] = int(len(feasible))
        for x in (
            "real_dense_coverage",
            "real_tightness_std_over_cert_width",
            "real_tightness_median_abs_error_over_R",
        ):
            row["given_real_speed_feasible_" + x] = feasible_stats.get(x, np.nan)
        if "output_calibration_q" in g:
            ok = g["output_calibration_q"].notna()
            if ok.any():
                cc = g.loc[ok].copy()
                cc["R_top2"] = cc["R_top2"] + cc.output_calibration_q.clip(lower=0)
                cs = sample_statistics(cc)
                row["output_calibrated_real_dense_coverage"] = (
                    float(cc["real_dense_covered_output_calibrated"].mean())
                    if "real_dense_covered_output_calibrated" in cc
                    else np.nan
                )
                row["output_calibrated_real_tightness_std_over_cert_width"] = cs.get(
                    "real_tightness_std_over_cert_width", np.nan
                )
        # A secant-speed cap leaves no geometric slack. Ignore roundoff radii.
        if row["method"] == "secant":
            for col in row:
                if col.startswith(("real_tightness_", "given_real_speed_feasible_real_tightness_")):
                    row[col] = np.nan
            row["degenerate_R_fraction"] = 1.0
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values(GROUP)
    summary.to_csv(root / "real_tightness_summary.csv", index=False)
    if plot:
        draw_figures(summary, root)
    display = [
        "model_mode",
        "interp",
        "seed",
        "regime",
        "nobs",
        "method",
        "n",
        "real_tightness_std_over_cert_width",
        "real_tightness_q90_width_over_cert_width",
        "real_tightness_median_abs_error_over_R",
        "real_dense_coverage",
        "mean_dido_width",
    ]
    print("T = sample std of signed errors / mean interval width")
    print(summary[display].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"[SAVED] {root}/real_tightness_summary.csv, real_tightness_per_sample.csv")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py tightness")
    p.add_argument("--input", type=Path, help="Coverage directory. Defaults to --out")
    p.add_argument("--out", type=Path, default=Path("outputs/coverage"))
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--min-n", type=int, default=20)
    a = p.parse_args(argv)
    if a.bootstrap < 0:
        raise ValueError("Nonnegative bootstrap count required")
    run(a.out, a.bootstrap, a.plot, a.min_n, a.input)
