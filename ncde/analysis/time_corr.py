"""Within-trajectory rank correlations, adjusted for gap length, and top-k locations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUP = ["mode", "interp", "nobs", "regime"]
CASE = GROUP + ["seed", "sample"]
COMPONENTS = ["c01", "c02", "c12"]
EPS = 1e-12


def opts(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py time")
    p.add_argument(
        "--analysis",
        type=Path,
        default=Path("analysis"),
        help="Directory containing */*/seed_*/intervals.csv",
    )
    p.add_argument("--out", type=Path, default=Path("summary/time_corr"))
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument(
        "--plots-per-condition",
        type=int,
        default=1,
        help="Plot the first (preselected, not cherry-picked) sample from seed 0",
    )
    return p.parse_args(argv)


def safe_spearman(x, y):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    if np.sum(keep) < 4:
        return np.nan
    a, b = a[keep], b[keep]
    if np.ptp(a) <= EPS or np.ptp(b) <= EPS:
        return np.nan
    return float(spearmanr(a, b).statistic)


def partial_spearman(x, y, z):
    """Spearman(x,y | z) using residualized ranks; only for >=8 gaps.

    If z has no variation, return unadjusted Spearman(x,y). The statistic is
    descriptive (NOT a causal conditional-independence test).
    """
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if np.sum(keep) < 8:
        return np.nan
    x, y, z = x[keep], y[keep], z[keep]
    if np.ptp(x) <= EPS or np.ptp(y) <= EPS:
        return np.nan
    if np.ptp(z) <= EPS:
        return safe_spearman(x, y)
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    X = np.column_stack((np.ones(len(rz)), rz))
    xr = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    yr = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    if np.ptp(xr) <= EPS or np.ptp(yr) <= EPS:
        return np.nan
    return float(np.clip(np.corrcoef(xr, yr)[0, 1], -1, 1))


def load_intervals(source: Path) -> pd.DataFrame:
    parts = []
    paths = sorted(source.glob("*/*/seed_*/intervals.csv"))
    if not paths:
        # Allow a fully materialized aggregated dataset instead of per-run files.
        paths = [source / "all_intervals.csv"] if (source / "all_intervals.csv").is_file() else []
    if not paths:
        raise SystemExit(
            f"No intervals.csv found under {source}.\n"
            "Run python main.py hotspots --checkpoint-root runs --out analysis first."
        )
    required = set(CASE + ["gap", "t_mid", "length", "c01", "c02", "c12", "C", "H"])
    for p in paths:
        d = pd.read_csv(p)
        miss = required.difference(d.columns)
        if miss:
            raise SystemExit(
                f"{p} lacks columns {sorted(miss)}; use clean hotspot analysis intervals.csv"
            )
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    numeric_cols = [
        "seed",
        "nobs",
        "sample",
        "gap",
        "t_mid",
        "length",
        "c01",
        "c02",
        "c12",
        "C",
        "H",
    ]
    for c in numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=numeric_cols)
    out = out.drop_duplicates(subset=CASE + ["gap"], keep="first")
    out["mode"] = out["mode"].astype(str)
    out["interp"] = out["interp"].astype(str)
    out["regime"] = out["regime"].astype(str)
    return out.sort_values(CASE + ["gap"]).reset_index(drop=True)


def compute_by_case(intervals: pd.DataFrame, topk: int):
    rows = []
    pos = []
    profiles = []
    for keys, d in intervals.groupby(CASE, sort=True):
        d = d.sort_values("gap")
        n = len(d)
        t = d.t_mid.to_numpy(dtype=float)
        L = d.length.to_numpy(dtype=float)
        C = d.C.to_numpy(dtype=float)
        H = d.H.to_numpy(dtype=float)
        cc = d[COMPONENTS].to_numpy(dtype=float)
        label = dict(zip(CASE, keys))
        r = dict(
            **label,
            gaps=n,
            rho_time_C=safe_spearman(t, C),
            rho_time_H=safe_spearman(t, H),
            rho_time_length=safe_spearman(t, L),
            rho_C_length=safe_spearman(C, L),
            rho_H_length=safe_spearman(H, L),
            partial_rho_time_C_given_length=partial_spearman(t, C, L),
            partial_rho_time_H_given_length=partial_spearman(t, H, L),
            time_of_max_C=float(t[int(np.argmax(C))]),
            time_of_max_H=float(t[int(np.argmax(H))]),
            C_top3_share=float(np.sort(C)[-min(topk, n) :].sum() / max(C.sum(), EPS)),
            H_top3_share=float(np.sort(H)[-min(topk, n) :].sum() / max(H.sum(), EPS)),
        )
        for j, c in enumerate(COMPONENTS):
            r["rho_time_" + c] = safe_spearman(t, cc[:, j])
            r["rho_time_abs_" + c] = safe_spearman(t, np.abs(cc[:, j]))
            r["partial_rho_time_abs_" + c + "_given_length"] = partial_spearman(
                t, np.abs(cc[:, j]), L
            )
        rows.append(r)
        k = min(topk, n)
        for method, order in [
            ("H", np.argsort(-H, kind="stable")),
            ("C", np.argsort(-C, kind="stable")),
            ("longest", np.argsort(-L, kind="stable")),
            ("all", np.arange(n)),
        ]:
            chosen = order[:k] if method != "all" else order
            for i in chosen:
                pos.append(
                    dict(
                        **label,
                        ranker=method,
                        selected_gap=int(d.iloc[i].gap),
                        t_mid=float(t[i]),
                        length=float(L[i]),
                        region=("early" if t[i] < 1 / 3 else "late" if t[i] >= 2 / 3 else "middle"),
                    )
                )
        for i in range(n):
            profiles.append(
                dict(
                    **label,
                    gap=int(d.iloc[i].gap),
                    t_mid=float(t[i]),
                    C_relative=float(C[i] / max(C.mean(), EPS)),
                    H_relative=float(H[i] / max(H.mean(), EPS)),
                    **{
                        f"{c}_relative": float(cc[i, j] / max(C.mean(), EPS))
                        for j, c in enumerate(COMPONENTS)
                    },
                    **{
                        f"abs_{c}_relative": float(abs(cc[i, j]) / max(C.mean(), EPS))
                        for j, c in enumerate(COMPONENTS)
                    },
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(pos), pd.DataFrame(profiles)


def aggregate(by_case: pd.DataFrame):
    vals = [c for c in by_case.columns if c.startswith("rho_") or c.startswith("partial_rho_")]
    by_seed = by_case.groupby(GROUP + ["seed"], sort=True)[vals].median().reset_index()
    summary = by_seed.groupby(GROUP, sort=True)[vals].median().reset_index()
    summary["seeds"] = by_seed.groupby(GROUP)["seed"].nunique().to_numpy()
    summary["cases"] = by_case.groupby(GROUP)["sample"].size().to_numpy()
    return by_seed, summary


def write_profile_table(profiles, bins):
    df = profiles.copy()
    df["time_bin"] = np.clip((df.t_mid.to_numpy() * bins).astype(int), 0, bins - 1)
    vals = ["C_relative", "H_relative"] + [f"abs_{c}_relative" for c in COMPONENTS]
    by_case_bin = df.groupby(CASE + ["time_bin"], as_index=False)[vals].mean()
    # Each example contributes once per bin; avoid over-weighting examples with many close knots.
    agg = by_case_bin.groupby(GROUP + ["time_bin"], as_index=False)[vals].median()
    agg["time_center"] = (agg.time_bin + 0.5) / bins
    agg["n_case_bins"] = by_case_bin.groupby(GROUP + ["time_bin"]).size().to_numpy()
    return agg


def plot_correlations(by_seed, out):
    for regime in ("irregular", "uniform"):
        d = by_seed[by_seed.regime == regime]
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for (mode, interp), g in d.groupby(["mode", "interp"], sort=True):
            med = g.groupby("nobs")["rho_time_C"].median().sort_index()
            ax.plot(med.index, med.values, ".-", linewidth=1.8, label=f"{mode} / {interp}")
        ax.axhline(0, color="gray", linestyle=":", linewidth=1)
        ax.set(
            xlabel="Number of observed points",
            ylabel="Median within-trajectory Spearman(time, ||c||)",
            title=f"Temporal sensitivity trend, {regime} observations",
            ylim=(-1.05, 1.05),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"time_C_spearman_{regime}.png", dpi=180)
        plt.close(fig)


def plot_time_profiles(profile_summary, out):
    for (mode, interp, nobs, regime), g in profile_summary.groupby(GROUP):
        if nobs not in (13, 17):
            continue
        g = g.sort_values("time_center")
        fig, ax = plt.subplots(figsize=(8, 4.7))
        for col in ["C_relative", "abs_c01_relative", "abs_c02_relative", "abs_c12_relative"]:
            ax.plot(g.time_center, g[col], ".-", linewidth=1.5, label=col)
        ax.axhline(1.0, linestyle=":", color="gray")
        ax.set(
            xlabel="Normalized original time",
            ylabel="Median relative sensitivity (per-case normalized)",
            title=f"Temporal |c| profile: {mode}/{interp}, n={int(nobs)}, {regime}",
            xlim=(0, 1),
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"profile_abs_{mode}_{interp}_n{nobs}_{regime}.png", dpi=180)
        plt.close(fig)


def plot_topk_time(pos, out, topk):
    """Where top-k lie in time vs distribution of available gap midpoints."""
    d = pos[(pos.nobs == 17) & (pos.regime == "irregular")].copy()
    if d.empty:
        return
    bins = np.linspace(0, 1, 7)
    for (mode, interp), g in d.groupby(["mode", "interp"]):
        fig, ax = plt.subplots(figsize=(8, 4.7))
        baseline = g[g.ranker == "all"].t_mid.to_numpy()
        base_hist, _ = np.histogram(baseline, bins=bins)
        base_hist = base_hist / max(base_hist.sum(), 1)
        mid = (bins[:-1] + bins[1:]) / 2
        for method in ("H", "C", "longest"):
            vals = g[g.ranker == method].t_mid.to_numpy()
            hist, _ = np.histogram(vals, bins=bins)
            hist = hist / max(hist.sum(), 1)
            # Ratio >1 means more likely than a random available gap at this time.
            relative = np.divide(
                hist, base_hist, out=np.full_like(hist, np.nan, dtype=float), where=base_hist > 0
            )
            ax.plot(mid, relative, ".-", label=f"top-{topk} {method}", linewidth=1.5)
        ax.axhline(1, color="gray", linestyle=":")
        ax.set(
            xlabel="Normalized time",
            ylabel="Relative enrichment vs all available gaps",
            title=f"Top-{topk} hotspot locations: {mode}/{interp}, irregular 17 points",
            xlim=(0, 1),
        )
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"topk_time_{mode}_{interp}_n17_irregular.png", dpi=180)
        plt.close(fig)


def plot_individual(intervals, out, max_n):
    if max_n <= 0:
        return
    # Fixed-first examples, not selected for beautiful/strong effects.
    g = intervals[
        (intervals.nobs == 17) & (intervals.regime == "irregular") & (intervals.seed == 0)
    ]
    for (mode, interp), grp in g.groupby(["mode", "interp"]):
        for sample in sorted(grp["sample"].unique())[:max_n]:
            ss = grp[grp["sample"] == sample].sort_values("gap")
            t = ss.t_mid.to_numpy()
            fig, ax = plt.subplots(figsize=(9, 4.8))
            for c in COMPONENTS:
                ax.plot(t, ss[c], ".-", label=c)
            ax.axhline(0, color="gray", linestyle=":")
            ax.set(
                xlabel="Normalized time",
                ylabel="Signed bracket sensitivity",
                title=f"Single-example signed c: {mode}/{interp}, seed 0, sample {sample}",
                xlim=(0, 1),
            )
            ax.grid(alpha=0.2)
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                out / f"example_signed_{mode}_{interp}_seed0_sample{sample}_n17.png", dpi=180
            )
            plt.close(fig)


def main(argv=None):
    a = opts(argv)
    if a.bins < 3 or a.topk < 1:
        raise SystemExit("--bins must be >=3 and --topk >=1")
    a.out.mkdir(parents=True, exist_ok=True)
    intervals = load_intervals(a.analysis)
    print(
        f"[SOURCE] intervals={len(intervals)}, distinct runs={intervals.groupby(['mode', 'interp', 'seed']).ngroups}",
        flush=True,
    )
    by_case, pos, profiles = compute_by_case(intervals, a.topk)
    by_seed, summary = aggregate(by_case)
    psummary = write_profile_table(profiles, a.bins)
    by_case.to_csv(a.out / "time_correlations_by_case.csv", index=False)
    by_seed.to_csv(a.out / "time_correlations_by_seed.csv", index=False)
    summary.to_csv(a.out / "time_correlations_summary.csv", index=False)
    pos.to_csv(a.out / "topk_locations_raw.csv", index=False)
    psummary.to_csv(a.out / "time_profiles_binned.csv", index=False)
    loc = pos.groupby(GROUP + ["ranker", "region"], as_index=False).size()
    loc["fraction"] = loc["size"] / loc.groupby(GROUP + ["ranker"])["size"].transform("sum")
    loc.to_csv(a.out / "topk_location_summary.csv", index=False)
    plot_correlations(by_seed, a.out)
    plot_time_profiles(psummary, a.out)
    plot_topk_time(pos, a.out, a.topk)
    plot_individual(intervals, a.out, a.plots_per_condition)
    print("\n=== Within-trajectory time correlations (median of per-seed medians) ===")
    show = summary[(summary.nobs == 17) & (summary.regime == "irregular")]
    cols = [
        "mode",
        "interp",
        "seeds",
        "cases",
        "rho_time_C",
        "partial_rho_time_C_given_length",
        "rho_C_length",
        "rho_time_H",
        "rho_H_length",
        "rho_time_c01",
        "rho_time_c02",
        "rho_time_c12",
    ]
    if len(show):
        print(show[cols].round(3).to_string(index=False), flush=True)
    print(f"\n[DONE] saved to {a.out}; no training, no GPU use", flush=True)
