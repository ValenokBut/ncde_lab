#!/usr/bin/env python3
"""Read only the four-condition saved runs; produce tables + focused figures.

All top-k nonlinear metrics are achieved on an explicit +/- bump family, not a
verified optimum over all possible hidden paths.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def tryread(paths):
    parts = []
    for p in paths:
        try:
            parts.append(pd.read_csv(p))
        except (pd.errors.EmptyDataError, FileNotFoundError):
            pass
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def clean_key(x):
    return str(x).replace("/", "-").replace(" ", "_")


def save_figure(fig, out):
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def line_by_groups(df, x, y, group_cols, title, out, normalize_x=False):
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, g in df.groupby(group_cols):
        xs = g.groupby(x)[y].mean().sort_index()
        label = " / ".join(map(str, key if isinstance(key, tuple) else (key,)))
        ax.plot(xs.index, xs.values, ".-", label=label, linewidth=1.5)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    save_figure(fig, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py summarize")
    p.add_argument("--checkpoint-root", "--root", dest="root", type=Path, default=Path("runs"))
    p.add_argument("--analysis", type=Path, default=Path("analysis"))
    p.add_argument("--out", type=Path, default=Path("summary"))
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    tests = tryread(a.root.glob("*/*/seed_*/test.csv"))
    if not tests.empty:
        tests.to_csv(a.out / "all_test.csv", index=False)
        for col in ["train_mode", "interpolation", "regime"]:
            tests[col] = tests[col].astype(str)
        gp = ["train_mode", "interpolation", "nobs", "regime"]
        sr = (
            tests.groupby(gp, dropna=False)
            .agg(
                seeds=("seed", "nunique"),
                accuracy_mean=("accuracy", "mean"),
                accuracy_sd=("accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                nll_mean=("nll", "mean"),
                nll_sd=("nll", "std"),
            )
            .reset_index()
        )
        sr.to_csv(a.out / "accuracy_summary.csv", index=False)
        print("=== ACCURACY ===\n", sr.to_string(index=False), flush=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        sf = sr[(sr.nobs != "full") & (sr.regime == "irregular")].copy()
        if not sf.empty:
            sf["n_int"] = sf.nobs.astype(int)
            for (mode, interp), g in sf.groupby(["train_mode", "interpolation"]):
                g = g.sort_values("n_int")
                ax.plot(g.n_int, g.accuracy_mean, "o-", label=mode + " / " + interp)
            ax.set_xlabel("Observed points (irregular)")
            ax.set_ylabel("Test accuracy")
            ax.set_title("Test accuracy, same architecture and split")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=9)
            save_figure(fig, a.out / "accuracy_irregular.png")
        else:
            plt.close(fig)
    # Extract only checkpoint-complete post-hoc runs.
    paths = list(a.analysis.glob("*/*/seed_*/intervals.csv"))
    intervals = tryread(paths)
    cases = tryread(a.analysis.glob("*/*/seed_*/cases.csv"))
    topk = tryread(a.analysis.glob("*/*/seed_*/topk.csv"))
    if cases.empty or intervals.empty or topk.empty:
        print("No completed hotspots yet; training summary (if any) saved.", flush=True)
        return
    for name, d in [("intervals", intervals), ("cases", cases), ("topk", topk)]:
        d.to_csv(a.out / f"all_{name}.csv", index=False)
    group = ["mode", "interp", "nobs", "regime"]
    summ = (
        cases.groupby(group)
        .agg(
            cases=("sample", "count"),
            top3_H_share=("top3_H_share", "mean"),
            top3_local_effect_share=("top3_local_effect_share", "mean"),
            top3_overlap_longest=("top3_overlaps_longest", "mean"),
            spearman_H_length=("rho_H_length", "median"),
            spearman_C_length=("rho_C_length", "median"),
            spearman_H_real_local=("rho_H_local", "median"),
            spearman_C_real_local=("rho_C_local", "median"),
            top1_H_concentration=("concentration_H_top1", "mean"),
            c_total_variation=("signed_c_total_variation", "median"),
        )
        .reset_index()
    )
    summ.to_csv(a.out / "hotspot_summary.csv", index=False)
    print("=== HOTSPOTS ===\n", summ.to_string(index=False), flush=True)
    s = topk[topk.ranker.isin(["H", "C", "longest", "random"])].copy()
    s = s.sort_values(["mode", "interp", "nobs", "regime", "ranker", "k"])
    for (mode, interp, nobs, regime), g in s.groupby(group):
        if regime != "irregular":
            continue
        # Focus on target sample counts, without pooling different numbers of gaps.
        for key, metric, ylabel in [
            ("share", "H_share", "Fraction of total H"),
            ("local", "local_effect_share", "Fraction of sum of true local pair gaps"),
            ("nonlinear", "relative_to_all", "Constructed nonlinear pair gap / all-gaps"),
        ]:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for ranker, grp in g.groupby("ranker"):
                curve = grp.groupby("k_fraction")[metric].median().sort_index()
                ax.plot(curve.index, curve.values, "o-", markersize=3, label=ranker)
            ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="proportional share")
            ax.set(
                xlabel="Selected fraction of gaps k/G",
                ylabel=ylabel,
                title=f"{key}: {mode}/{interp}, nobs={nobs}, {regime}",
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
            save_figure(fig, a.out / f"topk_{key}_{mode}_{interp}_n{nobs}_{regime}.png")
    # Main length-vs-sensitivity plots, stratified by nobs, per method.
    irr = intervals[intervals.regime == "irregular"]
    for (mode, interp, nobs), g in irr.groupby(["mode", "interp", "nobs"]):
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
        for j, metric in enumerate(["C", "geometry", "H"]):
            ax[j].scatter(g.length, g[metric], s=7, alpha=0.18)
            ax[j].set(xlabel="Gap length", ylabel=metric, title=f"{metric} vs length")
            ax[j].grid(alpha=0.15)
        fig.suptitle(f"{mode}/{interp} | nobs={nobs} | irregular")
        save_figure(fig, a.out / f"length_{mode}_{interp}_n{nobs}.png")
    # Temporal trajectories: bin time into equal bins, signed means + mean |c|.
    ir = intervals[intervals.regime == "irregular"].copy()
    ir["t_bin"] = np.clip((ir.t_mid * 20).astype(int), 0, 19)
    for (mode, interp, nobs), g in ir.groupby(["mode", "interp", "nobs"]):
        fig, ax = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True)
        for c in ["c01", "c02", "c12"]:
            means = g.groupby("t_bin")[c].mean()
            mag = g.groupby("t_bin")[c].apply(lambda x: np.mean(np.abs(x)))
            ax[0].plot((means.index + 0.5) / 20, means.values, "o-", label=c, markersize=3)
            ax[1].plot(
                (mag.index + 0.5) / 20, mag.values, "o-", label="mean |" + c + "|", markersize=3
            )
        ax[0].axhline(0, color="gray", lw=0.8)
        ax[0].set_ylabel("Mean signed c")
        ax[1].set_ylabel("Mean |c|")
        ax[1].set_xlabel("Normalized original time")
        for q in ax:
            q.grid(alpha=0.2)
            q.legend(fontsize=8)
        fig.suptitle(f"Sensitivity over time: {mode}/{interp}, nobs={nobs}")
        save_figure(fig, a.out / f"ci_time_{mode}_{interp}_n{nobs}.png")
    # Nonlinear top-3 across masks; also show number of invalid denominators.
    if "relative_to_all" in topk:
        t3 = topk[(topk.k == 3) & topk.ranker.isin(["H", "C", "longest", "random", "remaining_H"])]
        sums = (
            t3.groupby(group + ["ranker"])
            .agg(
                n=("sample", "count"),
                fraction_ratio_defined=("ratio_defined", "mean"),
                median_nonlinear_ratio=("relative_to_all", "median"),
                median_pair_gap=("actual_pair_gap", "median"),
                mean_local_effect_share=("local_effect_share", "mean"),
            )
            .reset_index()
        )
        sums.to_csv(a.out / "top3_nonlinear_summary.csv", index=False)
        print(
            "=== TOP3 NONLINEAR (constructed +/- witnesses, NOT optimized maxima) ===\n",
            sums.to_string(index=False),
            flush=True,
        )
    print("[DONE] Figures and tables in", a.out, flush=True)
