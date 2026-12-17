#!/usr/bin/env python3
"""Aggregate a completed multi-arm multi-seed study; never silently pool seeds as iid."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_seed_ci(paired, key="difference", seed=71223, bootstrap=5000):
    if paired.empty:
        return float("nan"), float("nan")
    group = paired.groupby("seed")[key].mean().to_numpy(dtype=float)
    if len(group) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    res = np.mean(rng.choice(group, size=(bootstrap, len(group)), replace=True), axis=1)
    return tuple(np.quantile(res, [0.025, 0.975]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--checkpoint-root", "--root", dest="root", type=Path, default=Path("runs-augmented")
    )
    ap.add_argument("--expected-seeds", type=int, default=3)
    args = ap.parse_args(argv)
    root = args.root
    files = sorted(root.glob("**/test_canonical.csv"))
    if not files:
        raise SystemExit("No completed runs found under " + str(root))
    allrows = []
    per = []
    rob = []
    hot = []
    att = []
    active = []
    coverage = []
    runs = []
    for f in files:
        out = f.parent
        if not (out / "COMPLETE.txt").exists():
            print("[INCOMPLETE SKIPPED]", out)
            continue
        import json

        rho = float(json.loads((out / "config.json").read_text())["rho"])
        d = pd.read_csv(f)
        d["rho"] = rho
        allrows.append(d)
        xx = pd.read_csv(out / "test_per_example.csv")
        xx["rho"] = rho
        per.append(xx)
        xx = pd.read_csv(out / "test_robust.csv")
        xx["rho"] = rho
        rob.append(xx)
        if (out / "hotspot_cases.csv").exists():
            xx = pd.read_csv(out / "hotspot_cases.csv")
            xx["rho"] = rho
            hot.append(xx)
        if (out / "attack_comparison.csv").exists():
            xx = pd.read_csv(out / "attack_comparison.csv")
            xx["rho"] = rho
            att.append(xx)
        if (out / "active_one_step.csv").exists():
            xx = pd.read_csv(out / "active_one_step.csv")
            xx["rho"] = rho
            active.append(xx)
        if (out / "constraint_coverage_summary.csv").exists():
            xx = pd.read_csv(out / "constraint_coverage_summary.csv")
            xx["rho"] = rho
            xx["arm"] = d.arm.iloc[0]
            xx["arch"] = d.arch.iloc[0]
            xx["seed"] = int(d.seed.iloc[0])
            coverage.append(xx)
        runs.append((d.arm.iloc[0], d.arch.iloc[0], int(d.seed.iloc[0]), rho))
    if not allrows:
        raise SystemExit("No complete runs")
    s = pd.concat(allrows, ignore_index=True)
    p = pd.concat(per, ignore_index=True)
    r = pd.concat(rob, ignore_index=True)
    summary = s.groupby(["rho", "arch", "regime", "arm"], as_index=False).agg(
        seeds=("seed", "nunique"),
        accuracy=("accuracy", "mean"),
        accuracy_seed_std=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"),
        nll=("nll", "mean"),
        nll_seed_std=("nll", "std"),
    )
    root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(root / "AGG_canonical.csv", index=False)
    r.groupby(["rho", "arch", "regime", "profile", "scale", "arm"], as_index=False).agg(
        seeds=("seed", "nunique"),
        worst_acc=("worst_acc", "mean"),
        mean_acc=("mean_acc", "mean"),
        mean_KL=("mean_KL", "mean"),
        flip_rate=("flip_any_rate", "mean"),
    ).to_csv(root / "AGG_robust.csv", index=False)
    pairs = []
    for (rho, arch, regime), df in p.groupby(["rho", "arch", "regime"]):
        base = df[df.arm == "baseline"][["seed", "sample_id", "correct", "nll"]].rename(
            columns={"correct": "base_correct", "nll": "base_nll"}
        )
        if base.empty:
            continue
        for arm in sorted(set(df.arm) - {"baseline"}):
            comp = df[df.arm == arm].merge(base, on=["seed", "sample_id"], validate="one_to_one")
            for metric, colb, sign in [("accuracy", "correct", 1), ("nll", "nll", -1)]:
                comp["difference"] = sign * (comp[colb] - comp[f"base_{colb}"])
                lo, hi = bootstrap_seed_ci(comp)
                pairs.append(
                    dict(
                        rho=rho,
                        arch=arch,
                        regime=regime,
                        arm=arm,
                        metric=metric,
                        advantage_mean=float(comp.difference.mean()),
                        seed_bootstrap_CI_low=lo,
                        seed_bootstrap_CI_high=hi,
                        n_seeds=comp.seed.nunique(),
                        n_paired=len(comp),
                    )
                )
    pd.DataFrame(pairs).to_csv(root / "PAIRED_vs_baseline.csv", index=False)
    if hot:
        pd.concat(hot, ignore_index=True).groupby(
            ["rho", "arch", "arm", "regime"], as_index=False
        ).agg(
            n=("sample_id", "count"),
            median_spearman=("spearman_H_effect", "median"),
            top1_recall=("top1_oracle", "mean"),
            top2_recall=("top2_oracle", "mean"),
            concentration=("top20_concentration", "mean"),
            flip=("any_local_flip", "mean"),
        ).to_csv(root / "AGG_hotspots.csv", index=False)
    if att:
        pd.concat(att, ignore_index=True).groupby(
            ["rho", "arch", "arm", "regime", "policy"], as_index=False
        ).agg(
            n=("sample_id", "count"),
            mean_reduction=("margin_reduction", "mean"),
            flip_rate=("class_flip", "mean"),
        ).to_csv(root / "AGG_attacks.csv", index=False)
    if active:
        pd.concat(active, ignore_index=True).groupby(
            ["rho", "arch", "arm", "regime", "policy"], as_index=False
        ).agg(
            n=("sample_id", "count"),
            mean_nll_improvement=("nll_improvement", "mean"),
            accuracy_after=("after_correct", "mean"),
        ).to_csv(root / "AGG_active_one_step.csv", index=False)
    if coverage:
        pd.concat(coverage, ignore_index=True).groupby(["rho", "regime"], as_index=False).agg(
            joint_coverage=("joint_coverage", "mean"),
            speed_coverage=("speed_coverage", "mean"),
            acceleration_coverage=("acceleration_coverage", "mean"),
            corridor_coverage=("corridor_coverage", "mean"),
        ).to_csv(root / "AGG_constraint_coverage.csv", index=False)
    expected = {0, 1, 2} if args.expected_seeds == 3 else set(range(args.expected_seeds))
    incomplete = []
    for rho in sorted(s.rho.unique()):
        for arch in s.arch.unique():
            for arm in s.arm.unique():
                found = {
                    rseed
                    for rarm, rarch, rseed, rrho in runs
                    if rarm == arm and rarch == arch and rrho == rho
                }
                if found != expected:
                    incomplete.append(f"rho={rho}/{arch}/{arm}: missing {sorted(expected - found)}")
    print("Completed runs:", len(runs))
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if incomplete:
        print("\nWARNING: Missing runs:\n" + "\n".join(incomplete))
    else:
        print("\nAll expected arms/architectures/seeds complete")
    print("Outputs:", root)
