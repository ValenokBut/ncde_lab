"""Paired bootstrap. Resample trajectories after averaging paired seed differences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL = "joint_multiclass"
GLOBAL = "joint_multiclass_global"
PAIRS = [
    (LOCAL, "longest"),
    (GLOBAL, "longest"),
    (LOCAL, "max_area"),
    (LOCAL, "joint_fixed"),
    (GLOBAL, "joint_fixed_global"),
]


def paired(frame, draws=10000, seed=20261211, pairs=PAIRS):
    rng = np.random.default_rng(seed)
    rows = []
    for mode in sorted(frame["mode"].unique()):
        for interp in sorted(frame.interp.unique(), reverse=True):
            group = frame[(frame["mode"] == mode) & (frame.interp == interp)]
            for policy, base in pairs:
                if not {policy, base} <= set(group.policy):
                    continue
                for metric in ("nll_auc", "dense_kl_auc"):
                    if metric not in group or group[metric].isna().all():
                        continue
                    wide = group.pivot(index=["seed", "sample"], columns="policy", values=metric)[
                        [policy, base]
                    ]
                    if wide.isna().any().any():
                        raise ValueError(f"Incomplete pairing for {policy} and {base}")
                    if wide.groupby(level="sample").size().nunique() != 1:
                        raise ValueError("Unequal seed counts")
                    delta = (wide[policy] - wide[base]).groupby(level="sample").mean().to_numpy()
                    if len(delta) < 2:
                        raise ValueError("At least two independent samples required")
                    boot = []
                    for start in range(0, draws, 2000):
                        sample = rng.choice(
                            delta, (min(2000, draws - start), len(delta)), replace=True
                        )
                        boot.extend(sample.mean(axis=1))
                    low, high = np.quantile(boot, [0.025, 0.975])
                    rows.append(
                        dict(
                            mode=mode,
                            interp=interp,
                            policy=policy,
                            reference=base,
                            metric=metric,
                            delta=delta.mean(),
                            ci_low=low,
                            ci_high=high,
                            frac_better=(delta < 0).mean(),
                            n=len(delta),
                        )
                    )
    if not rows:
        raise ValueError("No matching policy pairs. Supply --pair METHOD BASELINE.")
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py paired")
    p.add_argument("--input", type=Path, default=Path("outputs/active-frozen/per_sample_auc.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/paired.csv"))
    p.add_argument("--pair", action="append", nargs=2, metavar=("METHOD", "BASELINE"))
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261211)
    args = p.parse_args(argv)
    if args.draws < 1:
        p.error("draws must be positive")
    result = paired(pd.read_csv(args.input), args.draws, args.seed, args.pair or PAIRS)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.out, index=False)
    print(result.query("metric=='nll_auc'").round(5).to_string(index=False))
