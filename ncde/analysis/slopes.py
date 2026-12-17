"""Mean within-trajectory log slopes for the two factor decompositions in the report."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GROUP = ["mode", "interp", "nobs", "regime"]
FIELDS = ["C", "lambda_norm", "bracket_fro", "alignment", "S", "zeta"]


def slopes(intervals):
    df = intervals.copy()
    if "pair_mode" in df and df.pair_mode.nunique() > 1:
        raise ValueError("Use one class-pair definition at a time")
    df["S"] = np.sqrt(
        sum((df[f"plus{pair}_norm"] + df[f"minus{pair}_norm"]) ** 2 for pair in ("01", "02", "12"))
    )
    df["zeta"] = df.bracket_fro / df.S.where(df.S > 0)
    cases = GROUP + ["seed", "sample"]
    if df.duplicated(cases + ["gap"]).any():
        raise ValueError("Duplicate gap")
    rows = []
    for key, case in df.groupby(cases):
        if len(case) != int(case.nobs.iloc[0]) - 1:
            raise ValueError(f"Incomplete trajectory {key}")
        t = case.t_mid.to_numpy()
        x = case[FIELDS].to_numpy()
        mask = (np.isfinite(x) & (x > 1e-12)).all(axis=1) & np.isfinite(t)
        if mask.sum() < 4:
            continue
        u = t[mask] - t[mask].mean()
        if u @ u == 0:
            continue
        beta = u @ np.log(x[mask]) / (u @ u)
        rows.append(dict(zip(cases + FIELDS, (*key, *beta), strict=True)))
    if not rows:
        raise ValueError("No profiles with at least four valid gaps")
    grouped = pd.DataFrame(rows).groupby(GROUP)
    return grouped[FIELDS].mean().assign(cases=grouped.size()).reset_index()


def main(argv=None):
    p = argparse.ArgumentParser(prog="python main.py slopes", description=__doc__)
    p.add_argument("--input", type=Path, default=Path("mechanism/shared/intervals.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/slopes.csv"))
    a = p.parse_args(argv)
    table = slopes(pd.read_csv(a.input))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    table.to_csv(a.out, index=False)
    print(table.round(4).to_string(index=False))
