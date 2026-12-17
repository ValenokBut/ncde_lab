"""Numerical examples for T1, T2, T3b and T3c on a uniform observation grid."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def witness(n, v, L, M, kind, order=48):
    """Integrate dz1=dx, dz2=sin(z1)dy, g(z)=tanh(z2) with opposite bows per gap.

    The two paths give identical observations. One half of their output separation
    lower-bounds the worst error for any predictor on this fixed grid.
    """
    s, w = np.polynomial.legendre.leggauss(order)
    s = (s + 1) / 2
    w = w / 2
    h = 1 / n
    if kind == "speed":
        theta = brentq(lambda z: np.sinc(z / (2 * np.pi)) - v / L, 0, 2 * np.pi)
        a = (s - 0.5) * theta
        x = (L * h / theta) * (np.sin(a) + np.sin(theta / 2))
        dy = L * h * np.sin(a)
        area_exact = (L * h) ** 2 * (theta - np.sin(theta)) / (2 * theta**2)
    elif kind == "acceleration":
        # y = -b h² sin²(πs). Derivatives match at all internal knots.
        b = min(M / (2 * np.pi**2), np.sqrt(L**2 - v**2) / (np.pi * h))
        x = v * h * s
        dy = -b * h * h * np.pi * np.sin(2 * np.pi * s)
        area_exact = v * b * h**3 / 2
    else:
        raise ValueError(kind)
    area = (x * dy) @ w
    if not math.isclose(area, area_exact, rel_tol=1e-8, abs_tol=1e-16):
        raise ArithmeticError("Quadrature failed the area check")
    x0 = v * h * np.arange(n)
    # [V1,V2]=(0,cos x). The chord flow has identity Jacobian.
    leading = float(np.cos(x0).sum() * area_exact)
    # Subtract the constant integrand, whose integral over each full gap is zero.
    z2 = float((np.sin(x0[:, None] + x) - np.sin(x0[:, None])).sum(axis=0) @ (dy * w))
    output = np.tanh(z2)
    return dict(
        n=n,
        kind=kind,
        area=area,
        leading=leading,
        terminal_z2=z2,
        output=output,
        state_remainder=abs(z2 - leading),
        output_remainder=abs(output - leading),
        half_gap=abs(output),
    )


def rates(rows):
    results = {}
    for name in ("speed", "acceleration"):
        subset = [r for r in rows if r["kind"] == name][-4:]
        if not subset:
            continue
        for key in ("state_remainder", "output_remainder", "half_gap"):
            if name == "acceleration" and key != "half_gap":
                continue
            logn = np.log([r["n"] for r in subset])
            y = np.array([r[key] for r in subset])
            if not np.all(np.isfinite(y) & (y > 0)):
                raise ArithmeticError("Degenerate numerical example")
            results[name, key] = float(np.polyfit(logn, np.log(y), 1)[0])
    return results


CHECKS = {
    "T1": ("speed", "state_remainder"),
    "T2": ("speed", "output_remainder"),
    "T3b": ("speed", "half_gap"),
    "T3c": ("acceleration", "half_gap"),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py theory")
    p.add_argument("--only", nargs="+", choices=CHECKS, default=list(CHECKS))
    p.add_argument("--n", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256], help="Gap counts")
    p.add_argument("--L", type=float, default=1.0)
    p.add_argument("--v", type=float, default=0.75)
    p.add_argument("--M", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=Path("outputs/theory"))
    a = p.parse_args(argv)
    if not (0 < a.v < min(a.L, np.pi / 2) and a.M > 0 and np.isfinite(a.L + a.M)):
        p.error("Require 0 < v < min(L, pi/2), M > 0 and finite bounds")
    if min(a.n) < 1 or len(set(a.n)) < 3:
        p.error("Choose at least three distinct positive gap counts")
    rows = [
        dict(v=a.v, L=a.L, M=a.M, **witness(n, a.v, a.L, a.M, kind))
        for kind in sorted({CHECKS[k][0] for k in a.only})
        for n in sorted(set(a.n))
    ]
    slopes = rates(rows)
    summary = []
    for label in a.only:
        kind, key = CHECKS[label]
        row = dict(theorem=label, family=kind, quantity=key, log_slope=slopes[kind, key])
        summary.append(row)
        print(f"{label:4}  {kind:13}  {key:20}  slope {row['log_slope']:.5f}")
    print("Fixed-grid numerical examples only. N counts gaps.")
    a.out.mkdir(exist_ok=True, parents=True)
    for name, table in [("witnesses", rows), ("rates", summary)]:
        with (a.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
