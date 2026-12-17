#!/usr/bin/env python3
"""Grid ablation regression, frozen-policy parity, leakage, end-to-end/resume tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad

from ncde.magnet.core import (
    QUAD_U,
    QUAD_W,
    Calibration,
    Trace,
    dido_area,
    observed_secant_max,
    primitive_G,
    weighted_w,
)
from ncde.magnet.experiment import (
    METHODS,
    enforce_visible_feasibility,
    initial_diagnostics,
    initial_grids,
    simulate,
)
from ncde.magnet.lie_area import (
    NEW_METHODS,
    area_from_four_points,
    next_gap_by_area,
    observed_hermite_signed_surplus,
)
from ncde.magnet.methods import FROZEN_BCRIT_T, FROZEN_METHODS, choose_gap, observed_hermite_surplus
from ncde.magnet.methods import simulate_one as original_simulate


def waveform(seed=0):
    u = np.arange(1024) * 2 * np.pi / 1024
    b = 0.09 * np.sin(u + 0.1 * seed) + 0.012 * np.sin(3 * u + 0.23 * seed)
    h = 40 * np.sin(u - 0.4 + 0.13 * seed) + 4 * np.sin(4 * u + 0.37 * seed)
    return b, h


def calib():
    return Calibration(
        bscale=0.13,
        hscale=50,
        bcrit=FROZEN_BCRIT_T,
        q_slack=100,
        alpha=0.05,
        n_scale=8,
        n_L=22,
        reference_full=0.5,
        reference_high=0.2,
    )


def test_stable_primitive_and_visible_feasibility():
    """Regression reproducing the old 40-Gauss feasibility crash."""
    bs, bc = 0.15803, FROZEN_BCRIT_T
    b1, b2 = 2.9652, 2.9653
    old1 = b1 * np.sum(weighted_w(b1 * QUAD_U * bs, bc) * QUAD_W)
    old2 = b2 * np.sum(weighted_w(b2 * QUAD_U * bs, bc) * QUAD_W)
    old_ratio = float((old2 - old1) / (b2 - b1))
    assert old_ratio > 1.0001, old_ratio
    # Old G is not 1-Lipschitz, so the transformed chord can be infeasible.
    try:
        dido_area((b2 - b1) * (1 + 1e-12), float(old2 - old1))
    except ValueError as exc:
        assert "Infeasible" in str(exc)
    else:
        raise AssertionError("The old numerical failure did not reproduce")

    new = primitive_G(np.array([b1, b2]), bs, bc)
    assert float(new[1] - new[0]) <= b2 - b1 + 1e-12
    assert dido_area((b2 - b1) * (1 + 1e-12), float(new[1] - new[0])) >= 0
    # Evaluating G at a visible b cannot depend on hidden test samples.
    ends = primitive_G(np.array([b1, b2]), bs, bc)
    big = primitive_G(np.array([-8.9, b1, 0.0, 123.0, b2, 0.7]), bs, bc)
    assert np.array_equal(ends, big[[1, 4]]), (ends, big[[1, 4]])
    # Pointwise integral accuracy relative to independent adaptive quad.
    for b in [-10.0, -2.9652, -0.3, 0.0, 0.1, 0.3, 0.6, 1.5, 4.0, 10.0]:
        true_val = quad(lambda u: float(weighted_w(bs * u, bc)), 0, b, epsabs=1e-12, epsrel=1e-12)[
            0
        ]
        val = float(primitive_G(np.array(b), bs, bc))
        assert abs(val - true_val) < 4e-9, (b, val, true_val)
    # Contractive transformed chords across the entire physically relevant range.
    x = np.linspace(-8, 8, 20001)
    y = primitive_G(x, bs, bc)
    assert (np.diff(y) >= -2e-12).all()
    assert (np.diff(y) <= np.diff(x) + 2e-12).all()

    # Deliberately too small nominal L: never let numeric Dido crash.
    b, h = waveform()
    trace = Trace(b, h, calib(), 8)
    trace.knots = initial_grids()["uniform"]
    supplied = 0.01
    corrected, was_raised, rel = enforce_visible_feasibility(trace, trace.knots, supplied)
    assert was_raised and corrected > supplied and rel > 0
    for s, e in zip(trace.knots[:-1], trace.knots[1:]):
        dt, chord, chord_y, *_ = trace.segment(s, e)
        assert max(chord, chord_y) <= corrected * dt
        assert trace.local_scores(s, e, corrected)[1] >= 0
    print(
        "PASS: reproduces old infeasible transformed chord; corrected G accurate and observable-only"
    )


def test_geometry_and_acquisition():
    g = initial_grids()
    assert list(g) == ["uniform", "irreg_101", "irreg_202", "irreg_303", "irreg_404"]
    assert g["uniform"] == [0, 128, 256, 384, 512, 640, 768, 896, 1024]
    assert all(0 < min(np.diff(v)) < max(np.diff(v)) for name, v in g.items() if name != "uniform")
    b, h = waveform()
    trace = Trace(b, h, calib(), 8)
    for method in FROZEN_METHODS:
        args = SimpleNamespace(seed=42, max_budget=4)
        old_rows, old_auc = original_simulate(trace, method, args, 0, "synthetic-0")
        new_auc, new_rows = simulate(trace, method, 4, 42, "synthetic-0")
        assert abs(old_auc["high_error_auc"] - new_auc["high_error_auc"]) < 1e-12, (
            method,
            old_auc,
            new_auc,
        )
        assert abs(old_auc["high_leading_radius_auc"] - new_auc["leading_radius_auc"]) < 1e-12
        assert abs(old_auc["high_safe_radius_auc"] - new_auc["safe_radius_auc"]) < 1e-12
        idx = next(r for r in old_rows if r["budget"] == 1)
        old_knots = {int(s) for s in idx["knot_indices"].split(";")}
        assert new_auc["first_action"] == next(iter(old_knots - set(trace.knots)))
    print(
        "PASS: all eight methods exactly match previous uniform-grid benchmark (AUC + first action)"
    )
    # Repeat leakage test for each irregular grid. Change ALL hidden data, keep initial knots identical.
    for name, knots in g.items():
        tr1 = Trace(b, h, calib(), 8)
        tr1.knots = knots
        b2, h2 = b.copy(), h.copy()
        hidden = set(range(1024)) - set(knots)
        for i in hidden:
            b2[i] += 0.02 * np.sin(i * 1.31)
            h2[i] += 8 * np.cos(i * 0.91)
        tr2 = Trace(b2, h2, calib(), 8)
        tr2.knots = knots
        # Fixed initial L identical if observed values equal.
        L = observed_secant_max(tr1.b, tr1.h, knots) + 100
        assert abs(L - observed_secant_max(tr2.b, tr2.h, knots) - 100) < 1e-10
        for m in FROZEN_METHODS:
            got1 = choose_gap(m, tr1, knots, L, np.random.default_rng(22))
            got2 = choose_gap(m, tr2, knots, L, np.random.default_rng(22))
            assert got1 == got2, (name, m, got1, got2)
        dd = initial_diagnostics(tr1, knots, L, L - 100)
        assert 0 <= dd["initial_rho_median"] <= 1 and 0 < dd["dido_over_circle_median"] < 3
    print("PASS: no hidden dense value leakage for all 8 policies on all 5 grids")


def test_lie_four_point():
    # Quadratic exactness, both irregular and uniform. Sign is relative to
    # chord, NOT the sign of F=integral H dG which is minus area.
    for t in (np.array([-1.0, 0.0, 1.0, 2.0]), np.array([-0.67, 0.13, 0.8, 1.91])):
        x = np.column_stack((t, t * t))
        i = 1
        expected = (t[i + 1] - t[i]) ** 3 / 6.0
        observed = area_from_four_points(x, t, i)
        assert abs(observed - expected) < 1e-12, (t, observed, expected)
    t = np.array([-1.0, 0.0, 1.0, 2.0])
    x = np.column_stack((t, t * t))
    v = np.diff(x, axis=0)
    wedge = lambda u, w: u[0] * w[1] - u[1] * w[0]
    assert (
        abs(area_from_four_points(x, t, 1) - (wedge(v[0], v[1]) + wedge(v[1], v[2])) / 24.0) < 1e-12
    )

    b, h = waveform()
    tr = Trace(b, h, calib(), 8)
    for name, knots in initial_grids().items():
        tr.knots = knots
        left = observed_hermite_signed_surplus(tr, knots)
        right = np.array([observed_hermite_surplus(tr, knots, i) for i in range(len(knots) - 1)])
        assert np.allclose(np.abs(left), right, rtol=1e-10, atol=1e-10)
        # Same observed knots, arbitrarily different unobserved values:
        # new policies must never peek at hidden dense points.
        b2, h2 = b.copy(), h.copy()
        hidden = set(range(1024)) - set(knots)
        for ii in hidden:
            b2[ii] += 0.03 * np.sin(ii * 1.83)
            h2[ii] += 6 * np.cos(ii * 0.87)
        tr2 = Trace(b2, h2, calib(), 8)
        tr2.knots = knots
        for m in NEW_METHODS:
            a = next_gap_by_area(m, tr, knots)
            c = next_gap_by_area(m, tr2, knots)
            assert a == c, (name, m, a, c)
    print(
        "PASS: quadratic-exact four-point area on uniform/irregular grids, signed-Hermite parity, no leakage"
    )


def test_end_to_end():
    # Entire project, including multiprocessing, paired statistics, manifests and resume.
    base = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out = tmp / "out"
        for mat in ("T37", "N87"):
            path = out / "data" / mat
            path.mkdir(parents=True)
            for role, n in [("heldout_test", 7), ("calibration", 30)]:
                rng = np.random.default_rng(100 if mat == "T37" else 200)
                xs = []
                ys = []
                for i in range(n):
                    b, h = waveform(i + int(rng.integers(20)))
                    xs.append(b)
                    ys.append(h)
                data = {
                    "B": np.stack(xs),
                    "H": np.stack(ys),
                    "measurement_id": np.array([f"{mat}-{role}-{i}" for i in range(n)]),
                    "condition_group": np.array([f"{mat}-{role}-grp{i}" for i in range(n)]),
                    "excitation_type": np.array(["sinusoidal"] * n),
                    "source_id": np.array([mat] * n),
                }
                np.savez_compressed(path / f"{mat}_{role}.npz", **data)
            (path / "split_manifest.json").write_text(
                json.dumps({"material": mat, "synthetic": True})
            )
        cmd = [
            sys.executable,
            str(base.parent / "main.py"),
            "magnet",
            "--suite",
            "lie",
            "--out",
            str(out),
            "--n-test",
            "7",
            "--n-calib",
            "30",
            "--scale-count",
            "8",
            "--max-test",
            "3",
            "--max-budget",
            "4",
            "--workers",
            "2",
            "--bootstrap",
            "100",
            "--skip-prepare",
        ]
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120
        )
        if proc.returncode:
            print(proc.stdout)
            raise AssertionError(f"End-to-end failed with exit code {proc.returncode}")
        assert "DONE." in proc.stdout
        for name in (
            "REPORT.txt",
            "auc_per_example.csv",
            "checkpoints.csv",
            "degeneracy_summary.csv",
            "paired_methods.csv",
            "grid_effect_on_advantage.csv",
            "grid_effect_on_error.csv",
            "lie_vs_hermite.csv",
            "signed_defects_initial.csv",
            "signed_defect_summary.csv",
            "signed_total_per_curve.csv",
            "signed_total_summary.csv",
            "grid_manifest.json",
            "run_manifest.json",
        ):
            assert (out / name).is_file(), name
        import csv

        with (out / "auc_per_example.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * 3 * 5 * 2 * len(METHODS)
        assert len({r["measurement_id"] for r in rows}) == 6
        assert len({r["grid"] for r in rows}) == 5
        with (out / "degeneracy_summary.csv").open() as f:
            dig = list(csv.DictReader(f))
        assert len(dig) == 2 * 2 * 5
        assert all(float(r["maxr_wg_same_first_mean"]) <= 1 for r in dig)
        # Same config -> cache reuse. Changed budget -> forced different output.
        resume = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90
        )
        assert resume.returncode == 0 and "Cached 6/6" in resume.stdout, resume.stdout
        mismatched = subprocess.run(
            [*cmd, "--max-budget", "5"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        assert mismatched.returncode != 0 and "incompatible configuration" in mismatched.stdout, (
            mismatched.stdout
        )
        # Wrapper must preserve old v1.0 progress in place, reuse ONLY the split,
        # and start a numerically consistent corrected run in another folder.

        grid = tmp / "grid"
        grid_command = [
            sys.executable,
            str(base.parent / "main.py"),
            "magnet",
            "--suite",
            "grid",
            "--prepared",
            str(out / "data"),
            "--out",
            str(grid),
            "--n-test",
            "7",
            "--n-calib",
            "30",
            "--scale-count",
            "8",
            "--max-test",
            "1",
            "--max-budget",
            "4",
            "--workers",
            "1",
            "--bootstrap",
            "100",
        ]
        subprocess.run(grid_command, check=True, timeout=90)
        with (grid / "auc_per_example.csv").open() as fh:
            smaller = list(csv.DictReader(fh))
        assert set(row["method"] for row in smaller) == set(FROZEN_METHODS)
        key = lambda r: (r["material"], r["grid"], r["L_mode"], r["method"], r["measurement_id"])
        original = {key(row): row["high_error_auc"] for row in rows}
        for row in smaller:
            assert original[key(row)] == row["high_error_auc"]
