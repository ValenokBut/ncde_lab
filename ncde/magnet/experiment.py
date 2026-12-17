"""MagNet T37 and N87 with uniform and four irregular grids."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import rankdata

from ncde.magnet.core import (
    Trace,
    conformal_quantile,
    dense_speed,
    local_closed_path,
    observed_secant_max,
    score_state,
)
from ncde.magnet.lie_area import (
    NEW_METHODS,
    observed_hermite_signed_surplus,
    predicted_chord_errors,
)
from ncde.magnet.methods import (
    FROZEN_BCRIT_T,
    FROZEN_METHODS,
    choose_gap,
    cluster_paired,
    holm,
    load_prepared,
    new_material_calibration,
)
from ncde.magnet.prepare import extract, file_sha256, hdigest

VERSION = "lie-area-acquisition-v1.0"
GRID_SEEDS = (101, 202, 303, 404)
METHODS = tuple(FROZEN_METHODS) + tuple(NEW_METHODS)
CHECKPOINT_BUDGETS = (0, 1, 2, 4, 8, 12, 16, 24, 32)
MODES = ("per_grid", "fixed_global")


def initial_grids() -> dict[str, list[int]]:
    """Same five fixed grids for BOTH materials and all trajectories.

    Original 9 knots incl. duplicated closure at 1024; 4 independent fixed
    jitter patterns at most 32/1024 in phase time (not per-example tuned).
    """
    base = np.arange(9) * 128
    grids = {"uniform": [int(x) for x in base]}
    for seed in GRID_SEEDS:
        rng = np.random.default_rng(seed)
        knots = base.copy()
        knots[1:8] += rng.integers(-32, 33, size=7)
        v = [int(x) for x in knots]
        assert v[0] == 0 and v[-1] == 1024 and min(np.diff(v)) >= 2
        grids[f"irreg_{seed}"] = v
    assert len({tuple(v) for v in grids.values()}) == 5
    return grids


def csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            if set(r) != set(keys):
                raise ValueError(f"Inconsistent columns for {path.name}")
            writer.writerow(r)
    os.replace(temp, path)


def calibration_for_grids(cal: dict, args, grids: dict) -> dict:
    """Only calibration curves; T37 physical Bcrit stays frozen. No test leakage.

    Modes:
    per_grid: old L=initial_observed_secant + conformal residual q(grid).
    fixed_global: L=calibration-only 95% dense-speed quantile, same for all grids.
    Both enforce feasibility against already observed test secants dynamically.
    """
    c = new_material_calibration(cal, args)
    B, H = cal["B"], cal["H"]
    start = args.scale_count
    speeds = []
    residuals = {name: [] for name in grids}
    for j in range(start, len(B)):
        b, h = local_closed_path(B[j] / c.bscale, H[j] / c.hscale)
        dense = dense_speed(b, h)
        speeds.append(dense)
        for name, knots in grids.items():
            obs = observed_secant_max(b, h, knots)
            residuals[name].append(max(0.0, dense - obs))
    qs = {name: conformal_quantile(np.asarray(res), args.alpha) for name, res in residuals.items()}
    global_L = conformal_quantile(np.array(speeds), args.alpha)
    if not (np.isfinite(global_L) and global_L > 0):
        raise ValueError("Degenerate fixed_global calibration bound")
    return {
        "bscale": c.bscale,
        "hscale": c.hscale,
        "bcrit": FROZEN_BCRIT_T,
        "q_per_grid": qs,
        "global_L": global_L,
        "alpha": args.alpha,
        "n_scale": start,
        "n_speed_calibration": len(speeds),
        "reference_full": c.reference_full,
        "reference_high": c.reference_high,
        "calibration": asdict(c),
    }


def make_calibration(cdata: dict, grid: str, mode: str):
    core = cdata["calibration"]
    from ncde.magnet.core import Calibration

    return Calibration(**{**core, "bcrit": FROZEN_BCRIT_T, "q_slack": cdata["q_per_grid"][grid]})


def enforce_visible_feasibility(trace: Trace, knots: list[int], L: float):
    """Enforce geometry using ONLY the currently revealed endpoints.

    Necessary, but not sufficient, for the physical path to obey the speed
    constraint. Includes the transformed coordinate Y=(G(b),h), whose chord
    must not exceed the chosen maximum arc length. In ordinary cases the
    calibrated L already works and is returned unchanged.

    Returns (effective_L, was_raised, relative_raise). Nonfinite values are
    genuinely corrupt input and must not be passed off as feasible.
    """
    if not (math.isfinite(L) and L >= 0):
        raise ValueError(f"Invalid L={L}")
    needed = 0.0
    for s, e in zip(knots[:-1], knots[1:]):
        dt, chord, chord_y, *_ = trace.segment(s, e)
        if dt <= 0 or not (math.isfinite(chord) and math.isfinite(chord_y)):
            raise ValueError(f"Invalid observed chord on [{s},{e}]")
        needed = max(needed, chord / dt, chord_y / dt)
    if needed <= L:
        return L, False, 0.0
    new_L = math.nextafter(needed * (1.0 + 1e-10), math.inf)
    rel = (new_L - L) / max(L, needed, 1e-300)
    return new_L, True, rel


def configure_trace(trace: Trace, grid: list[int], mode: str, cdata: dict, grid_name: str):
    trace.knots = list(grid)
    obs = observed_secant_max(trace.b, trace.h, trace.knots)
    if mode == "per_grid":
        trace.L0 = obs + cdata["q_per_grid"][grid_name]
    elif mode == "fixed_global":
        trace.L0 = max(cdata["global_L"], obs * (1 + 1e-12))
    else:
        raise ValueError(mode)
    trace.L0, trace.initial_L_repaired, trace.initial_L_repair_rel = enforce_visible_feasibility(
        trace, trace.knots, trace.L0
    )
    return obs


def score_correlation(x, y):
    xr = rankdata(np.asarray(x, dtype=float))
    yr = rankdata(np.asarray(y, dtype=float))
    if np.std(xr) < 1e-10 or np.std(yr) < 1e-10:
        return None  # undefined when one rank vector is constant (e.g. uniform grid lengths)
    return float(np.corrcoef(xr, yr)[0, 1])


def initial_diagnostics(trace: Trace, knots: list[int], L: float, obs: float) -> dict:
    lengths = np.diff(knots) / 1024.0
    rhoi, ratioi, maxri, weighi, areai, weights = [], [], [], [], [], []
    for s, e in zip(knots[:-1], knots[1:]):
        dt, chord, _, wmid, _, _ = trace.segment(s, e)
        rho = chord / (L * dt)
        area, _, weighted = trace.local_scores(s, e, L)
        rhoi.append(rho)
        ratioi.append((area / trace.factor) * 4 * math.pi / (L * dt) ** 2)
        maxri.append(weighted)
        weighi.append(wmid * dt**2)
        areai.append(area)
        weights.append(wmid)
    rho = np.array(rhoi)
    return {
        "initial_L": float(L),
        "initial_Lobs": float(obs),
        "dense_L": float(trace.dense_L),
        "initial_L_repaired": int(getattr(trace, "initial_L_repaired", False)),
        "initial_L_repair_rel": float(getattr(trace, "initial_L_repair_rel", 0.0)),
        "L_coverage_initial": int(trace.dense_L <= L + 1e-10),
        "initial_rho_median": float(np.median(rho)),
        "initial_rho_p90": float(np.quantile(rho, 0.9)),
        "initial_rho_max": float(np.max(rho)),
        "frac_initial_rho_lt_0p1": float(np.mean(rho < 0.1)),
        "dido_over_circle_median": float(np.median(ratioi)),
        "dido_over_circle_min": float(np.min(ratioi)),
        "maxr_weightedgap_spearman": score_correlation(maxri, weighi),
        "maxarea_longest_spearman": score_correlation(areai, lengths),
        "grid_gap_cv": float(np.std(lengths) / np.mean(lengths)),
        "weight_i_p10": float(np.quantile(weights, 0.1)),
        "weight_i_p90": float(np.quantile(weights, 0.9)),
        "maxr_wg_same_first": int(np.argmax(maxri) == np.argmax(weighi)),
        "area_longest_same_first": int(np.argmax(areai) == np.argmax(lengths)),
    }


def simulate(trace: Trace, method: str, max_budget: int, seed: int, mid: str):
    """Same acquisition and target evaluation as frozen benchmark; additionally log actions."""
    knots = list(trace.knots)
    L = max(trace.L0, observed_secant_max(trace.b, trace.h, knots) * (1 + 1e-12))
    L, repaired_init, rel_init = enforce_visible_feasibility(trace, knots, L)
    n_repairs = int(repaired_init)
    max_repair_rel = rel_init
    rng = np.random.default_rng(int(hdigest("rng", seed, mid, method)[:15], 16))
    errors_high, errors_core, leading, safe, full = [], [], [], [], []
    checkpoint_rows = []
    actions = []
    checkpoints = set(CHECKPOINT_BUDGETS) | {max_budget}
    for budget in range(max_budget + 1):
        if budget:
            point = choose_gap(method, trace, knots, L, rng)
            if point in knots or not 0 <= point <= 1024:
                raise AssertionError("Invalid or repeated query")
            actions.append(point)
            knots.append(point)
            knots.sort()
            obs = observed_secant_max(trace.b, trace.h, knots)
            L = max(trace.L0, obs * (1 + 1e-12))
            L, repaired, repair_rel = enforce_visible_feasibility(trace, knots, L)
            n_repairs += int(repaired)
            max_repair_rel = max(max_repair_rel, repair_rel)
        state = score_state(trace, knots, L)
        errhigh = state["high_abs_error"] / max(abs(trace.W_high), 0.1 * trace.cal.reference_high)
        errcore = abs(abs(trace.W_full) - abs(state["full_estimate"])) / max(
            abs(trace.W_full), 0.1 * trace.cal.reference_full
        )
        errors_high.append(errhigh)
        errors_core.append(errcore)
        leading.append(state["high_leading_radius"])
        safe.append(state["high_safe_radius"])
        full.append(state["full_radius"])
        if budget in checkpoints:
            checkpoint_rows.append(
                {
                    "method": method,
                    "budget": budget,
                    "high_error": float(errhigh),
                    "core_error": float(errcore),
                    "leading_radius": float(state["high_leading_radius"]),
                    "safe_radius": float(state["high_safe_radius"]),
                    "full_radius": float(state["full_radius"]),
                    "L_used": float(L),
                    "visible_feasibility_repairs": int(n_repairs),
                    "max_visible_L_repair_rel": float(max_repair_rel),
                    "L_coverage": int(trace.dense_L <= L + 1e-10),
                    "full_contains_ref": int(
                        state["full_abs_error"] <= state["full_radius"] + 1e-8
                    ),
                    "high_contains_ref": int(
                        state["high_abs_error"] <= state["high_safe_radius"] + 1e-8
                    ),
                    "n_observed": len(knots),
                }
            )

    def auc(values):
        return float(np.trapezoid(values, dx=1) / max_budget)

    return {
        "method": method,
        "high_error_auc": auc(errors_high),
        "core_error_auc": auc(errors_core),
        "leading_radius_auc": auc(leading),
        "safe_radius_auc": auc(safe),
        "full_radius_auc": auc(full),
        "final_high_error": float(errors_high[-1]),
        "final_core_error": float(errors_core[-1]),
        "visible_feasibility_repairs": int(n_repairs),
        "max_visible_L_repair_rel": float(max_repair_rel),
        "actions": ";".join(map(str, actions)),
        "high_error_by_budget": ";".join(format(float(v), ".12g") for v in errors_high),
        "first_action": int(actions[0]),
    }, checkpoint_rows


def run_example(payload):
    (
        material,
        row_id,
        B,
        H,
        metadata,
        cal_data,
        grids,
        modes,
        budget,
        seed,
        run_signature,
        methods,
    ) = payload
    mid = str(metadata["measurement_id"])
    auc_rows, check_rows, diag_rows = [], [], []
    for grid_name, knots in grids.items():
        calibration = make_calibration(cal_data, grid_name, modes[0])
        # Dense oracle state created exactly once for each grid / curve.
        trace = Trace(np.asarray(B), np.asarray(H), calibration, 8)
        for lmode in modes:
            obs = configure_trace(trace, knots, lmode, cal_data, grid_name)
            L = trace.L0
            dig = initial_diagnostics(trace, knots, L, obs)
            choices = {}
            for method in methods:
                rr, cr = simulate(trace, method, budget, seed, mid)
                choices[method] = rr
                auc_rows.append(
                    {
                        "material": material,
                        "grid": grid_name,
                        "L_mode": lmode,
                        "example_index": row_id,
                        "measurement_id": mid,
                        "condition_group": str(metadata["condition_group"]),
                        "source_id": str(metadata["source_id"]),
                        "excitation_type": str(metadata["excitation_type"]),
                        **rr,
                    }
                )
                for r in cr:
                    check_rows.append(
                        {
                            "material": material,
                            "grid": grid_name,
                            "L_mode": lmode,
                            "example_index": row_id,
                            "measurement_id": mid,
                            "condition_group": str(metadata["condition_group"]),
                            "excitation_type": str(metadata["excitation_type"]),
                            **r,
                        }
                    )
            a = choices["max_r_high"]["actions"].split(";")
            wg = choices["weighted_gap"]["actions"].split(";")
            area = choices["max_area"]["actions"].split(";")
            long = choices["longest"]["actions"].split(";")
            quad = choices["quad_hermite"]["actions"].split(";")
            # Set overlap after a fixed number of acquisitions; all same budget.
            k = min(8, budget)
            diag_rows.append(
                {
                    "material": material,
                    "grid": grid_name,
                    "L_mode": lmode,
                    "example_index": row_id,
                    "measurement_id": mid,
                    "condition_group": str(metadata["condition_group"]),
                    "excitation_type": str(metadata["excitation_type"]),
                    **dig,
                    "first_maxr": int(a[0]),
                    "first_wg": int(wg[0]),
                    "first_area": int(area[0]),
                    "first_longest": int(long[0]),
                    "first_quad": int(quad[0]),
                    "maxr_wg_same_full_action_fraction": float(
                        np.mean(np.array(a) == np.array(wg))
                    ),
                    "area_longest_same_full_action_fraction": float(
                        np.mean(np.array(area) == np.array(long))
                    ),
                    "maxr_wg_query_set_overlap_first8": len(set(a[:k]) & set(wg[:k])) / k,
                    "maxr_quad_query_set_overlap_first8": len(set(a[:k]) & set(quad[:k])) / k,
                }
            )
    # Signed-defect diagnostics: dense path is used ONLY to evaluate estimators,
    # never when choosing a gap. One row per initial gap in each observed grid.
    signed_rows = []
    for grid_name, knots in grids.items() if "lie4_y_global" in methods else []:
        trace = Trace(
            np.asarray(B), np.asarray(H), make_calibration(cal_data, grid_name, modes[0]), 8
        )
        candidates = {
            m: predicted_chord_errors(trace, knots, m) for m in ("lie4_raw_local", "lie4_y_local")
        }
        candidates["hermite_signed_global"] = observed_hermite_signed_surplus(trace, knots)
        for i, (s, e) in enumerate(zip(knots[:-1], knots[1:])):
            # Target true segment computed on the heldout dense trajectory,
            # for EVALUATION ONLY. No policy accesses these values.
            from ncde.magnet.core import physical_high_integral

            actual = (
                physical_high_integral(
                    trace.b[s : e + 1],
                    trace.h[s : e + 1],
                    trace.cal.bscale,
                    trace.cal.hscale,
                    trace.cal.bcrit,
                )
                - trace.segment(s, e)[5]
            )
            signed_rows.append(
                {
                    "material": material,
                    "grid": grid_name,
                    "measurement_id": mid,
                    "condition_group": str(metadata["condition_group"]),
                    "gap_id": i,
                    "start": s,
                    "end": e,
                    "dt": (e - s) / 1024.0,
                    "true_error": actual,
                    "lie4_raw": float(candidates["lie4_raw_local"][i]),
                    "lie4_y": float(candidates["lie4_y_local"][i]),
                    "hermite": float(candidates["hermite_signed_global"][i]),
                }
            )
    return {
        "measurement_id": mid,
        "run_signature": run_signature,
        "auc": auc_rows,
        "checkpoints": check_rows,
        "diagnostics": diag_rows,
        "signed_areas": signed_rows,
    }


def paired_stats(d: np.ndarray, groups: np.ndarray, rng: np.random.Generator, reps: int) -> dict:
    val, lo, hi, p, n_groups = cluster_paired(np.asarray(d, dtype=float), groups, rng, reps)
    return {
        "delta": val,
        "ci95_low": lo,
        "ci95_high": hi,
        "p_group_signflip": p,
        "n_condition_groups": n_groups,
        "fraction_curves_negative": float(np.mean(np.asarray(d) < 0)),
    }


def summarize(
    args, out: Path, grids: dict, aucrows: list[dict], checks: list[dict], diagnostics: list[dict]
):
    """Correct repeated-grid inference: average four seeds PER CURVE before resampling."""
    csv_write(out / "auc_per_example.csv", aucrows)
    csv_write(out / "checkpoints.csv", checks)
    csv_write(out / "diagnostics_per_curve.csv", diagnostics)
    summary = []
    for (mat, mode, grid, method), data in groups_iter(
        aucrows, ("material", "L_mode", "grid", "method")
    ):
        summary.append(
            {
                "material": mat,
                "L_mode": mode,
                "grid": grid,
                "method": method,
                "n": len(data),
                "high_error_auc": float(np.mean([r["high_error_auc"] for r in data])),
                "core_error_auc": float(np.mean([r["core_error_auc"] for r in data])),
                "leading_radius_auc": float(np.mean([r["leading_radius_auc"] for r in data])),
                "safe_radius_auc": float(np.mean([r["safe_radius_auc"] for r in data])),
                "final_high_error": float(np.mean([r["final_high_error"] for r in data])),
                "fraction_visible_L_repairs": float(
                    np.mean([r["visible_feasibility_repairs"] > 0 for r in data])
                ),
                "max_visible_L_repair_rel": float(max(r["max_visible_L_repair_rel"] for r in data)),
            }
        )
    csv_write(
        out / "summary.csv",
        sorted(summary, key=lambda r: (r["material"], r["L_mode"], r["grid"], r["high_error_auc"])),
    )
    # Full 0..budget mean curves. All AUCs use these same raw trajectories.
    error_curves = []
    for (mat, mode, grid, method), data in groups_iter(
        aucrows, ("material", "L_mode", "grid", "method")
    ):
        arr = np.array(
            [[float(x) for x in r["high_error_by_budget"].split(";")] for r in data], dtype=float
        )
        assert arr.shape == (len(data), args.max_budget + 1)
        mean = np.mean(arr, axis=0)
        for t, v in enumerate(mean):
            error_curves.append(
                {
                    "material": mat,
                    "L_mode": mode,
                    "grid": grid,
                    "method": method,
                    "budget": t,
                    "n": len(data),
                    "high_error_mean": float(v),
                }
            )
    csv_write(out / "error_curves.csv", error_curves)
    # Conditional coverage / stopping diagnostics at logged budget checkpoints.
    budget_summary = []
    for (mat, mode, grid, method, budget), data in groups_iter(
        checks, ("material", "L_mode", "grid", "method", "budget")
    ):
        budget_summary.append(
            {
                "material": mat,
                "L_mode": mode,
                "grid": grid,
                "method": method,
                "budget": budget,
                "n": len(data),
                "high_error_mean": float(np.mean([x["high_error"] for x in data])),
                "leading_radius_median": float(np.median([x["leading_radius"] for x in data])),
                "safe_radius_median": float(np.median([x["safe_radius"] for x in data])),
                "L_coverage": float(np.mean([x["L_coverage"] for x in data])),
                "high_contains_ref": float(np.mean([x["high_contains_ref"] for x in data])),
                "mean_L_used": float(np.mean([x["L_used"] for x in data])),
            }
        )
    csv_write(out / "by_budget.csv", budget_summary)

    diag_summary = []
    fields = (
        "initial_L",
        "initial_Lobs",
        "initial_rho_median",
        "initial_rho_p90",
        "initial_rho_max",
        "frac_initial_rho_lt_0p1",
        "dido_over_circle_median",
        "maxr_weightedgap_spearman",
        "maxr_wg_same_first",
        "maxarea_longest_spearman",
        "area_longest_same_first",
        "L_coverage_initial",
        "maxr_wg_same_full_action_fraction",
        "maxr_wg_query_set_overlap_first8",
        "maxr_quad_query_set_overlap_first8",
        "grid_gap_cv",
        "weight_i_p10",
        "weight_i_p90",
        "initial_L_repaired",
        "initial_L_repair_rel",
    )
    for (mat, mode, grid), data in groups_iter(diagnostics, ("material", "L_mode", "grid")):
        s = {"material": mat, "L_mode": mode, "grid": grid, "n": len(data)}
        for key in fields:
            values = np.array([np.nan if r[key] is None else r[key] for r in data], float)
            finite = values[np.isfinite(values)]
            s[key + "_mean"] = float(np.mean(finite)) if len(finite) else float("nan")
            s[key + "_median"] = float(np.median(finite)) if len(finite) else float("nan")
        diag_summary.append(s)
    csv_write(out / "degeneracy_summary.csv", diag_summary)

    # One row for each material, mode, curve, grid, method. Never pool repeated grids.
    aucmap = {
        (r["material"], r["L_mode"], r["measurement_id"], r["grid"], r["method"]): r
        for r in aucrows
    }
    rows_full = []
    contrast = []
    rng = np.random.default_rng(args.seed + 90732)
    mats = list(args.materials)
    modes = list(args.l_modes)
    competitors = [x for x in args.methods if x != "max_r_high"]
    selected_ids = {
        m: sorted(set(r["measurement_id"] for r in aucrows if r["material"] == m)) for m in mats
    }
    group_by_mid = {(r["material"], r["measurement_id"]): r["condition_group"] for r in aucrows}
    for mat in mats:
        ids = selected_ids[mat]
        group = np.array([group_by_mid[(mat, mid)] for mid in ids])
        for mode in modes:
            # Matched overall results: uniform and average of four irregular grids PER CURVE.
            for family, gridset in [
                ("uniform", ["uniform"]),
                ("irregular_mean", [g for g in grids if g != "uniform"]),
            ]:
                pairs = []
                for baseline in competitors:
                    d = np.array(
                        [
                            np.mean(
                                [
                                    aucmap[(mat, mode, mid, g, "max_r_high")]["high_error_auc"]
                                    - aucmap[(mat, mode, mid, g, baseline)]["high_error_auc"]
                                    for g in gridset
                                ]
                            )
                            for mid in ids
                        ],
                        float,
                    )
                    stats = paired_stats(d, group, rng, args.bootstrap)
                    obj = {
                        "material": mat,
                        "L_mode": mode,
                        "grid_family": family,
                        "comparison": "max_r_high_minus_" + baseline,
                        "n_curves": len(ids),
                        **stats,
                    }
                    pairs.append(obj)
                adj = holm([p["p_group_signflip"] for p in pairs])
                for obj, p in zip(pairs, adj):
                    obj["holm_p_within_material_mode_family"] = p
                rows_full.extend(pairs)
            # Difference of the advantage between irregular and uniform.
            comparisons = []
            for baseline in competitors:
                d = np.array(
                    [
                        np.mean(
                            [
                                aucmap[(mat, mode, mid, g, "max_r_high")]["high_error_auc"]
                                - aucmap[(mat, mode, mid, g, baseline)]["high_error_auc"]
                                for g in grids
                                if g != "uniform"
                            ]
                        )
                        - (
                            aucmap[(mat, mode, mid, "uniform", "max_r_high")]["high_error_auc"]
                            - aucmap[(mat, mode, mid, "uniform", baseline)]["high_error_auc"]
                        )
                        for mid in ids
                    ],
                    float,
                )
                stats = paired_stats(d, group, rng, args.bootstrap)
                comparisons.append(
                    {
                        "material": mat,
                        "L_mode": mode,
                        "comparison": "irregular_minus_uniform_of_maxr_advantage_vs_" + baseline,
                        "n_curves": len(ids),
                        **stats,
                    }
                )
            adj = holm([p["p_group_signflip"] for p in comparisons])
            for obj, p in zip(comparisons, adj):
                obj["holm_p_within_material_mode_contrasts"] = p
            contrast.extend(comparisons)
    # PRIMARY comparison for this NEW experiment: each Lie variant minus frozen Hermite.
    lie_paired = []
    for mat in mats:
        ids = selected_ids[mat]
        group = np.array([group_by_mid[(mat, mid)] for mid in ids])
        for mode in modes:
            for family, gridset in [
                ("uniform", ["uniform"]),
                ("irregular_mean", [g for g in grids if g != "uniform"]),
            ]:
                for newmethod in NEW_METHODS if args.suite == "lie" else ():
                    d = np.array(
                        [
                            np.mean(
                                [
                                    aucmap[(mat, mode, mid, g, newmethod)]["high_error_auc"]
                                    - aucmap[(mat, mode, mid, g, "quad_hermite")]["high_error_auc"]
                                    for g in gridset
                                ]
                            )
                            for mid in ids
                        ],
                        float,
                    )
                    stat = paired_stats(d, group, rng, args.bootstrap)
                    lie_paired.append(
                        {
                            "material": mat,
                            "L_mode": mode,
                            "grid_family": family,
                            "comparison": newmethod + "_minus_quad_hermite",
                            "n_curves": len(ids),
                            **stat,
                        }
                    )
    if lie_paired:
        csv_write(out / "lie_vs_hermite.csv", lie_paired)
    csv_write(out / "paired_methods.csv", rows_full)
    csv_write(out / "grid_effect_on_advantage.csv", contrast)

    # Model-free grid improvement for each method: irregular mean minus uniform.
    grid_error = []
    for mat in mats:
        ids = selected_ids[mat]
        group = np.array([group_by_mid[(mat, mid)] for mid in ids])
        for mode in modes:
            for method in args.methods:
                d = np.array(
                    [
                        np.mean(
                            [
                                aucmap[(mat, mode, mid, g, method)]["high_error_auc"]
                                for g in grids
                                if g != "uniform"
                            ]
                        )
                        - aucmap[(mat, mode, mid, "uniform", method)]["high_error_auc"]
                        for mid in ids
                    ]
                )
                grid_error.append(
                    {
                        "material": mat,
                        "L_mode": mode,
                        "method": method,
                        "comparison": "irregular_minus_uniform_error",
                        "n_curves": len(ids),
                        **paired_stats(d, group, rng, args.bootstrap),
                    }
                )
    csv_write(out / "grid_effect_on_error.csv", grid_error)

    # Cross-material transfer, with independent group bootstrap within each
    # material. Four irregular seeds are averaged PER CURVE before resampling.
    transfer = []
    if set(mats) == {"T37", "N87"}:
        for mode in modes:
            for baseline in competitors:
                dvals = {}
                for mat in ("T37", "N87"):
                    ids = selected_ids[mat]
                    dvals[(mat, "uniform")] = np.array(
                        [
                            aucmap[(mat, mode, mid, "uniform", "max_r_high")]["high_error_auc"]
                            - aucmap[(mat, mode, mid, "uniform", baseline)]["high_error_auc"]
                            for mid in ids
                        ]
                    )
                    dvals[(mat, "irregular_mean")] = np.array(
                        [
                            np.mean(
                                [
                                    aucmap[(mat, mode, mid, g, "max_r_high")]["high_error_auc"]
                                    - aucmap[(mat, mode, mid, g, baseline)]["high_error_auc"]
                                    for g in grids
                                    if g != "uniform"
                                ]
                            )
                            for mid in ids
                        ]
                    )
                    g = np.array([group_by_mid[(mat, mid)] for mid in ids])
                    dvals[(mat, "groups")] = g
                for fam in ("uniform", "irregular_mean", "grid_interaction"):
                    if fam == "grid_interaction":
                        tn = dvals[("N87", "irregular_mean")] - dvals[("N87", "uniform")]
                        tt = dvals[("T37", "irregular_mean")] - dvals[("T37", "uniform")]
                    else:
                        tn = dvals[("N87", fam)]
                        tt = dvals[("T37", fam)]
                    bn = group_bootstrap_means(tn, dvals[("N87", "groups")], rng, args.bootstrap)
                    bt = group_bootstrap_means(tt, dvals[("T37", "groups")], rng, args.bootstrap)
                    difference = bn - bt
                    lo, hi = np.quantile(difference, [0.025, 0.975])
                    transfer.append(
                        {
                            "L_mode": mode,
                            "grid_family": fam,
                            "baseline": baseline,
                            "quantity": "N87_minus_T37_of_MaxR_minus_baseline",
                            "T37_delta": float(np.mean(tt)),
                            "N87_delta": float(np.mean(tn)),
                            "cross_material_delta": float(np.mean(tn) - np.mean(tt)),
                            "ci95_low": float(lo),
                            "ci95_high": float(hi),
                            "n_T37": len(tt),
                            "n_N87": len(tn),
                        }
                    )
        csv_write(out / "transfer_interaction.csv", transfer)

    # Descriptive means by excitation and by irregular seed.
    exc = []
    for (mat, mode, grid, method, typ), data in groups_iter(
        aucrows, ("material", "L_mode", "grid", "method", "excitation_type")
    ):
        exc.append(
            {
                "material": mat,
                "L_mode": mode,
                "grid": grid,
                "method": method,
                "excitation_type": typ,
                "n": len(data),
                "mean_high_error_auc": float(np.mean([r["high_error_auc"] for r in data])),
            }
        )
    csv_write(out / "by_excitation.csv", exc)

    # Same curves/material in each L-mode/grid are compared exactly.
    assert len(aucmap) == len(aucrows), "Duplicated AUC sample key"
    report = []
    report.append("MAGNET UNIFORM vs FOUR IRREGULAR INITIAL GRIDS — FROZEN T37 TARGET")
    report.append("Target: W_high=integral w(B) H dB; Bcrit=%.16g T" % FROZEN_BCRIT_T)
    report.append(
        f"Materials: {mats}; test curves per material: {len(selected_ids[mats[0]])}; "
        f"initial observed knots: 9; requested midpoints: {args.max_budget}"
    )
    report.append(
        "Each irregular grid pattern is identical across curves and materials; NO tuning to outcomes."
    )
    report.append(
        "Per_grid = calibration-only q for each grid; fixed_global = shared cal-only dense-speed 95% quantile."
    )
    report.append(
        "Split may involve one physical source_id per material; curves not independent physical cores."
    )
    report.append(
        "N87 is ALREADY INSPECTED and the irregular ablation is EXPLORATORY, not untouched confirmatory."
    )
    report.append(
        "All numbers for leading-radius are heuristics; only safe bounds are conditional on true speed bound."
    )
    report.append(
        "Numerical v1.1: fixed data-independent 1-Lipschitz G table; visible-only feasibility checks."
    )
    report.append(
        "See summary.csv for frequency of L feasibility repairs; these do NOT imply physical path coverage."
    )
    for mat in mats:
        report.append("\nMATERIAL " + mat)
        report.append("  L calibration q_g for each grid: see run_manifest.json")
        for mode in modes:
            for fam in ("uniform", "irregular_mean"):
                scores = {}
                for method in args.methods:
                    ids = selected_ids[mat]
                    active_grids = (
                        ["uniform"] if fam == "uniform" else [g for g in grids if g != "uniform"]
                    )
                    scores[method] = float(
                        np.mean(
                            [
                                np.mean(
                                    [
                                        aucmap[(mat, mode, mid, g, method)]["high_error_auc"]
                                        for g in active_grids
                                    ]
                                )
                                for mid in ids
                            ]
                        )
                    )
                report.append(
                    f"  {mode} / {fam}: "
                    + ", ".join(
                        f"{k}={v:.5f}" for k, v in sorted(scores.items(), key=lambda x: x[1])
                    )
                )
        for mode in modes:
            r = [
                x
                for x in contrast
                if x["material"] == mat
                and x["L_mode"] == mode
                and "vs_quad_hermite" in x["comparison"]
            ]
            if r:
                z = r[0]
                report.append(
                    f"  GRID-INTERACTION, MaxR-vs-Quad / {mode}: "
                    f"delta={z['delta']:+.5f} CI95=[{z['ci95_low']:+.5f},{z['ci95_high']:+.5f}]"
                )
    report.append("\nNEW: FOUR-KNOT SIGNED AREA TIMES CDE/FUNCTIONAL SENSITIVITY")
    report.append("In raw (B,H): local c=-w(Bmid); in Y=(G(B),H): exact area coefficient c=-1.")
    report.append(
        "All policies evaluated by unchanged observed-chord estimator and SAME true dense target."
    )
    report.append(
        "Negative paired AUC difference favors the named Lie-area method over frozen QuadHermite."
    )
    for r in lie_paired:
        report.append(
            f"  {r['material']} / {r['L_mode']} / {r['grid_family']} / "
            f"{r['comparison']}: {r['delta']:+.5g}, "
            f"CI95=[{r['ci95_low']:+.5g}, {r['ci95_high']:+.5g}]"
        )
    if transfer:
        report.append(
            "\nCROSS-MATERIAL DESCRIPTIVE TRANSFER (N87 minus T37), 95% grouped bootstrap:"
        )
        for r in transfer:
            if r["baseline"] in ("quad_hermite", "max_area", "weighted_gap") and r[
                "grid_family"
            ] in ("uniform", "irregular_mean"):
                report.append(
                    f"  {r['L_mode']} / {r['grid_family']} / vs_{r['baseline']}: "
                    f"T37={r['T37_delta']:+.5f}, N87={r['N87_delta']:+.5f}, "
                    f"N87-T37={r['cross_material_delta']:+.5f} "
                    f"CI95=[{r['ci95_low']:+.5f},{r['ci95_high']:+.5f}]"
                )
    report.append(
        "These differences mix material, excitation and operating-condition distributions, NOT causal effects."
    )
    (out / "REPORT.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Compare methods and grid families on the same scale, separate by material.
        for mat in mats:
            fig, ax = plt.subplots(figsize=(10, 5))
            for mode in modes:
                for method in ("max_r_high", "max_area", "weighted_gap", "longest", "quad_hermite"):
                    rr = [
                        r
                        for r in summary
                        if r["material"] == mat and r["L_mode"] == mode and r["method"] == method
                    ]
                    um = next(r["high_error_auc"] for r in rr if r["grid"] == "uniform")
                    av = np.mean([r["high_error_auc"] for r in rr if r["grid"] != "uniform"])
                    ax.plot([0, 1], [um, av], marker="o", label=mode + "/" + method)
            ax.set_xticks([0, 1], ["uniform", "irregular mean"])
            ax.set_ylabel("Normalized high-flux Error-AUC")
            ax.set_title(mat + " — grid-only ablation")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(out / f"grid_effect_{mat}.png", dpi=150)
            plt.close(fig)
        # Actual recovery curves, not only AUC; individual plot per mode/material.
        for mat in mats:
            for mode in modes:
                fig, ax = plt.subplots(figsize=(9, 5))
                for method in ("max_r_high", "max_area", "weighted_gap", "longest", "quad_hermite"):
                    for fam, gg in [
                        ("uniform", ["uniform"]),
                        ("irregular_mean", [g for g in grids if g != "uniform"]),
                    ]:
                        rr = [
                            r
                            for r in error_curves
                            if r["material"] == mat
                            and r["L_mode"] == mode
                            and r["method"] == method
                            and r["grid"] in gg
                        ]
                        bs = range(args.max_budget + 1)
                        means = []
                        for b in bs:
                            vals = [r["high_error_mean"] for r in rr if r["budget"] == b]
                            means.append(float(np.mean(vals)))
                        ax.plot(
                            list(bs),
                            means,
                            label=method + " / " + fam,
                            linestyle="-" if fam == "uniform" else "--",
                        )
                ax.set(
                    xlabel="Additional midpoint observations",
                    ylabel="Normalized high-flux error",
                    title=f"{mat}, {mode}: uniform vs irregular mean",
                )
                ax.legend(ncol=2, fontsize=7)
                ax.grid(alpha=0.25)
                fig.tight_layout()
                fig.savefig(out / f"error_curves_{mat}_{mode}.png", dpi=150)
                plt.close(fig)
        # Focused graphic: the new hypotheses vs strong frozen Hermite.
        for mat in mats:
            for mode in modes:
                fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
                for ax, (family, gridset) in zip(
                    axes,
                    [
                        ("uniform", ["uniform"]),
                        ("irregular_mean", [g for g in grids if g != "uniform"]),
                    ],
                ):
                    for method in (
                        "quad_hermite",
                        "lie4_raw_local",
                        "lie4_y_local",
                        "lie4_y_global",
                        "hermite_signed_global",
                    ):
                        numbers = []
                        for b in range(args.max_budget + 1):
                            vals = [
                                r["high_error_mean"]
                                for r in error_curves
                                if r["material"] == mat
                                and r["L_mode"] == mode
                                and r["method"] == method
                                and r["grid"] in gridset
                                and r["budget"] == b
                            ]
                            numbers.append(float(np.mean(vals)))
                        ax.plot(range(args.max_budget + 1), numbers, label=method)
                    ax.set(title=family, xlabel="Number of extra midpoint observations")
                    ax.grid(alpha=0.22)
                axes[0].set_ylabel("Mean normalized high-flux error")
                axes[-1].legend(fontsize=7)
                fig.suptitle(f"{mat} {mode}: 4-knot Lie-area vs frozen Hermite")
                fig.tight_layout()
                fig.savefig(out / f"lie_error_curves_{mat}_{mode}.png", dpi=150)
                plt.close(fig)
    except ImportError:
        pass


def group_bootstrap_means(values, groups, rng, reps):
    unique, enc = np.unique(groups, return_inverse=True)
    sums = np.bincount(enc, weights=values, minlength=len(unique))
    ns = np.bincount(enc, minlength=len(unique))
    draws = rng.integers(len(unique), size=(reps, len(unique)))
    return np.sum(sums[draws], axis=1) / np.sum(ns[draws], axis=1)


def groups_iter(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[key] for key in keys)].append(r)
    for key in sorted(groups):
        yield key, groups[key]


def save_json_atomic(path: Path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False))
    os.replace(temp, path)


def summarize_signed(out: Path, rows: list[dict]):
    # Important: this is a DIAGNOSTIC, not a pre-query selection criterion.
    csv_write(out / "signed_defects_initial.csv", rows)
    summary = []
    for (mat, grid), data in groups_iter(rows, ("material", "grid")):
        truth = np.array([r["true_error"] for r in data], float)
        for predictor in ("lie4_raw", "lie4_y", "hermite"):
            pred = np.array([r[predictor] for r in data], float)
            mask = np.abs(truth) > max(1e-15, np.quantile(np.abs(truth), 0.10))
            summary.append(
                {
                    "material": mat,
                    "grid": grid,
                    "method": predictor,
                    "n_gaps": len(data),
                    "signed_mae": float(np.mean(np.abs(pred - truth))),
                    "signed_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
                    "sign_accuracy_on_nontrivial_gaps": float(
                        np.mean(np.sign(pred[mask]) == np.sign(truth[mask]))
                    )
                    if np.any(mask)
                    else float("nan"),
                    "pearson": float(np.corrcoef(pred, truth)[0, 1])
                    if np.std(pred) > 0 and np.std(truth) > 0
                    else float("nan"),
                }
            )
    csv_write(out / "signed_defect_summary.csv", summary)
    totals = []
    for (mat, grid, mid), data in groups_iter(rows, ("material", "grid", "measurement_id")):
        truth = float(sum(r["true_error"] for r in data))
        obs = {
            "material": mat,
            "grid": grid,
            "measurement_id": mid,
            "condition_group": data[0]["condition_group"],
            "true_total_signed_error": truth,
            "chord_abs_error": abs(truth),
        }
        for predictor in ("lie4_raw", "lie4_y", "hermite"):
            predicted = float(sum(r[predictor] for r in data))
            obs[predictor + "_predicted_total"] = predicted
            obs[predictor + "_corrected_abs_error"] = abs(truth - predicted)
        totals.append(obs)
    csv_write(out / "signed_total_per_curve.csv", totals)
    total_summary = []
    for (mat, grid), data in groups_iter(totals, ("material", "grid")):
        for predictor in ("lie4_raw", "lie4_y", "hermite"):
            total_summary.append(
                {
                    "material": mat,
                    "grid": grid,
                    "method": predictor,
                    "n_curves": len(data),
                    "mean_abs_error_before": float(np.mean([r["chord_abs_error"] for r in data])),
                    "mean_abs_error_if_signed_corrected": float(
                        np.mean([r[predictor + "_corrected_abs_error"] for r in data])
                    ),
                    "fraction_curves_improved": float(
                        np.mean(
                            [
                                r[predictor + "_corrected_abs_error"] < r["chord_abs_error"]
                                for r in data
                            ]
                        )
                    ),
                }
            )
    csv_write(out / "signed_total_summary.csv", total_summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py magnet")
    p.add_argument(
        "--suite",
        choices=["grid", "lie"],
        default="grid",
        help="Eight report methods, or all twelve including Lie",
    )
    p.add_argument(
        "--prepared", type=Path, help="Read T37/ and N87/ with NPZ and split manifests here"
    )
    p.add_argument("--data-dir", default="data/magnet")
    p.add_argument("--scalar", default=None)
    p.add_argument("--out", default="outputs/magnet")
    p.add_argument("--materials", nargs="+", choices=["T37", "N87"], default=["T37", "N87"])
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--n-calib", type=int, default=1200)
    p.add_argument("--scale-count", type=int, default=300)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--init-gaps", type=int, default=8, help="Fixed at 8 for faithful 9 initial observations"
    )
    p.add_argument("--max-budget", type=int, default=32)
    p.add_argument(
        "--max-test", type=int, default=0, help="Smoke: use first N from fixed 500 test ID split"
    )
    p.add_argument("--l-modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument(
        "--skip-prepare", action="store_true", help="Only if split NPZ+manifest already exist"
    )
    args = p.parse_args(argv)
    args.methods = METHODS if args.suite == "lie" else FROZEN_METHODS
    if args.init_gaps != 8:
        p.error("Frozen experiment requires --init-gaps 8")
    if args.max_budget < 1 or args.max_budget > 128:
        p.error("Budget must be 1..128")
    if args.n_test < 1 or args.n_calib <= args.scale_count or args.scale_count < 1:
        p.error("Need n_test>=1, n_calib>scale-count>0")
    if args.max_test < 0 or args.workers < 1 or args.bootstrap < 100:
        p.error("max-test>=0, workers>=1, bootstrap>=100 required")
    if len(args.materials) != len(set(args.materials)):
        p.error("Duplicate material names")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.scalar = args.scalar or str(Path(args.data_dir) / "scalar-full.parquet")
    grids = initial_grids()
    prepped = {}
    fingerprints = {}
    cdata = {}
    # Prepare and validate BOTH materials before running ANY acquisition.
    for mat in args.materials:
        matdir = (args.prepared or out / "data") / mat
        if not args.prepared:
            matdir.mkdir(parents=True, exist_ok=True)
        a = SimpleNamespace(**vars(args))
        a.material = mat
        if args.skip_prepare or args.prepared:
            testfile = matdir / f"{mat}_heldout_test.npz"
            calfile = matdir / f"{mat}_calibration.npz"
            mf = matdir / "split_manifest.json"
            if not (testfile.is_file() and calfile.is_file() and mf.is_file()):
                raise FileNotFoundError(f"Missing prepared split at {matdir}")
            manifest = json.loads(mf.read_text())
        else:
            print("PREPARING", mat, flush=True)
            testfile, calfile, manifest = extract(a, matdir)
        tests = load_prepared(testfile)
        cal = load_prepared(calfile)
        if set(tests["measurement_id"]) & set(cal["measurement_id"]):
            raise AssertionError(mat + " train/test ID overlap")
        if set(tests["condition_group"]) & set(cal["condition_group"]):
            raise AssertionError(mat + " condition group overlap")
        if len(tests["B"]) < args.n_test or len(cal["B"]) < args.n_calib:
            raise ValueError(f"Insufficient data in {mat} prepared files")
        fingerprints[mat] = {
            "test_sha256": file_sha256(testfile),
            "calibration_sha256": file_sha256(calfile),
            "split_manifest": manifest,
        }
        prepped[mat] = tests
        cdata[mat] = calibration_for_grids(cal, a, grids)
    n = min(args.max_test or args.n_test, args.n_test)
    code_files = ("experiment.py", "methods.py", "core.py", "prepare.py", "lie_area.py")
    code_fingerprints = {k: file_sha256(Path(__file__).parent / k) for k in code_files}
    config = {
        "version": VERSION,
        "materials": args.materials,
        "seed": args.seed,
        "grid_knots": grids,
        "n_test": args.n_test,
        "n_calib": args.n_calib,
        "max_test": args.max_test,
        "max_budget": args.max_budget,
        "alpha": args.alpha,
        "scale_count": args.scale_count,
        "l_modes": args.l_modes,
        "frozen_Bcrit_T": FROZEN_BCRIT_T,
        "methods": args.methods,
        "code_sha256": code_fingerprints,
        "input_fingerprints": fingerprints,
        "calibration": cdata,
        "bootstrap": args.bootstrap,
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["run_signature"] = signature
    configfile = out / "run_manifest.json"
    if configfile.is_file():
        old = json.loads(configfile.read_text())
        if old != json.loads(json.dumps(config)):
            raise RuntimeError(
                "Output directory contains incompatible configuration. "
                "Use a NEW --out or identical settings and code."
            )
    else:
        save_json_atomic(configfile, config)
    save_json_atomic(
        out / "grid_manifest.json",
        {
            "grid_knots": grids,
            "jitter_integer_range": [-32, 32],
            "grid_seeds": GRID_SEEDS,
            "shared_across_materials": True,
            "n_original_knots": 9,
        },
    )
    print(
        "\nFIXED EXPERIMENT:",
        n,
        "curves per material;",
        len(grids),
        "grids;",
        len(args.l_modes),
        "L modes;",
        len(args.methods),
        "policies",
        flush=True,
    )
    for mat in args.materials:
        print(
            f"  {mat}: q_uniform={cdata[mat]['q_per_grid']['uniform']:.5g}, "
            f"global_L={cdata[mat]['global_L']:.5g}, Bscale={cdata[mat]['bscale']:.5g}",
            flush=True,
        )
    for name, knots in grids.items():
        print("  GRID", name, knots, flush=True)
    progressdir = out / "progress"
    progressdir.mkdir(exist_ok=True)
    payloads = []
    cached = []
    for mat in args.materials:
        for i in range(n):
            d = prepped[mat]
            meta = {
                k: str(d[k][i])
                for k in ("measurement_id", "condition_group", "source_id", "excitation_type")
            }
            cp = progressdir / mat / f"{i:05d}.json"
            if cp.is_file():
                obj = json.loads(cp.read_text())
                if (
                    obj["run_signature"] != signature
                    or obj["measurement_id"] != meta["measurement_id"]
                ):
                    raise RuntimeError("Wrong cached result at " + str(cp))
                cached.append(obj)
            else:
                payloads.append(
                    (
                        mat,
                        i,
                        d["B"][i],
                        d["H"][i],
                        meta,
                        cdata[mat],
                        grids,
                        tuple(args.l_modes),
                        args.max_budget,
                        args.seed,
                        signature,
                        args.methods,
                    )
                )
    print(
        f"Cached {len(cached)}/{n * len(args.materials)} curves. Computing {len(payloads)}.",
        flush=True,
    )
    failures = []
    errorsdir = out / "progress_errors"

    def save_success(obj, mat, j):
        cp = progressdir / mat / f"{j:05d}.json"
        cp.parent.mkdir(parents=True, exist_ok=True)
        save_json_atomic(cp, obj)
        cached.append(obj)
        error_path = errorsdir / mat / f"{j:05d}.json"
        if error_path.is_file():
            error_path.unlink()

    def save_failure(mat, j, exc):
        err = {
            "material": mat,
            "example_index": j,
            "run_signature": signature,
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        path = errorsdir / mat / f"{j:05d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json_atomic(path, err)
        failures.append(err)
        print(
            f"FAILED {mat} #{j}: {type(exc).__name__}: {exc}. Continuing; details in {path}",
            flush=True,
        )

    if args.workers == 1:
        for i, payload in enumerate(payloads, 1):
            mat, j = payload[0], payload[1]
            try:
                save_success(run_example(payload), mat, j)
            except Exception as exc:
                save_failure(mat, j, exc)
            if i % 10 == 0 or i == len(payloads):
                print(f"Processed {i}/{len(payloads)} curves; failures={len(failures)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_example, p): (p[0], p[1]) for p in payloads}
            for i, f in enumerate(as_completed(futures), 1):
                mat, j = futures[f]
                try:
                    save_success(f.result(), mat, j)
                except Exception as exc:
                    save_failure(mat, j, exc)
                if i % 10 == 0 or i == len(payloads):
                    print(
                        f"Processed {i}/{len(payloads)} curves; failures={len(failures)}",
                        flush=True,
                    )
    if failures:
        save_json_atomic(
            out / "INCOMPLETE_RUN.json",
            {
                "run_signature": signature,
                "expected_curves": n * len(args.materials),
                "completed_curves": len(cached),
                "failed_curves": len(failures),
                "failures": [
                    {
                        "material": x["material"],
                        "example_index": x["example_index"],
                        "type": x["exception_type"],
                        "message": x["message"],
                    }
                    for x in failures
                ],
            },
        )
        raise SystemExit(
            f"INCOMPLETE: {len(failures)} curves failed. "
            f"Successful curves are cached; rerunning will retry failed curves. "
            f"See {errorsdir} and INCOMPLETE_RUN.json"
        )
    if len(cached) != n * len(args.materials):
        raise RuntimeError("Unexpected number of completed test curves")
    (out / "INCOMPLETE_RUN.json").unlink(missing_ok=True)
    # Sorted aggregation, independent of worker completion order.
    aucrows = []
    checks = []
    diagnostics = []
    signed_areas = []
    for mat in args.materials:
        for i in range(n):
            payload = json.loads((progressdir / mat / f"{i:05d}.json").read_text())
            aucrows.extend(payload["auc"])
            checks.extend(payload["checkpoints"])
            diagnostics.extend(payload["diagnostics"])
        signed_areas.extend(payload["signed_areas"])
    expected = n * len(args.materials) * len(grids) * len(args.l_modes) * len(args.methods)
    if len(aucrows) != expected:
        raise AssertionError(f"Expected {expected} AUC rows, got {len(aucrows)}")
    summarize(args, out, grids, aucrows, checks, diagnostics)
    if signed_areas:
        summarize_signed(out, signed_areas)
    print(f"\nDONE. Full report: {out}/REPORT.txt", flush=True)
