"""Recompute report tables from stored measurements. No fitting or test-time optimization."""

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from ncde.active.statistics import GLOBAL, LOCAL, paired
from ncde.analysis.slopes import slopes

MODELS = [("dense", "linear"), ("dense", "cubic"), ("mixed", "linear"), ("mixed", "cubic")]
GROUP = ["mode", "interp"]
FIRST = "joint_multiclass longest joint_fixed box_fixed joint_current max_area gp_variance uniform random max_sensitivity".split()
METHODS = [
    "longest",
    "max_area",
    "joint_fixed",
    "joint_current",
    LOCAL,
    GLOBAL,
    "max_sensitivity",
    "hermite_direct",
    "hermite_area_c",
    "lie4_c",
    "random",
]
MAGNET = "quad_hermite weighted_curvature max_safe_high max_area max_r_high weighted_gap longest random".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_active(folder, check, bootstrap):
    frames = pd.read_csv(folder / "per_sample_auc.csv")
    keys = GROUP + ["policy"]
    require(
        len(frames) == 34000 and not frames.duplicated(keys + ["seed", "sample"]).any(),
        "Active sample keys",
    )
    require(
        set(frames.seed) == {0}
        and frames["sample"].nunique() == 500
        and frames.groupby(keys).size().eq(500).all(),
        "Expected the same 500 paths and seed 0",
    )
    agg = frames.groupby(keys).agg(
        mean_auc=("nll_auc", "mean"),
        mean_dense_kl_auc=("dense_kl_auc", "mean"),
        final_acc=("final_accuracy", "mean"),
        final_nll=("final_nll", "mean"),
    )
    ref = pd.read_csv(folder / "summary_auc.csv").set_index(keys).sort_index()
    require(ref.index.equals(agg.index) and len(agg) == 68, "Expected 4 models and 17 policies")
    np.testing.assert_allclose(agg, ref[agg.columns], rtol=0, atol=1e-10)
    curves = pd.read_csv(folder / "summary_curves.csv").sort_values(keys + ["extra"])
    require(len(curves) == 68 * 9 and curves.n.eq(500).all(), "Incomplete active curves")
    for col, name in [("nll", "mean_auc"), ("dense_kl", "mean_dense_kl_auc")]:
        table = curves.pivot(index=keys, columns="extra", values=col)
        require(
            list(table.columns) == list(range(9)) and table.index.equals(agg.index),
            "Wrong query budget",
        )
        np.testing.assert_allclose(np.trapezoid(table, axis=1) / 8, agg[name], atol=1e-10, rtol=0)
    check("active-all-nll", agg.mean_auc.unstack().loc[MODELS, METHODS].T, 0.0005)
    stats = paired(frames) if bootstrap else pd.read_csv(folder / "active_paired_statistics.csv")
    for row in stats.itertuples():
        s = agg.loc[(row.mode, row.interp)]
        col = "mean_auc" if row.metric == "nll_auc" else "mean_dense_kl_auc"
        np.testing.assert_allclose(
            s.loc[row.policy, col] - s.loc[row.reference, col], row.delta, atol=1e-12
        )
    ci = stats.query("metric=='nll_auc'").set_index(GROUP + ["policy", "reference"])
    pairs = (
        [(*m, GLOBAL, "longest") for m in MODELS[:3]]
        + [(*MODELS[2], LOCAL, "max_area")]
        + [(*MODELS[3], LOCAL, b) for b in ("longest", "max_area", "joint_fixed")]
    )
    check("active-ci-nll-auc", ci.loc[pairs, ["delta", "ci_low", "ci_high"]], 0.0005)


def verify_profiles(root, check):
    h = root / "hotspots"

    def irregular(file):
        return (
            pd.read_csv(file).query("nobs==17 and regime=='irregular'").set_index(GROUP).loc[MODELS]
        )

    hot = pd.read_csv(h / "top3_nonlinear_summary.csv").query("nobs==17")
    require(hot.n.eq(144).all(), "Missing hotspot profiles")
    hot = hot.pivot(index=["regime"] + GROUP, columns="ranker", values="mean_local_effect_share")
    order = [(regime, *model) for regime in ("irregular", "uniform") for model in MODELS]
    check("hotspots-top3", 100 * hot.loc[order, ["H", "C", "longest", "random"]], 0.05)
    a = irregular(h / "hotspot_summary.csv")
    b = irregular(h / "time_corr/time_correlations_summary.csv")
    early = irregular(h / "time_corr/topk_location_summary.csv").query(
        "ranker=='C' and region=='early'"
    )
    cases = irregular(h / "all_cases.csv")
    np.testing.assert_allclose(
        cases.groupby(level=GROUP).top3_local_effect_share.mean().loc[MODELS],
        hot.loc["irregular"].loc[MODELS, "H"],
    )
    check(
        "hotspots-correlations",
        np.c_[
            b.rho_C_length,
            b.rho_H_length,
            b.rho_time_H,
            b.partial_rho_time_H_given_length,
            a.top3_overlap_longest,
        ],
        [0.0005] * 4 + [0.005],
    )
    check(
        "ci-time",
        np.c_[
            b.rho_time_C,
            b.rho_time_abs_c01,
            b.rho_time_abs_c02,
            b.rho_time_abs_c12,
            early.fraction * 100,
        ],
        [0.0005] * 4 + [0.05],
    )
    intervals = pd.read_csv(root / "sensitivity/intervals.csv").query(
        "nobs==17 and regime=='irregular'"
    )
    require(set(intervals.pair_mode) == {"shared"}, "Expected shared class pairs")
    factors = slopes(intervals).set_index(GROUP).loc[MODELS]
    require(factors.cases.eq(144).all(), "Missing sensitivity profiles")
    check("ci-factor-slopes", factors[["C", "lambda_norm", "bracket_fro", "alignment"]], 0.0005)
    check("bracket-decomposition", factors[["bracket_fro", "S", "zeta"]], 0.0005)


def verify_robustness(root, check):
    history = pd.read_csv(root / "epsilon/loss_check.csv")
    np.testing.assert_allclose(
        history.train_loss, 0.5 * (history.train_ce_clean + history.train_ce_aug), atol=1e-7, rtol=0
    )
    eps = (
        pd.read_csv(root / "epsilon/summary_all_models.csv")
        .query('seed==0 and eps==0.2 and regime=="irregular"')
        .set_index(["rho", "arch", "arm"])
    )
    require(eps.samples.eq(500).all() and eps.obs.eq(9).all(), "Incorrect attack experiment")
    rows = []
    for rho in [0.25, 1.25]:
        for arch in ["original", "no_endpoint"]:
            m = eps.loc[
                [(rho, arch, k) for k in ["baseline", "random", "bracket"]],
                ["clean_acc", "empirical_robust_acc"],
            ]
            rows.append([rho, *m.to_numpy().flatten() * 100])
    check("legacy-robustness", rows, [0.005] + [0.05] * 6)
    for branch in ["clean", "bracket_select5", "random_full", "pretrained"]:
        folder = root / "robust" / branch
        df = pd.read_csv(folder / "audit.csv")
        require(
            not df.duplicated(["test_id", "eps"]).any()
            and len(df) == 3000
            and df.test_id.nunique() == 500,
            "Incomplete audit",
        )
        m = df.groupby("eps").agg(
            clean_accuracy=("clean_correct", "mean"),
            empirical_robust_accuracy=("empirical_robust_correct", "mean"),
            rk4_ibp_class_invariance=("rk4_ibp_robust", "mean"),
            continuum_conditional_class_invariance=("analytic_sufficient", "mean"),
        )
        ref = pd.read_csv(folder / "robust_summary.csv").set_index("eps")
        np.testing.assert_allclose(m, ref.loc[m.index, m.columns], rtol=0, atol=1e-10)


def verify_bounds(root):
    data = pd.read_csv(root / "coverage/all_per_sample.csv")
    group = ["nobs", "method"]
    require(
        len(data) == 1280 and not data.duplicated(group + ["sample_id"]).any(),
        "Unexpected speed audit size",
    )
    data["error"] = data.dense_margin_top2 - data.reference_margin_top2
    agg = data.groupby(group).agg(
        radius=("R_top2", "mean"),
        sigma=("error", "std"),
        coverage=("dense_top2_coverage", "mean"),
        speed=("speed_all", "mean"),
    )
    ref = pd.read_csv(root / "coverage/real_tightness_computed.csv").set_index(group).loc[agg.index]
    np.testing.assert_allclose(
        agg[["radius", "coverage", "speed"]],
        ref[["mean_R", "coverage", "speed_coverage"]],
        atol=1e-9,
    )
    positive = agg.index.get_level_values("method") != "secant"
    np.testing.assert_allclose(
        (agg.sigma / (2 * agg.radius))[positive], ref.real_tightness_std[positive], rtol=1e-8
    )
    data = pd.read_csv(root / "diagnostics/all_per_sample.csv")
    require(
        len(data) == 1760 and not data.duplicated(group + ["sample"]).any(),
        "Unexpected acceleration audit size",
    )
    data["error"] = data.dense_margin - data.linear_margin
    g = data.groupby(group)
    agg = g.agg(
        mean_R=("R", "mean"), dense_coverage=("dense_coverage", "mean"), sigma=("error", "std")
    )
    ref = pd.read_csv(root / "diagnostics/certificate_summary.csv").set_index(group).loc[agg.index]
    np.testing.assert_allclose(
        agg[["mean_R", "dense_coverage"]], ref[["mean_R", "dense_coverage"]], rtol=1e-9
    )
    tight = (
        pd.read_csv(root / "diagnostics/real_data_tightness.csv").set_index(group).loc[agg.index]
    )
    np.testing.assert_allclose(
        agg.sigma / (2 * agg.mean_R), tight.real_data_tightness_std, rtol=1e-9
    )


def verify_magnet(path, check):
    table = pd.read_csv(path).query("L_mode=='per_grid' and method in @MAGNET")
    require(
        len(table) == 80 and table.n.eq(500).all(),
        "Expected two materials, five grids and 500 traces",
    )
    columns = []
    for mat in ("T37", "N87"):
        pivot = (
            table[table.material == mat]
            .pivot(index="method", columns="grid", values="high_error_auc")
            .loc[MAGNET]
        )
        require(pivot.shape == (8, 5) and pivot.notna().all().all(), "Missing MagNet cells")
        columns.extend([pivot.uniform, pivot.drop(columns="uniform").mean(axis=1)])
    check("magnet-active", np.column_stack(columns), 0.00005)


def verify(root, *, bootstrap=True, magnet=None, active=None):
    tables = json.loads((root / "tables.json").read_text())
    rows = []

    def check(name, measurements, tolerance):
        expected = np.array(tables[name])
        got = np.asarray(measurements, float)
        require(got.shape == expected.shape and np.isfinite(got).all(), f"Invalid table {name}")
        for (i, j), value in np.ndenumerate(got):
            tol = np.broadcast_to(tolerance, got.shape)[i, j]
            unit = Decimal(1).scaleb(round(np.log10(2 * tol)))
            raw = Decimal(format(value, ".14g"))
            target = Decimal(str(expected[i, j]))
            rounded = raw.quantize(unit, rounding=ROUND_HALF_UP)
            intermediate = raw.quantize(unit / 10, rounding=ROUND_HALF_UP)
            if rounded == target:
                status = "match"
            elif intermediate.quantize(unit, rounding=ROUND_HALF_UP) == target:
                status = "rounding"
            else:
                status = "mismatch"
            rows.append(
                dict(
                    table=name,
                    row=i + 1,
                    column=j + 1,
                    report=expected[i, j],
                    measured=value,
                    status=status,
                )
            )

    first = pd.read_csv(root / "first/summary.csv").set_index("policy").loc[FIRST]
    curves = pd.read_csv(root / "first/curves.csv")
    require(curves.n.eq(500).all(), "Expected 500 trajectories per first-experiment policy")
    for col, name in [
        ("dense_KL", "dense_KL_AUC"),
        ("accuracy", "correct_AUC"),
        ("nll", "nll_AUC"),
    ]:
        table = curves.pivot(index="policy", columns="budget", values=col).loc[FIRST]
        budgets = table.columns.to_numpy()
        require(list(budgets) == [0, 1, 2, 4, 8, 12, 16], "Incorrect first-experiment budgets")
        np.testing.assert_allclose(
            np.trapezoid(table, x=budgets, axis=1) / 16, first[name], rtol=0, atol=1e-10
        )
        if col == "accuracy":
            np.testing.assert_allclose(table[16], first.final_accuracy)
    check(
        "character-active",
        first[["dense_KL_AUC", "nll_AUC", "correct_AUC", "final_accuracy"]] * [1, 1, 100, 100],
        [0.0005, 0.0005, 0.005, 0.05],
    )
    verify_active(active or root / "active", check, bootstrap)
    verify_profiles(root, check)
    verify_robustness(root, check)
    verify_bounds(root)
    if magnet:
        verify_magnet(magnet, check)
    else:
        for (i, j), value in np.ndenumerate(tables["magnet-active"]):
            rows.append(
                dict(
                    table="magnet-active",
                    row=i + 1,
                    column=j + 1,
                    report=value,
                    measured=np.nan,
                    status="missing",
                )
            )
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py verify")
    p.add_argument("--reference", type=Path, default=Path("reference"))
    p.add_argument(
        "--active-dir",
        type=Path,
        help="New frozen seed-0 aggregate output, with all four models and all 17 policies",
    )
    p.add_argument("--magnet-summary", type=Path, help="MagNet summary.csv")
    p.add_argument("--out", type=Path, default=Path("outputs/verification.csv"))
    p.add_argument(
        "--require-all",
        action="store_true",
        help="Fail on missing tables and rounding differences too",
    )
    p.add_argument(
        "--replay",
        type=int,
        metavar="N",
        help="Recompute N pre-attack predictions for each of three archived checkpoints on CPU",
    )
    a = p.parse_args(argv)
    df = verify(a.reference, magnet=a.magnet_summary, active=a.active_dir)
    print(pd.crosstab(df.table, df.status).to_string())
    print(
        "L and M aggregates verified. MagNet requires --magnet-summary."
        if a.magnet_summary is None
        else "L and M aggregates verified."
    )
    a.out.parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.out, index=False)
    if a.replay is not None:
        from ncde.replay import replay

        predictions = replay(a.reference, a.replay)
        predictions.to_csv(a.out.with_name(a.out.stem + "_predictions.csv"), index=False)
        errors = (predictions.prediction != predictions.saved).sum()
        delta = predictions.abs_nll_diff.max()
        print(f"Class mismatches {errors} / {len(predictions)}, max |ΔNLL| {delta:.7g}")
        require(errors == 0 and delta < 1e-4, "Prediction mismatch")
    if (df.status == "mismatch").any() or (a.require_all and (df.status != "match").any()):
        raise SystemExit(1)
