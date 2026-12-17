#!/usr/bin/env python3
"""DENSE-ONLY Neural CDE training and 3D active observation evaluation.

Train and select the checkpoint using ONLY original dense paths and dense NLL.
During retrospective querying, the dense path is the environment, never an
acquisition input. The primary metric is KL(P_dense || P_sparse) vs budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from ncde.active.dense_training import evaluate_dense, train_dense_only
from ncde.active.diagnostics import solver_check, sparse_headroom
from ncde.active.methods import FIRST_POLICIES as POLICIES
from ncde.active.methods import first_query, pair_logits
from ncde.bounds.speed import Bounds3D, dense_coverage
from ncde.bounds.support import (
    Certificate3D,
    InfeasibleSkeleton,
    Skeleton,
    inherited_limits,
)
from ncde.data import dense_slope, init_indices, load_data, load_synthetic
from ncde.model import NeuralCDE
from ncde.runtime import resolve_device

ROOT = Path.cwd()


@torch.no_grad()
def predict(model, sk):
    return model.integrate(sk.observations.unsqueeze(0))[0]


def metrics(
    cert, sk, original_sk, limits0, fixed_pair, y, dense_prediction, dense_logits, actual_compatible
):
    # Dense reference is used solely in evaluation, NEVER in first_query().
    core = cert.core(sk)
    logits = core.logits
    p_dense = torch.softmax(dense_logits, dim=-1).detach()
    log_p_sparse = torch.log_softmax(logits, dim=-1)
    log_p_dense = torch.log_softmax(dense_logits, dim=-1).detach()
    p_sparse = torch.exp(log_p_sparse)
    # KL(p_dense || p_sparse), meaningful even when accuracy has saturated.
    kl = (p_dense * (log_p_dense - log_p_sparse)).sum().clamp_min(0.0)
    # Jensen-Shannon divergence, bounded by log 2.
    midpoint = (p_dense + p_sparse) / 2
    js = (
        0.5 * (p_dense * (log_p_dense - torch.log(midpoint.clamp_min(1e-12)))).sum()
        + 0.5 * (p_sparse * (log_p_sparse - torch.log(midpoint.clamp_min(1e-12)))).sum()
    )
    prediction = int(logits.argmax())
    val = {
        "correct": int(prediction == y),
        "prediction": prediction,
        "label": y,
        "nll": float(-log_p_sparse[y]),
        "dense_correct": int(dense_prediction == y),
        "dense_nll": float(-log_p_dense[y]),
        "dense_agreement": int(prediction == dense_prediction),
        "dense_KL": float(kl),
        "dense_JS": float(js.clamp_min(0)),
        "dense_margin_l1": float((logits - dense_logits).abs().mean()),
        "dense_probability_L1": float((p_sparse - p_dense).abs().sum()),
        "R_joint_fixed": float("nan"),
        "R_box_fixed": float("nan"),
        "R_joint_current": float("nan"),
        "multiclass_vulnerability": float("nan"),
        "box_over_joint": float("nan"),
        "cert_valid": 0,
        "dense_discrete_compatible": int(actual_compatible),
    }
    L = inherited_limits(original_sk.t_idx, limits0, sk.t_idx)
    try:
        _, z = cert.local(sk, L, fixed_pair)
        val["R_joint_fixed"] = float(z["joint"].sum())
        val["R_box_fixed"] = float(z["box"].sum())
        val["box_over_joint"] = val["R_box_fixed"] / max(val["R_joint_fixed"], 1e-10)
        pair = pair_logits(core)
        if pair == fixed_pair:
            val["R_joint_current"] = val["R_joint_fixed"]
        else:
            _, z2 = cert.local(sk, L, pair)
            val["R_joint_current"] = float(z2["joint"].sum())
        _, mult = cert.multiclass_score(sk, L)
        val["multiclass_vulnerability"] = mult["vulnerability"]
        val["cert_valid"] = 1
    except InfeasibleSkeleton:
        pass
    return val


def run_one(
    model,
    cert,
    data,
    j,
    initial,
    regime,
    reg_mode,
    bound_engine,
    calib,
    policy,
    budgets,
    seed,
    device,
    cache,
    pair_cache,
):
    # Dense test signal exists ONLY here as the acquisition environment.
    path = data.test[j]
    x = torch.as_tensor(path, dtype=torch.float32, device=device)
    ix = init_indices(len(path), initial, regime, seed + j * 701 + initial)
    iid = torch.as_tensor(ix, dtype=torch.long, device=device)
    initial_sk = Skeleton(iid, x[iid], len(path))
    if (j, initial, regime) not in pair_cache:
        pair_cache[(j, initial, regime)] = pair_logits(cert.core(initial_sk))
    fixed_pair = pair_cache[(j, initial, regime)]
    limits = bound_engine.predict(initial_sk, reg_mode, calib)
    test_compatible, gap_cover, needed = dense_coverage(path, ix, limits.detach().cpu().numpy())
    with torch.no_grad():
        if j not in cache:
            cache[j] = model.integrate(x.unsqueeze(0))[0].detach()
    dense_logits = cache[j]
    dense_label = int(dense_logits.argmax())
    rng = np.random.default_rng(seed + j * 11971 + sum(map(ord, policy)))
    records = []
    actions = []
    sk = initial_sk
    fallback_count = 0
    for b in range(max(budgets) + 1):
        if b in budgets:
            result = metrics(
                cert,
                sk,
                initial_sk,
                limits,
                fixed_pair,
                int(data.y_test[j]),
                dense_label,
                dense_logits,
                test_compatible,
            )
            result.update(
                {
                    "sample_id": j,
                    "policy": policy,
                    "regularity": reg_mode,
                    "initial": initial,
                    "regime": regime,
                    "budget": b,
                    "fallback_so_far": fallback_count,
                }
            )
            records.append(result)
        if b == max(budgets):
            break
        nxt, info = first_query(policy, sk, initial_sk, limits, fixed_pair, cert, rng, b)
        if nxt is None:
            break
        fallback_count += int(info.get("fallback", 0))
        actions.append(
            {
                "sample_id": j,
                "policy": policy,
                "regularity": reg_mode,
                "initial": initial,
                "regime": regime,
                "step": b + 1,
                "selected": nxt,
                "fallback": int(info.get("fallback", 0)),
            }
        )
        sk = sk.with_observation(nxt, x[nxt])
    coverage = {
        "sample_id": j,
        "initial": initial,
        "regime": regime,
        "regularity": reg_mode,
        "coverage": int(test_compatible),
        "fraction_gap_covered": gap_cover,
        "median_L": float(limits.median()),
        "max_L": float(limits.max()),
        "max_dense_slope": dense_slope(path),
        "n_gaps": len(ix) - 1,
    }
    return records, actions, coverage


def sample_auc(d: pd.DataFrame, metric: str, policy: str):
    sub = d[d.policy == policy]
    p = sub.pivot(index="sample_id", columns="budget", values=metric)
    pts = np.array(sorted(p.columns), dtype=float)
    if len(pts) < 2 or pts[-1] <= 0:
        raise ValueError("Need multiple budgets and positive max budget")
    if p.isnull().any().any():
        raise RuntimeError(
            "Missing/NaN metric for some policy/sample/budget: " + metric + " " + policy
        )
    return pd.Series(np.trapezoid(p[pts].to_numpy(), x=pts, axis=1) / pts[-1], index=p.index)


def bootstrap_stat(delta, rng, draws=5000):
    d = np.asarray(delta, float)
    n = len(d)
    if not n or not np.isfinite(d).all():
        raise ValueError("Invalid paired differences")
    # Memory-bounded bootstrap, 5000 x 1436 is small enough even on CPU.
    idx = rng.integers(n, size=(draws, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    # Paired sign-flip randomization p-value (symmetric-difference null).
    signs = rng.choice([-1.0, 1.0], size=(draws, n))
    perm = np.abs((d * signs).mean(axis=1))
    p = (1 + int((perm >= abs(d.mean())).sum())) / (draws + 1)
    return float(d.mean()), float(lo), float(hi), float(p)


def analyze(out: Path):
    df = pd.read_csv(out / "per_example.csv")
    rng = np.random.default_rng(91221)
    policy_names = sorted(df.policy.unique())
    metrics = ["dense_KL", "dense_JS", "dense_agreement", "correct", "nll", "dense_margin_l1"]
    summary = []
    comparisons = []
    curves = []
    intervals = []
    for (initial, regime, regularity), g in df.groupby(["initial", "regime", "regularity"]):
        budgets = sorted(g.budget.unique())
        num_examples = g.sample_id.nunique()
        # Check exact matched samples and observation budgets across every policy.
        reference_samples = set(g[g.policy == policy_names[0]].sample_id.unique())
        for policy in policy_names:
            h = g[g.policy == policy]
            if (
                len(h) != num_examples * len(budgets)
                or set(h.sample_id.unique()) != reference_samples
            ):
                raise RuntimeError(
                    f"Incomplete/mismatched cases: {initial}/{regime}/{regularity}/{policy}"
                )
            if h.duplicated(["sample_id", "budget"]).any():
                raise RuntimeError("Duplicate sample/budget " + policy)
            for budget, k in h.groupby("budget"):
                curves.append(
                    dict(
                        initial=initial,
                        regime=regime,
                        regularity=regularity,
                        policy=policy,
                        budget=budget,
                        n=len(k),
                        dense_KL=float(k.dense_KL.mean()),
                        dense_JS=float(k.dense_JS.mean()),
                        accuracy=float(k.correct.mean()),
                        nll=float(k.nll.mean()),
                        dense_agreement=float(k.dense_agreement.mean()),
                        dense_probability_L1=float(k.dense_probability_L1.mean()),
                        dense_reference_accuracy=float(k.dense_correct.mean()),
                        R_joint_fixed_median=float(k.R_joint_fixed.median()),
                        valid_certificate_fraction=float(k.cert_valid.mean()),
                        fallback_fraction=float((k.fallback_so_far > 0).mean()),
                    )
                )
            samples = {metric: sample_auc(g, metric, policy) for metric in metrics}
            # Primary metric: dense KL-AUC. Labels must never influence policy.
            final = h[h.budget == max(budgets)]
            record = dict(
                initial=initial,
                regime=regime,
                regularity=regularity,
                policy=policy,
                n_test=num_examples,
                dense_accuracy_reference=float(final.dense_correct.mean()),
                final_accuracy=float(final.correct.mean()),
                final_dense_KL=float(final.dense_KL.mean()),
                final_dense_agreement=float(final.dense_agreement.mean()),
                final_NLL=float(final.nll.mean()),
                final_macro_F1=float(
                    f1_score(final.label, final.prediction, average="macro", zero_division=0)
                ),
                any_fallback_fraction=float((final.fallback_so_far > 0).mean()),
                dense_L_coverage_fraction=float(final.dense_discrete_compatible.mean()),
            )
            for metric, v in samples.items():
                record[metric + "_AUC"] = float(v.mean())
                boot = v.to_numpy()[rng.integers(len(v), size=(2000, len(v)))].mean(axis=1)
                intervals.append(
                    dict(
                        initial=initial,
                        regime=regime,
                        regularity=regularity,
                        policy=policy,
                        metric=metric + "_AUC",
                        n=len(v),
                        estimate=float(v.mean()),
                        CI95_lo=float(np.quantile(boot, 0.025)),
                        CI95_hi=float(np.quantile(boot, 0.975)),
                    )
                )
            summary.append(record)
        for base in ["joint_multiclass", "joint_fixed"]:
            if base not in policy_names:
                continue
            for metric in metrics:
                av = sample_auc(g, metric, base)
                for policy in policy_names:
                    if policy == base:
                        continue
                    bv = sample_auc(g, metric, policy)
                    paired = pd.concat([av, bv], axis=1, keys=["base", "other"]).dropna()
                    diff = paired["base"] - paired["other"]
                    value, low, high, p = bootstrap_stat(diff.values, rng)
                    comparisons.append(
                        dict(
                            initial=initial,
                            regime=regime,
                            regularity=regularity,
                            metric=metric + "_AUC",
                            reference=base,
                            comparison=policy,
                            n_paired=len(diff),
                            mean_difference=value,
                            CI95_lo=low,
                            CI95_hi=high,
                            sign_flip_p=p,
                            better_direction="lower"
                            if metric not in ("dense_agreement", "correct")
                            else "higher",
                        )
                    )
    result = pd.DataFrame(summary)
    result.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(intervals).to_csv(out / "method_CI.csv", index=False)
    dfcomp = (
        pd.DataFrame(comparisons) if comparisons else pd.DataFrame(columns=["metric", "reference"])
    )
    dfcomp["holm_p"] = np.nan
    if len(dfcomp):
        for _, g in dfcomp.groupby(["initial", "regime", "regularity", "metric", "reference"]):
            order = g.sign_flip_p.sort_values().index
            m = len(order)
            q = np.maximum.accumulate(
                [min(1.0, (m - i) * dfcomp.loc[k, "sign_flip_p"]) for i, k in enumerate(order)]
            )
            for k, adjusted in zip(order, q):
                dfcomp.loc[k, "holm_p"] = float(adjusted)
    dfcomp.to_csv(out / "paired_CI.csv", index=False)
    dfcurves = pd.DataFrame(curves)
    dfcurves.to_csv(out / "curves.csv", index=False)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for (initial, regime, regularity), group in dfcurves.groupby(
            ["initial", "regime", "regularity"]
        ):
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            for policy, h in group.groupby("policy"):
                h = h.sort_values("budget")
                for ax, key in zip(axes, ["dense_KL", "nll", "accuracy"]):
                    ax.plot(h.budget, h[key], marker=".", label=policy)
            for ax, t in zip(axes, ["KL(P_dense||P_sparse)", "Classification NLL", "Accuracy"]):
                ax.set(title=t, xlabel="Additional observations")
                ax.grid(alpha=0.25)
            axes[0].legend(fontsize=7)
            fig.suptitle(f"DENSE-ONLY model | initial={initial} | {regime} | {regularity}")
            fig.tight_layout()
            fig.savefig(out / f"curves_dense_{initial}_{regime}_{regularity}.png", dpi=160)
            plt.close(fig)
    except ImportError:
        pass
    with (out / "REPORT.txt").open("w", encoding="utf-8") as f:
        f.write("CharacterTrajectories d=3 | Dense-only training | One checkpoint | One seed.\n")
        f.write("PRIMARY METRIC: KL(P_dense || P_sparse) AUC (lower is better).\n")
        f.write(
            "Dense path is used ONLY in evaluation; policy never observes it except queried points.\n"
        )
        f.write("CIs are paired over test trajectories CONDITIONAL on the checkpoint.\n\n")
        for key, g in result.groupby(["initial", "regime", "regularity"]):
            f.write("SETUP " + str(key) + "\n")
            f.write(
                g.sort_values("dense_KL_AUC")[
                    [
                        "policy",
                        "dense_KL_AUC",
                        "dense_JS_AUC",
                        "nll_AUC",
                        "correct_AUC",
                        "final_accuracy",
                        "dense_accuracy_reference",
                        "final_dense_agreement",
                        "any_fallback_fraction",
                    ]
                ].to_string(index=False)
                + "\n"
            )
        f.write("\nPRIMARY PAIRED COMPARISONS (Joint-Multiclass)\n")
        f.write(
            dfcomp.query('metric == "dense_KL_AUC" and reference == "joint_multiclass"').to_string(
                index=False
            )
            + "\n"
        )
    print("\n=== DENSE-ONLY PRIMARY RANKING ===")
    print(
        result.sort_values("dense_KL_AUC")[
            [
                "policy",
                "dense_KL_AUC",
                "dense_JS_AUC",
                "nll_AUC",
                "correct_AUC",
                "final_accuracy",
                "dense_accuracy_reference",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("DONE:", out.resolve(), flush=True)


def args_parser(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py active-first")
    p.add_argument("--data-zip", "--data", type=str, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--test-limit", type=int, default=500, help="0=all test, default 500 stratified")
    p.add_argument(
        "--train-limit", type=int, default=0, help="DEBUG only; use 0 for real experiment"
    )
    p.add_argument("--seed", type=int, default=20261105)
    p.add_argument("--initial", type=int, default=5)
    p.add_argument("--regimes", nargs="+", choices=["uniform", "irregular"], default=["uniform"])
    p.add_argument(
        "--regularities", nargs="+", choices=["practical", "global"], default=["practical"]
    )
    p.add_argument("--budgets", nargs="+", type=int, default=[0, 1, 2, 4, 8, 12, 16])
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--max-dx", type=float, default=0.35)
    p.add_argument("--min-substeps", type=int, default=2)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-train", action="store_true")
    p.add_argument(
        "--model-only",
        action="store_true",
        help="Train dense-only checkpoint and exit (no querying)",
    )
    p.add_argument("--solver-check-examples", type=int, default=10)
    p.add_argument(
        "--checkpoint-from",
        type=str,
        default=None,
        help="Reuse compatible frozen model checkpoint from another output folder",
    )
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--dido-table", type=int, default=45001)
    args = p.parse_args(argv)
    if args.smoke:
        args.test_limit = 4
        args.initial = 5
        args.budgets = [0, 1, 2]
        args.solver_check_examples = 2
        args.regimes = ["uniform"]
        args.regularities = ["practical"]
        args.epochs = 1
        args.alpha = 0.20
        args.policies = [
            "joint_fixed",
            "box_fixed",
            "joint_multiclass",
            "max_area",
            "longest",
            "gp_variance",
        ]
    if 0 not in args.budgets or min(args.budgets) < 0:
        raise ValueError("budgets must include zero")
    args.budgets = sorted(set(args.budgets))
    return args


def main(argv=None):
    args = args_parser(argv)
    if args.retrain and args.checkpoint_from:
        raise ValueError("Cannot --retrain and --checkpoint-from simultaneously")
    out = Path(args.out) if args.out else ROOT / "outputs" / "first"
    out.mkdir(parents=True, exist_ok=True)
    if args.analyze_only:
        analyze(out)
        return
    torch.set_num_threads(max(1, args.threads))
    device = resolve_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device not visible")
    if device.type == "cuda":
        print("Using GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Device:", device, "Test limit:", args.test_limit, "Seed:", args.seed, flush=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data_path = (
        Path(args.data_zip) if args.data_zip else ROOT / "data" / "CharacterTrajectories.zip"
    )
    data = (
        load_synthetic(args.seed, channels=3)
        if args.smoke
        else load_data(data_path, args.seed, channels=3)
    )
    assert all(len(x.shape) == 2 and x.shape[1] == 3 for x in data.train + data.test)
    print(
        "Dataset:",
        data.split_kind,
        "TRAIN",
        len(data.train),
        "VAL",
        len(data.val),
        "CAL",
        len(data.cal),
        "TEST",
        len(data.test),
        flush=True,
    )
    if args.train_limit and args.train_limit < len(data.train):
        print("WARNING: DEBUG TRAIN LIMIT in effect; these results are not publishable", flush=True)
        data.train = data.train[: args.train_limit]
        data.y_train = data.y_train[: args.train_limit]
    model = NeuralCDE(
        len(data.labels), args.hidden, args.width, args.max_dx, args.min_substeps, channels=3
    ).to(device)
    ckpt = out / f"model_seed_{args.seed}.pt"
    specfile = out / "model_spec.json"
    spec = {
        "architecture": "NeuralCDE-3D-v1",
        "seed": args.seed,
        "d": 3,
        "hidden": args.hidden,
        "width": args.width,
        "max_dx": args.max_dx,
        "min_substeps": args.min_substeps,
        "train_split": "data_pipeline_V4_fixed_20261105",
        "train_limit": args.train_limit,
        "training_mode": "DENSE_ONLY_100_PERCENT",
        "checkpoint_selection": "DENSE_VAL_NLL_ONLY",
        "channels": 3,
    }
    if args.checkpoint_from and not args.retrain:
        source = Path(args.checkpoint_from).resolve()
        source_spec = source / "model_spec.json"
        source_ckpt = source / f"model_seed_{args.seed}.pt"
        if not source_ckpt.exists() or not source_spec.exists():
            raise FileNotFoundError(
                "External checkpoint or model_spec.json missing: " + str(source)
            )
        if json.loads(source_spec.read_text()) != spec:
            raise RuntimeError(
                "External checkpoint trained with different architecture, seed or split"
            )
        print("Loading frozen 3D model from", source_ckpt, flush=True)
        model.load_state_dict(torch.load(source_ckpt, map_location=device, weights_only=True))
        model.eval()
        specfile.write_text(json.dumps(spec, indent=2))
    elif ckpt.exists() and not args.retrain:
        if not specfile.exists() or json.loads(specfile.read_text()) != spec:
            raise RuntimeError("Existing checkpoint spec differs; use another --out or --retrain")
        print("Loading checkpoint", ckpt, flush=True)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()
    else:
        if args.no_train:
            raise RuntimeError("3D checkpoint missing: launch once without --no-train")
        specfile.write_text(json.dumps(spec, indent=2))
        train_dense_only(
            model,
            data,
            device,
            args.seed,
            out,
            epochs=args.epochs,
            batch_size=args.batch,
            patience=args.patience,
        )
    model.eval()
    dense_val = evaluate_dense(model, data.val, data.y_val, device, batch_size=16)
    print("Frozen model DENSE validation:", dense_val, flush=True)
    (out / "dense_val.json").write_text(json.dumps(dense_val, indent=2))
    val_headroom = sparse_headroom(model, data, device, args.seed)
    val_headroom.to_csv(out / "VALIDATION_HEADROOM.csv", index=False)
    print("VALIDATION HEADROOM (diagnostic only, NEVER used to select checkpoint):", flush=True)
    print(val_headroom.to_string(index=False), flush=True)
    solver = solver_check(model, data, device, args.seed, n_val=args.solver_check_examples)
    solver.to_csv(out / "SOLVER_CHECK.csv", index=False)
    print(
        "SOLVER CHECK max logit delta:",
        float(solver.max_abs_logit_diff.max()),
        "agreement",
        float(solver.same_class.mean()),
        flush=True,
    )
    if float(solver.max_abs_logit_diff.max()) > 0.03:
        print(
            "[WARNING] RK4 self-convergence is weak. Tighten --max-dx and rerun a fresh experiment.",
            flush=True,
        )
    if args.model_only:
        print(
            "MODEL-ONLY complete; run with --no-train to evaluate using this frozen checkpoint.",
            flush=True,
        )
        return
    bounds = Bounds3D(device)
    calibrations = {}
    for regime in args.regimes:
        cfg = bounds.fit(data, args.initial, regime, args.seed, args.alpha)
        calibrations[regime] = cfg
        print(f"CAL {regime}: {cfg}", flush=True)
    (out / "calibration.json").write_text(json.dumps(calibrations, indent=2))
    cert = Certificate3D(model, device, dido_steps=args.dido_table)
    if args.test_limit == 0 or args.test_limit >= len(data.test):
        ids = np.arange(len(data.test))
    else:
        if args.test_limit < len(data.labels):
            # Tiny debugging runs cannot be stratified across all classes.
            ids = np.sort(
                np.random.default_rng(args.seed + 500).choice(
                    np.arange(len(data.test)), size=args.test_limit, replace=False
                )
            )
        else:
            ix, _ = train_test_split(
                np.arange(len(data.test)),
                train_size=args.test_limit,
                stratify=data.y_test,
                random_state=args.seed + 500,
            )
            ids = np.sort(ix)
    (out / "test_ids.json").write_text(json.dumps(ids.tolist()))
    # Abort if old partial results have different settings / test split / model.
    used_ckpt = (
        (Path(args.checkpoint_from).resolve() / f"model_seed_{args.seed}.pt")
        if args.checkpoint_from
        else ckpt
    )
    checkpoint_sha = hashlib.sha256(used_ckpt.read_bytes()).hexdigest()
    signature_data = {
        "checkpoint_sha256": checkpoint_sha,
        "seed": args.seed,
        "data_kind": data.split_kind,
        "model_spec": spec,
        "primary_metric": "dense_KL_AUC",
        "initial": args.initial,
        "regimes": args.regimes,
        "regularities": args.regularities,
        "budgets": args.budgets,
        "policies": args.policies,
        "alpha": args.alpha,
        "ids": ids.tolist(),
        "reference_model": str(Path(args.checkpoint_from).resolve())
        if args.checkpoint_from
        else str(ckpt.resolve()),
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    parts = out / "parts"
    if args.retrain and parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(exist_ok=True)
    signature_path = parts / "signature.txt"
    if signature_path.exists() and signature_path.read_text().strip() != signature:
        raise RuntimeError(
            "Existing partial results belong to another configuration. Use a new --out folder."
        )
    if not signature_path.exists() and any(parts.glob("sample_*.npz")):
        raise RuntimeError("Resume pieces exist without a signature; use a new --out folder.")
    signature_path.write_text(signature)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    records = []
    actions = []
    covrows = []
    cache = {}
    pair_cache = {}
    start = time.time()
    with tqdm(ids, desc="D3 TEST", unit="sample", dynamic_ncols=True) as iterator:
        for count, j in enumerate(iterator):
            j = int(j)
            part = parts / f"sample_{j:05d}.npz"
            if part.exists() and not args.retrain:
                chunk = np.load(part, allow_pickle=True)
                records.extend(chunk["records"].tolist())
                actions.extend(chunk["actions"].tolist())
                covrows.extend(chunk["coverage"].tolist())
                continue
            cert.reset()
            one_records = []
            one_actions = []
            one_cov = []
            for regime in args.regimes:
                for regularity in args.regularities:
                    for policy in args.policies:
                        r, a, c = run_one(
                            model,
                            cert,
                            data,
                            j,
                            args.initial,
                            regime,
                            regularity,
                            bounds,
                            calibrations[regime],
                            policy,
                            args.budgets,
                            args.seed,
                            device,
                            cache,
                            pair_cache,
                        )
                        one_records.extend(r)
                        one_actions.extend(a)
                        if policy == args.policies[0]:
                            c.update({"regularity": regularity})
                            one_cov.append(c)
            records.extend(one_records)
            actions.extend(one_actions)
            covrows.extend(one_cov)
            np.savez_compressed(
                part,
                records=np.array(one_records, dtype=object),
                actions=np.array(one_actions, dtype=object),
                coverage=np.array(one_cov, dtype=object),
            )
            if count % args.save_every == 0:
                iterator.set_postfix(
                    {
                        "nll_joint": f"{one_records[-1]['nll']:.2f}",
                        "elapsed_m": f"{(time.time() - start) / 60:.1f}",
                    }
                )
    pd.DataFrame(records).to_csv(out / "per_example.csv", index=False)
    actionsdf = pd.DataFrame(actions)
    actionsdf.to_csv(out / "actions.csv", index=False)
    if len(actionsdf):
        first = actionsdf[actionsdf.step == 1]
        pivot = first.pivot_table(
            index=["sample_id", "regime", "regularity"],
            columns="policy",
            values="selected",
            aggfunc="first",
        )
        if {"joint_fixed", "box_fixed"}.issubset(pivot.columns):
            agreement = []
            for (reg, mode), grp in pivot.groupby(level=["regime", "regularity"]):
                valid = grp[["joint_fixed", "box_fixed"]].dropna()
                agreement.append(
                    {
                        "regime": reg,
                        "regularity": mode,
                        "n": len(valid),
                        "joint_box_first_agreement": float(
                            (valid.joint_fixed == valid.box_fixed).mean()
                        ),
                    }
                )
            pd.DataFrame(agreement).to_csv(out / "joint_box_action_agreement.csv", index=False)
    cov = pd.DataFrame(covrows)
    cov.to_csv(out / "coverage_per_sample.csv", index=False)
    cov.groupby(["regime", "regularity"], as_index=False).agg(
        coverage=("coverage", "mean"), n=("sample_id", "size"), median_L=("median_L", "median")
    ).to_csv(out / "coverage_summary.csv", index=False)
    analyze(out)
