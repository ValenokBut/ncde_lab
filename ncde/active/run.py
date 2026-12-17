"""Sequential acquisition on frozen checkpoints. The report uses the frozen protocol."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from ncde.active.methods import (
    DIDO_POLICIES,
    PILOT_DIDO,
    PROTOCOLS,
    DidoContext,
    native_interpolate,
    pilot_scores,
    score_policies,
    select_gap,
    softmax_nll,
)
from ncde.checkpoints import digest, load_network, resolve_data, select
from ncde.runtime import resolve_device, write_csv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py active")
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument("--protocol", choices=PROTOCOLS, default="frozen")
    p.add_argument("--checkpoint", type=Path, help="One best.pt with adjacent config.json")
    p.add_argument("--policies", nargs="+", help="Subset of the selected protocol. Omit for all.")
    p.add_argument(
        "--checkpoint-root",
        "--root",
        dest="root",
        type=Path,
        default=None,
        help="Default PROJECT/runs",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Held-out paths, fixed across all checkpoints; preserves original 48-case cohort",
    )
    p.add_argument(
        "--extra", type=int, default=8, help="Number of additional REAL midpoint acquisitions"
    )
    p.add_argument(
        "--score-steps",
        type=int,
        default=8,
        help="Microsteps per observed gap for scoring CDE and hybrid Hermite",
    )
    p.add_argument(
        "--grid", type=int, default=0, help="Inference grid; 0 means checkpoint training grid"
    )
    p.add_argument("--modes", default="dense,mixed")
    p.add_argument("--interps", default="linear,cubic")
    p.add_argument("--seeds", "--seed", default="0")
    p.add_argument("--data", type=Path, default=None, help="Override dataset zip")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument(
        "--synthetic", action="store_true", help="Use synthetic data; ONLY for test checkpoints"
    )
    p.add_argument(
        "--skip-dense-target",
        action="store_true",
        help="Skip full-path prediction discrepancy diagnostic",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Original local-speed calibration miscoverage level, TRAIN/CAL ONLY",
    )
    p.add_argument(
        "--cal-seed",
        type=int,
        default=20261105,
        help="Deterministic train/cal speed calibration seed",
    )
    p.add_argument(
        "--dido-steps",
        type=int,
        default=45001,
        help="Resolution of original circular-arc Dido support lookup",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--eval-only", action="store_true", help="Only aggregate existing complete runs")
    p.add_argument("--plot", action="store_true", help="Generate summary figures after all runs")
    args = p.parse_args(argv)
    if args.samples is None:
        args.samples = 48 if args.protocol == "sequential" else 500
    args.policies = tuple(args.policies or PROTOCOLS[args.protocol])
    if set(args.policies) - set(PROTOCOLS[args.protocol]) or len(set(args.policies)) != len(
        args.policies
    ):
        p.error(f"Select distinct methods from {PROTOCOLS[args.protocol]}")
    if not args.out:
        args.out = Path("outputs") / ("active-" + args.protocol)
    return args


def choose_test_ids(n: int, how_many: int, seed: int = 20261201):
    """Keeps every ID from the previous 48-path study in the new 500-path study."""
    if n < how_many or how_many < 1:
        raise ValueError("bad heldout sample size")
    original = np.random.default_rng(seed).choice(n, size=min(48, n), replace=False)
    rest = np.setdiff1d(np.arange(n), original)
    extra = np.random.default_rng(seed + 1).permutation(rest)
    return sorted(
        map(
            int,
            np.r_[
                original[: min(how_many, len(original))], extra[: max(0, how_many - len(original))]
            ],
        )
    )


def execute_case(
    model,
    raw: np.ndarray,
    label: int,
    kind: str,
    device: torch.device,
    args,
    sample_id: int,
    mode: str,
    seed: int,
    dense_logits: np.ndarray | None,
    bound_cfg: dict,
    dido_geometry,
):
    n = len(raw)
    if n < 9:
        raise ValueError("Expected dense trajectory")
    initial = (0, (n - 1) // 2, n - 1)
    histories = {p: list(initial) for p in args.policies}
    from ncde.bounds.speed import initial_limits

    initial_t = np.array(initial, dtype=float) / (n - 1)
    first_obs = np.asarray(raw)[list(initial)]
    ctx = None
    if args.protocol != "sequential":
        L0 = initial_limits(first_obs, initial_t, bound_cfg)
        ctx = DidoContext(dido_geometry, initial_t, L0, float(bound_cfg["global_L"]))
    # Share computations for duplicate observed-skeleton histories.
    score_cache = {}
    metric_cache = {}
    rows = []
    choices = []
    from ncde.bounds.support import Certificate3D, Skeleton

    fixed_pair = None
    if args.protocol == "frozen":
        cert = Certificate3D(model, device, dido_steps=args.dido_steps)
        init = Skeleton(
            torch.tensor(initial, device=device),
            torch.tensor(first_obs, device=device, dtype=torch.float32, requires_grad=True),
            n,
        )
        fixed_pair = tuple(map(int, cert.core(init).logits.topk(2).indices.tolist()))
    for extra in range(args.extra + 1):
        for pi, policy in enumerate(args.policies):
            idx = tuple(sorted(histories[policy]))
            ob = np.asarray(raw)[list(idx)]
            t = np.array(idx, dtype=float) / (n - 1)
            if idx not in metric_cache:
                observed_native = native_interpolate(t, ob, kind, args.grid_used)
                with torch.no_grad():
                    yy = (
                        model.integrate(torch.as_tensor(observed_native[None], device=device))
                        .detach()
                        .cpu()
                        .numpy()[0]
                    )
                metric_cache[idx] = yy
            ylogits = metric_cache[idx]
            if fixed_pair is None:
                fixed_pair = tuple(map(int, np.argsort(-ylogits)[:2]))
            out = dict(
                mode=mode,
                interp=kind,
                seed=seed,
                sample=int(sample_id),
                policy=policy,
                extra=int(extra),
                nobs=int(len(idx)),
                nll=softmax_nll(ylogits, label),
                accuracy=int(np.argmax(ylogits) == label),
                predicted_class=int(np.argmax(ylogits)),
                true_class=int(label),
                initial="first-middle-last",
                interp_eval=kind,
            )
            if dense_logits is not None:
                out["logit_l2_to_dense"] = float(np.linalg.norm(ylogits - dense_logits))
                out["pred_agree_dense"] = int(np.argmax(ylogits) == np.argmax(dense_logits))
                ld = dense_logits - np.max(dense_logits)
                lc = ylogits - np.max(ylogits)
                pd = np.exp(ld) / np.exp(ld).sum()
                logd = ld - np.log(np.exp(ld).sum())
                logc = lc - np.log(np.exp(lc).sum())
                out["dense_kl"] = float(max(0.0, np.sum(pd * (logd - logc))))
            else:
                out["logit_l2_to_dense"] = np.nan
                out["pred_agree_dense"] = np.nan
                out["dense_kl"] = np.nan
            rows.append(out)
            if extra == args.extra:
                continue
            if idx not in score_cache:
                inputs = (
                    model,
                    ob,
                    t,
                    np.array(idx),
                    args.score_steps,
                    device,
                    ylogits,
                    ctx,
                    fixed_pair,
                )
                if args.protocol == "frozen":
                    scores, meta = score_policies(*inputs, legacy_cert=cert, n_dense=n)
                else:
                    scores, meta = pilot_scores(*inputs)
                score_cache[idx] = (scores, meta)
            scores, meta = score_cache[idx]
            # Keep the exact old random-policy sequence despite inserting Dido baselines.
            # In previous 8-policy experiment `random` had index 7.
            old_pi = 7 if policy == "random" else pi
            rng = np.random.default_rng(
                20261205 + sample_id * 131071 + extra * 8191 + seed * 30013 + old_pi * 917
            )
            gap = select_gap(policy, scores, np.array(idx), rng, step=extra)
            if gap < 0:
                continue
            mid = (idx[gap] + idx[gap + 1]) // 2
            if mid in idx:
                raise RuntimeError("Selected an observed point; zero information gain")
            histories[policy] = sorted((*idx, mid))
            choices.append(
                dict(
                    mode=mode,
                    interp=kind,
                    seed=seed,
                    sample=int(sample_id),
                    policy=policy,
                    extra=extra,
                    nobs_before=len(idx),
                    gap=int(gap),
                    t_left=float(t[gap]),
                    t_right=float(t[gap + 1]),
                    chosen_index=int(mid),
                    chosen_time=float(mid / (n - 1)),
                    observed_gap_length=float(t[gap + 1] - t[gap]),
                    policy_score=float(scores[policy][gap]) if policy != "random" else np.nan,
                    gap_max_c=float(np.linalg.norm(meta["c"][gap])),
                    area_lie_norm=float(np.linalg.norm(meta["lie_areas"][gap])),
                    bracket_weighted_lie=float(np.dot(meta["lie_areas"][gap], meta["c"][gap])),
                    bracket_weighted_hermite=float(
                        np.dot(meta["hermite_areas"][gap], meta["c"][gap])
                    ),
                    hermite_direct_signed=float(meta["hermite_direct"][gap]),
                    classes=f"{meta['classes'][0]}-{meta['classes'][1]}",
                    initial_fixed_pair=f"{fixed_pair[0]}-{fixed_pair[1]}",
                    initial_3pt_fallback=int(len(idx) == 3),
                )
            )
            if ctx is not None:
                info = meta["dido_info"]
                is_global = policy.endswith("_global")
                requires_bounds = policy in DIDO_POLICIES + PILOT_DIDO
                choices[-1].update(
                    dido_local_feasible=int(info["local_feasible"]),
                    dido_global_feasible=int(info["global_feasible"]),
                    dido_local_violating_gaps=int(info["local_violating_gaps"]),
                    dido_local_fallback_to_longest=int(
                        requires_bounds and not is_global and not info["local_feasible"]
                    ),
                    dido_global_fallback_to_longest=int(
                        requires_bounds and is_global and not info["global_feasible"]
                    ),
                    dido_initial_local_L_0=float(L0[0]),
                    dido_initial_local_L_1=float(L0[1]),
                    dido_calibrated_global_L=float(bound_cfg["global_L"]),
                )
    return rows, choices


def ensure_calibration(data, output_root: Path, args) -> dict:
    from ncde.bounds.speed import fit_bounds

    calibfile = output_root / "dido_calibration.json"
    expected = {
        "dataset": args.data_hash,
        "cal_seed": args.cal_seed,
        "alpha": args.alpha,
        "n_cal": len(data.cal),
        "n_train": len(data.train),
        "split_kind": data.split_kind,
        "initial_rule": "first_middle_last_floor",
    }
    if calibfile.exists():
        result = json.loads(calibfile.read_text())
        if any(result.get("input", {}).get(k) != v for k, v in expected.items()):
            raise RuntimeError(f"Calibration mismatch at {calibfile}; use a fresh --out directory")
        return result["bounds"]
    bounds = fit_bounds(data, seed=args.cal_seed, alpha=args.alpha)
    calibfile.write_text(json.dumps({"input": expected, "bounds": bounds}, indent=2))
    print("[DIDO CALIBRATED]", bounds, flush=True)
    return bounds


def main(argv=None):
    args = parse_args(argv)
    args.project = args.project.resolve()
    if args.eval_only:
        args.out = args.out.resolve()
        make_summary(args.out, plot=args.plot)
        return
    if not args.project.exists():
        raise SystemExit(f"Project missing: {args.project}")

    from ncde.data import load_data, load_synthetic

    args.root = (args.project / "runs" if args.root is None else args.root).resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if args.samples < 1 or args.extra < 1 or args.score_steps < 2:
        raise ValueError("Bad argument range")
    modes = args.modes.split(",")
    interps = args.interps.split(",")
    seeds = list(map(int, args.seeds.split(",")))
    if args.checkpoint and len(modes) * len(interps) * len(seeds) != 1:
        raise ValueError("For --checkpoint specify one --modes and one --interps value")
    checkpoints = []
    for seed in seeds:
        for mode in modes:
            for interp in interps:
                p, cfg = select(args.root, mode, interp, seed, args.checkpoint)
                if bool(cfg.get("synthetic", False)) != args.synthetic:
                    raise ValueError("Synthetic flag differs from checkpoint")
                checkpoints.append((mode, interp, seed, p, cfg))
    # Holdout indices fixed across ALL models. No chance to cherry-pick by model.
    ds_cache = {}
    test_seed = 20261201
    from ncde.bounds.dido import DidoGeometry

    dido_geometry = DidoGeometry(device, steps=args.dido_steps)
    bound_cfg = None
    dataset_hash = None
    for mode, interp, seed, check, cfg in checkpoints:
        args.grid_used = int(args.grid) if args.grid else int(cfg.get("grid", 192))
        if args.synthetic:
            key = "synthetic"
            ds = ds_cache.setdefault(key, load_synthetic(seed=20261105, channels=3, extra_cal=100))
        else:
            dp = resolve_data(cfg, args.data)
            key = str(dp.resolve())
            if key not in ds_cache:
                ds_cache[key] = load_data(dp, seed=20261105, channels=3)
            ds = ds_cache[key]
        if ds.labels != cfg["classes"]:
            raise ValueError("Checkpoint/dataset class mismatch")
        model = load_network(check, cfg, device, len(ds.labels), frozen=True)
        args.data_hash = "synthetic" if args.synthetic else digest(dp)
        if bound_cfg is not None and args.data_hash != dataset_hash:
            raise ValueError("Cannot pool different datasets")
        if bound_cfg is None:
            dataset_hash = args.data_hash
            bound_cfg = (
                {} if args.protocol == "sequential" else ensure_calibration(ds, args.out, args)
            )
        count = min(args.samples, len(ds.test))
        if args.protocol == "sequential":
            ids = sorted(
                map(
                    int,
                    np.random.default_rng(test_seed).choice(
                        len(ds.test), size=count, replace=False
                    ),
                )
            )
        else:
            ids = choose_test_ids(len(ds.test), count, seed=test_seed)
        target = args.out / mode / interp / f"seed_{seed}"
        target.mkdir(parents=True, exist_ok=True)
        done = target / "DONE"
        cfg_run = {
            "protocol": args.protocol,
            "sha256": digest(check),
            "data_hash": args.data_hash,
            "project": str(args.project),
            "model": str(check),
            "training_interp": interp,
            "training_mode": mode,
            "seed": seed,
            "starting_points": 3,
            "extra": args.extra,
            "samples": args.samples,
            "test_indices": ids,
            "policies": list(args.policies),
            "scoring_ref": "knot end adjoint"
            if args.protocol == "frozen"
            else "microgrid start adjoint",
            "deployed_interp": interp,
            "legacy_multiclass_gamma": 0.5,
            "legacy_multiclass_tau": 1.0,
            "lie4_boundary": "one-sided triple, exact for quadratics",
            "dido_3d_joint_support": "ncde.bounds.support",
            "dido_speed_bounds": "local inherited calibrated L_i, global train-only L",
            "dido_alpha": args.alpha,
            "dido_cal_seed": args.cal_seed,
            "dido_steps": args.dido_steps,
            "sample_cohort": "simple random"
            if args.protocol == "sequential"
            else "original first 48 + deterministic extra sample ids",
            "bound_cfg": bound_cfg,
            "hermite_slopes": "numpy gradient, edge_order=2",
            "score_steps": args.score_steps,
            "evaluation_grid": args.grid_used,
            "skip_dense_target": args.skip_dense_target,
            "data_split": ds.split_kind,
            "note": "No label/dense values in acquisition scoring",
        }
        config_file = target / "eval_config.json"
        if config_file.exists() and not args.force:
            prev = json.loads(config_file.read_text())
            critical = (
                "sha256",
                "protocol",
                "data_hash",
                "model",
                "extra",
                "samples",
                "score_steps",
                "evaluation_grid",
                "skip_dense_target",
                "test_indices",
                "training_interp",
                "policies",
                "dido_alpha",
                "dido_cal_seed",
                "dido_steps",
                "bound_cfg",
            )
            if any(prev.get(k) != cfg_run.get(k) for k in critical):
                raise RuntimeError(
                    f"{target} already has results with different args. Use --force or different --out"
                )
        if done.exists() and not args.force:
            print("[SKIP COMPLETE]", target, flush=True)
            continue
        config_file.write_text(json.dumps(cfg_run, ensure_ascii=False, indent=2))
        # Save each held-out case independently. Avoid O(N^2) rewriting of the
        # entire model-level CSV after every new case (substantial at 500 paths).
        case_dir = target / "samples"
        if args.force:
            import shutil

            if case_dir.exists():
                shutil.rmtree(case_dir)
            for previous in ("curves.csv", "decisions.csv", "DONE"):
                (target / previous).unlink(missing_ok=True)
        case_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        for j, sampleid in enumerate(ids, 1):
            cc = case_dir / f"{sampleid:06d}_curves.csv"
            dc = case_dir / f"{sampleid:06d}_decisions.csv"
            if cc.exists() and dc.exists():
                # No check-point poisoning if an individual file was truncated.
                with open(cc, newline="") as f:
                    rlen = sum(1 for _ in csv.DictReader(f))
                with open(dc, newline="") as f:
                    dlen = sum(1 for _ in csv.DictReader(f))
                if rlen == (args.extra + 1) * len(args.policies) and dlen == args.extra * len(
                    args.policies
                ):
                    if j % 25 == 0:
                        print(f"[REUSE] {mode}/{interp}/seed{seed} {j}/{len(ids)}", flush=True)
                    continue
            raw = ds.test[sampleid]
            dense_logits = None
            if not args.skip_dense_target:
                t_dense = np.linspace(0, 1, len(raw))
                x_dense = native_interpolate(t_dense, raw, interp, args.grid_used)
                with torch.no_grad():
                    dense_logits = (
                        model.integrate(torch.as_tensor(x_dense[None], device=device))
                        .detach()
                        .cpu()
                        .numpy()[0]
                    )
            r, d = execute_case(
                model,
                raw,
                int(ds.y_test[sampleid]),
                interp,
                device,
                args,
                sampleid,
                mode,
                seed,
                dense_logits,
                bound_cfg,
                dido_geometry,
            )
            write_csv(cc, r)
            write_csv(dc, d)
            print(
                f"[CASE] {mode}/{interp}/seed{seed} {j}/{len(ids)} sample={sampleid} "
                f"curves={len(r)} wall={time.perf_counter() - started:.1f}s",
                flush=True,
            )
        rows = []
        decisions = []
        for sampleid in ids:
            for which, out_rows in (
                (f"{sampleid:06d}_curves.csv", rows),
                (f"{sampleid:06d}_decisions.csv", decisions),
            ):
                with open(case_dir / which, newline="") as f:
                    out_rows.extend(csv.DictReader(f))
        write_csv(target / "curves.csv", rows)
        write_csv(target / "decisions.csv", decisions)
        done.write_text(f"cases={len(ids)}\nextra={args.extra}\n")
        print("[COMPLETE]", target, flush=True)
    make_summary(args.out, plot=args.plot)


def make_summary(out: Path, plot: bool = False):
    import pandas as pd
    from scipy.integrate import trapezoid

    tables = []
    protocol = None
    for path in sorted(out.glob("*/*/seed_*/curves.csv")):
        cfg = json.loads(path.with_name("eval_config.json").read_text())
        key = tuple(
            str(cfg.get(k))
            for k in (
                "protocol",
                "data_hash",
                "policies",
                "extra",
                "test_indices",
                "score_steps",
                "dido_alpha",
                "dido_steps",
                "skip_dense_target",
            )
        )
        if protocol is not None and protocol != key:
            raise ValueError("Mixed active protocols or cohorts. Choose a separate --out.")
        protocol = key
        tables.append(pd.read_csv(path))
    if not tables:
        raise FileNotFoundError(f"No per-sample curves in {out}")
    curves = pd.concat(tables, ignore_index=True)
    # aggregate equal-weight sample×seed, do not claim independent physical specimens
    group_cols = ["mode", "interp", "policy", "extra", "nobs"]
    if curves.duplicated(["mode", "interp", "seed", "policy", "sample", "extra"]).any():
        raise ValueError("Duplicate active records")
    if curves.groupby(["mode", "interp", "seed", "policy", "sample"]).size().nunique() > 1:
        raise ValueError("Different query budgets. Use a separate output per protocol.")
    metrics = curves.groupby(group_cols, as_index=False).agg(
        n=("sample", "size"),
        accuracy=("accuracy", "mean"),
        nll=("nll", "mean"),
        logit_l2_to_dense=("logit_l2_to_dense", "mean"),
        dense_kl=("dense_kl", "mean"),
        agreement_dense=("pred_agree_dense", "mean"),
    )
    write_csv(out / "summary_curves.csv", metrics.to_dict(orient="records"))
    aucs = []
    for key, df in curves.groupby(["mode", "interp", "seed", "sample", "policy"]):
        ds = df.sort_values("extra")
        auc = trapezoid(ds.nll.to_numpy(), ds.extra.to_numpy()) / (ds.extra.max() or 1)
        dense_kl_auc = (
            trapezoid(ds.dense_kl.to_numpy(), ds.extra.to_numpy()) / (ds.extra.max() or 1)
            if ds.dense_kl.notna().all()
            else float("nan")
        )
        aucs.append(
            dict(
                zip(["mode", "interp", "seed", "sample", "policy"], key),
                nll_auc=float(auc),
                dense_kl_auc=float(dense_kl_auc),
                final_accuracy=int(ds.accuracy.iloc[-1]),
                final_nll=float(ds.nll.iloc[-1]),
            )
        )
    auc_df = pd.DataFrame(aucs)
    write_csv(out / "per_sample_auc.csv", auc_df.to_dict(orient="records"))
    by = auc_df.groupby(["mode", "interp", "policy"], as_index=False).agg(
        n=("nll_auc", "size"),
        mean_auc=("nll_auc", "mean"),
        median_auc=("nll_auc", "median"),
        mean_dense_kl_auc=("dense_kl_auc", "mean"),
        final_acc=("final_accuracy", "mean"),
        final_nll=("final_nll", "mean"),
    )
    write_csv(out / "summary_auc.csv", by.to_dict(orient="records"))
    baseline = auc_df.query('policy == "hermite_direct"').set_index(
        ["mode", "interp", "seed", "sample"]
    )["nll_auc"]
    paired = []
    for policy in sorted(auc_df.policy.unique()):
        if policy == "hermite_direct" or baseline.empty:
            continue
        aa = auc_df.query("policy == @policy").set_index(["mode", "interp", "seed", "sample"])[
            "nll_auc"
        ]
        join = pd.concat([aa.rename("method"), baseline.rename("hermite_direct")], axis=1).dropna()
        for (mode, interp), dd in join.reset_index().groupby(["mode", "interp"]):
            diff = dd.method - dd.hermite_direct
            # Cluster bootstrap on underlying held-out SAMPLE ID across seeds.
            # Three models evaluated on the same curves are not 3x independent.
            grouped = dd.assign(diff=diff.to_numpy()).groupby("sample")["diff"].mean().to_numpy()
            rng = np.random.default_rng(20261205 + sum(map(ord, mode + interp + policy)))
            bvals = []
            if len(grouped) >= 2:
                for _ in range(1000):
                    draw = rng.choice(grouped, size=len(grouped), replace=True)
                    bvals.append(float(np.mean(draw)))
                ci_low, ci_high = map(float, np.quantile(bvals, [0.025, 0.975]))
            else:
                ci_low = ci_high = float("nan")
            paired.append(
                dict(
                    mode=mode,
                    interp=interp,
                    policy=policy,
                    n=len(diff),
                    n_paths=len(grouped),
                    delta_auc_mean=float(diff.mean()),
                    delta_auc_median=float(diff.median()),
                    ci95_grouped_low=ci_low,
                    ci95_grouped_high=ci_high,
                    frac_better=float((diff < 0).mean()),
                )
            )
    write_csv(out / "paired_vs_direct_hermite.csv", paired)
    choices = [
        pd.read_csv(x)
        for x in sorted(out.glob("*/*/seed_*/decisions.csv"))
        if x.stat().st_size > 100
    ]
    if choices and "dido_local_feasible" in choices[0]:
        all_choices = pd.concat(choices, ignore_index=True)
        fall = (
            all_choices[all_choices.policy.isin(DIDO_POLICIES + PILOT_DIDO)]
            .groupby(["mode", "interp", "policy"], as_index=False)
            .agg(
                n=("sample", "size"),
                local_feasibility_rate=("dido_local_feasible", "mean"),
                global_feasibility_rate=("dido_global_feasible", "mean"),
                local_fallback_rate=("dido_local_fallback_to_longest", "mean"),
                global_fallback_rate=("dido_global_fallback_to_longest", "mean"),
                max_violating_gaps=("dido_local_violating_gaps", "max"),
            )
        )
        write_csv(out / "dido_feasibility_summary.csv", fall.to_dict(orient="records"))
    print("\n==== SUMMARY mean NLL AUC (LOWER IS BETTER) ====", flush=True)
    print(by.sort_values(["mode", "interp", "mean_auc"]).to_string(index=False), flush=True)
    print("Results in", out)
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for (mode, interp), d in metrics.groupby(["mode", "interp"]):
            fig, axs = plt.subplots(1, 2, figsize=(11, 4))
            for policy in sorted(d.policy.unique()):
                dd = d[d.policy == policy].sort_values("nobs")
                axs[0].plot(dd.nobs, dd.nll, marker="o", label=policy)
                axs[1].plot(dd.nobs, dd.accuracy, marker="o", label=policy)
            axs[0].set_ylabel("Test NLL (↓)")
            axs[1].set_ylabel("Accuracy (↑)")
            for ax in axs:
                ax.set_xlabel("Observed points (starting at 3)")
                ax.grid(alpha=0.22)
            axs[1].legend(fontsize=7, bbox_to_anchor=(1.03, 1), loc="upper left")
            fig.suptitle(
                f"{mode}/{interp} — same held-out paths, same model, different measurement policies"
            )
            fig.tight_layout()
            fig.savefig(out / f"curves_{mode}_{interp}.png", dpi=160, bbox_inches="tight")
            plt.close(fig)
