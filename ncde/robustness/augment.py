#!/usr/bin/env python3
"""Reproducible training and sensitivity audit on the *original* NeuralCDE model.

The inference model is always the same deterministic natural-cubic path of a
fixed sparse skeleton. Only the training algorithm changes between arms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from ncde.brackets import (
    bracket_coefficients,
    hutchinson_variance_reg,
    reference_forward,
)
from ncde.data import load_data, load_synthetic
from ncde.model import NeuralCDE
from ncde.robustness.geometry import (
    bump_add,
    dense_train_bounds,
    pack_batch,
    prepare_split,
    uniform_sphere_coeffs,
)
from ncde.runtime import resolve_device, seed_all

ARMS = (
    "baseline",
    "random",
    "bracket",
    "bracket_reg",
    "random_reg",
    "bracket_reg_aug",
    "random_consistency",
)


def make_model(num_classes, args):
    return NeuralCDE(
        num_classes,
        hidden=args.hidden,
        width=args.width,
        max_dx=args.max_dx,
        min_substeps=args.min_substeps,
        endpoint=args.arch != "no_endpoint",
    )


def all_batches(n, batch_size, seed, shuffle=True):
    ids = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield ids[i : i + batch_size]


@torch.no_grad()
def eval_canonical(model, prepared, device, batch_size):
    model.eval()
    logits = []
    ys = []
    for ids in all_batches(len(prepared), batch_size, 0, False):
        b = pack_batch(prepared, ids, device)
        logits.append(model.integrate(b["base"]).cpu())
        ys.append(b["y"].cpu())
    x = torch.cat(logits)
    y = torch.cat(ys)
    return x, y


def classification(logits, labels):
    p = logits.softmax(-1)
    pred = logits.argmax(-1)
    return {
        "nll": float(F.cross_entropy(logits, labels).item()),
        "accuracy": float(pred.eq(labels).float().mean()),
        "macro_f1": float(f1_score(labels.cpu().numpy(), pred.cpu().numpy(), average="macro")),
        "mean_entropy": float((-(p * p.clamp_min(1e-12).log()).sum(-1)).mean()),
    }


def save_checkpoint(path, state):
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train_arm(args, model, train, val, rng, out, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4, min_lr=1e-5)
    best = math.inf
    best_epoch = 0
    start_epoch = 1
    stale = 0
    rows = []
    reg_scale = 1.0
    last = out / "last.pt"
    if last.exists() and not args.force_restart:
        s = torch.load(last, map_location=device, weights_only=True)
        if s["arm"] != args.arm or s["arch"] != args.arch or s["seed"] != args.seed:
            raise RuntimeError("Resume checkpoint belongs to different arm/arch/seed")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["scheduler"])
        best = s["best"]
        best_epoch = s["best_epoch"]
        stale = s["stale"]
        start_epoch = s["epoch"] + 1
        rows = s["rows"]
        reg_scale = s.get("reg_scale", 1.0)
        rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"].cpu())
        if device.type == "cuda" and s.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(s["cuda_rng"].cpu(), device=device)
        print(f"[RESUME] epoch={start_epoch}, best_epoch={best_epoch}", flush=True)
    uses_any_reg = args.arm in ("bracket_reg", "random_reg", "bracket_reg_aug")
    if uses_any_reg and not last.exists():
        # Calibrate penalty magnitude using TRAIN ONLY, BEFORE weight updates.
        # Avoid a nominal lambda that effectively multiplies a ~1e-6 penalty by 0.01.
        bb = pack_batch(train, np.arange(min(len(train), args.batch)), device)
        model.train()
        rs, rl = model.integrate(bb["base"], return_states=True)
        ce_ref = float(F.cross_entropy(rl, bb["y"]).detach())
        rvals = []
        for _ in range(4):
            rvals.append(
                float(
                    hutchinson_variance_reg(
                        model, rs, rl, args.microsteps, bb["wdx"], bb["amp"]
                    ).detach()
                )
            )
        reg_ref = float(np.mean(rvals))
        reg_scale = min(1e9, args.reg_target_ratio * ce_ref / max(reg_ref, 1e-12))
        (out / "regularizer_calibration.json").write_text(
            json.dumps(
                {
                    "ce_at_initial_weights": ce_ref,
                    "reg_at_initial_weights": reg_ref,
                    "reg_target_ratio_per_minibatch_in_expectation": args.reg_target_ratio,
                    "effective_lambda": reg_scale,
                    "probes": 4,
                    "method": "train-only initial scale, held fixed afterward",
                },
                indent=2,
            )
        )
        print(
            "[REG_SCALE]",
            round(reg_scale, 5),
            "initial CE",
            ce_ref,
            "initial reg",
            reg_ref,
            flush=True,
        )
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = {"loss": 0.0, "ce_clean": 0.0, "ce_aug": 0.0, "reg": 0.0, "consistency": 0.0}
        total = 0
        for bi, ids in enumerate(
            all_batches(len(train), args.batch, args.seed * 10000 + epoch, True)
        ):
            b = pack_batch(train, ids, device)
            B = len(ids)
            opt.zero_grad(set_to_none=True)
            uses_bracket = args.arm in ("bracket", "bracket_reg_aug")
            uses_reg = args.arm in ("bracket_reg", "random_reg", "bracket_reg_aug") and (
                bi % args.reg_every == 0
            )
            need_state = uses_bracket or uses_reg
            states, logits = reference_forward(model, b["base"], need_state)
            clean = F.cross_entropy(logits, b["y"])
            loss = clean
            ce_aug = torch.zeros_like(clean)
            reg = torch.zeros_like(clean)
            consistency = torch.zeros_like(clean)
            if uses_bracket:
                coeffs, _, _ = bracket_coefficients(
                    model,
                    states,
                    logits,
                    b["y"],
                    args.microsteps,
                    b["wdx"],
                    b["amp"],
                    views=args.views,
                )
            elif args.arm in ("random", "random_reg", "random_consistency"):
                coeffs = uniform_sphere_coeffs(
                    b["amp"], rng, n_views=args.views, active_fraction=args.active_fraction
                )
            else:
                coeffs = None
            if coeffs is not None:
                candidate_losses = []
                candidate_kls = []
                for coeff in coeffs:
                    path = bump_add(b["base"], coeff, args.microsteps)
                    aug_logits = model.integrate(path)
                    candidate_losses.append(F.cross_entropy(aug_logits, b["y"], reduction="none"))
                    if args.arm == "random_consistency":
                        target = logits.detach().softmax(dim=-1)
                        candidate_kls.append(
                            F.kl_div(
                                F.log_softmax(aug_logits, dim=-1), target, reduction="none"
                            ).sum(-1)
                        )
                mat = torch.stack(candidate_losses)
                ce_aug = mat.max(0).values.mean() if args.aug_reduce == "max" else mat.mean()
                loss = (1 - args.aug_weight) * clean + args.aug_weight * ce_aug
                if candidate_kls:
                    consistency = torch.stack(candidate_kls).mean()
                    loss = loss + args.consistency_weight * consistency
            if uses_reg:
                reg = hutchinson_variance_reg(
                    model, states, logits, args.microsteps, b["wdx"], b["amp"]
                )
                loss = loss + reg_scale * args.reg_every * reg
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite train loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            opt.step()
            for k, v in [
                ("loss", loss),
                ("ce_clean", clean),
                ("ce_aug", ce_aug),
                ("reg", reg),
                ("consistency", consistency),
            ]:
                running[k] += float(v.detach()) * B
            total += B
        model.eval()
        val_logits, val_y = eval_canonical(model, val, device, args.eval_batch)
        vm = classification(val_logits, val_y)
        sched.step(vm["nll"])
        if vm["nll"] < best - 1e-5:
            best = vm["nll"]
            best_epoch = epoch
            stale = 0
            save_checkpoint(
                out / "best.pt", {"model": model.state_dict(), "epoch": epoch, "val_nll": best}
            )
        else:
            stale += 1
        row = dict(
            epoch=epoch,
            seconds=round(time.time() - t0, 2),
            lr=opt.param_groups[0]["lr"],
            best_epoch=best_epoch,
            reg_lambda=reg_scale,
            **{f"train_{k}": v / max(total, 1) for k, v in running.items()},
            val_nll=vm["nll"],
            val_accuracy=vm["accuracy"],
            val_macro_f1=vm["macro_f1"],
        )
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "train_history.csv", index=False)
        save_checkpoint(
            last,
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "epoch": epoch,
                "best": best,
                "best_epoch": best_epoch,
                "stale": stale,
                "rows": rows,
                "reg_scale": reg_scale,
                "arm": args.arm,
                "arch": args.arch,
                "seed": args.seed,
                "rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            },
        )
        print(
            f"arm={args.arm} seed={args.seed} epoch={epoch}/{args.epochs} "
            f"train={row['train_loss']:.4f} val={vm['nll']:.4f} "
            f"acc={vm['accuracy']:.3f} best={best_epoch} seconds={row['seconds']}",
            flush=True,
        )
        if epoch >= args.min_epochs and stale >= args.patience:
            print("Early stop by canonical sparse validation NLL", flush=True)
            break
    if not (out / "best.pt").exists():
        raise RuntimeError("No training checkpoint saved")
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=device, weights_only=True)["model"]
    )
    return {"best_epoch": best_epoch, "best_val_nll": best, "completed_epochs": len(rows)}


@torch.no_grad()
def robustness_eval(model, prepared, device, args, tag):
    """Fixed random completions shared across model arms, label-preservation assumed."""
    rng = np.random.default_rng(4009101)
    per = []
    model.eval()
    for ids in all_batches(len(prepared), args.eval_batch, 0, False):
        b = pack_batch(prepared, ids, device)
        ref = model.integrate(b["base"])
        coeffs = uniform_sphere_coeffs(b["amp"], rng, n_views=args.eval_views)
        for profile in ("symmetric", "antisymmetric"):
            for amp_scale in (0.5, 1.0):
                logits = []
                for c in coeffs:
                    x = bump_add(b["base"], c * amp_scale, args.microsteps, profile=profile)
                    logits.append(model.integrate(x))
                outs = torch.stack(logits)
                P = outs.argmax(-1)
                loss = F.cross_entropy(
                    outs.flatten(0, 1), b["y"].repeat(args.eval_views), reduction="none"
                ).view(args.eval_views, -1)
                probs = outs.softmax(-1)
                q = ref.softmax(-1)
                kl = (q[None] * (q[None].clamp_min(1e-9).log() - probs.clamp_min(1e-9).log())).sum(
                    -1
                )
                for j, idx in enumerate(ids):
                    per.append(
                        dict(
                            sample_id=int(idx),
                            regime=tag,
                            profile=profile,
                            scale=amp_scale,
                            mean_nll=float(loss[:, j].mean()),
                            worst_nll=float(loss[:, j].max()),
                            mean_acc=float(P[:, j].eq(b["y"][j]).float().mean()),
                            min_acc=float(P[:, j].eq(b["y"][j]).float().min()),
                            flip_any=int(P[:, j].ne(ref[j].argmax()).any()),
                            mean_KL=float(kl[:, j].mean()),
                        )
                    )
    df = pd.DataFrame(per)
    agg = df.groupby(["regime", "profile", "scale"], as_index=False).agg(
        mean_nll=("mean_nll", "mean"),
        worst_nll=("worst_nll", "mean"),
        mean_acc=("mean_acc", "mean"),
        worst_acc=("min_acc", "mean"),
        flip_any_rate=("flip_any", "mean"),
        mean_KL=("mean_KL", "mean"),
        n=("sample_id", "count"),
    )
    return agg, df


def full_evaluation(args, model, dataset, limits, out, device):
    print("[EVAL] full test with fixed canonical spline and held-out geometry", flush=True)
    canonical = []
    robust = []
    per = []
    for regime, nobs in [
        ("uniform", args.train_obs),
        ("irregular", args.train_obs),
        ("uniform", args.eval_obs),
        ("irregular", args.eval_obs),
    ]:
        prep = prepare_split(
            dataset.test,
            dataset.y_test,
            nobs,
            regime,
            args.seed + 300,
            args.microsteps,
            limits,
            args.rho,
            args.speed_slack,
            args.accel_slack,
        )
        logits, y = eval_canonical(model, prep, device, args.eval_batch)
        tag = f"{regime}_{nobs}"
        summ = classification(logits, y)
        summ.update(regime=tag, nobs=nobs, arch=args.arch, arm=args.arm, seed=args.seed, n=len(y))
        canonical.append(summ)
        preds = logits.argmax(-1)
        nll = F.cross_entropy(logits, y, reduction="none")
        for j in range(len(y)):
            per.append(
                dict(
                    sample_id=j,
                    regime=tag,
                    arm=args.arm,
                    arch=args.arch,
                    seed=args.seed,
                    correct=int(preds[j] == y[j]),
                    nll=float(nll[j]),
                    pred=int(preds[j]),
                    label=int(y[j]),
                )
            )
        print(
            "EVAL", tag, "acc", round(summ["accuracy"], 4), "nll", round(summ["nll"], 4), flush=True
        )
        if nobs == args.train_obs:
            rsum, rper = robustness_eval(model, prep, device, args, tag)
            rsum["arch"] = args.arch
            rsum["arm"] = args.arm
            rsum["seed"] = args.seed
            robust.append(rsum)
            rper["arch"] = args.arch
            rper["arm"] = args.arm
            rper["seed"] = args.seed
            rper.to_csv(out / f"robust_per_example_{tag}.csv", index=False)
    pd.DataFrame(canonical).to_csv(out / "test_canonical.csv", index=False)
    pd.DataFrame(per).to_csv(out / "test_per_example.csv", index=False)
    pd.concat(robust, ignore_index=True).to_csv(out / "test_robust.csv", index=False)
    return canonical


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py augment")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--arch", choices=["original", "no_endpoint"], default="original")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    p.add_argument("--checkpoint-root", type=Path, default=Path("runs-augmented"))
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    p.add_argument("--synthetic", action="store_true", help="synthetic smoke; NOT paper result")
    p.add_argument("--data", type=Path, default=Path("data/CharacterTrajectories.zip"))
    p.add_argument("--epochs", type=int, default=65)
    p.add_argument("--min-epochs", type=int, default=18)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--train-obs", type=int, default=9)
    p.add_argument("--eval-obs", type=int, default=17)
    p.add_argument("--microsteps", type=int, default=5)
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--eval-views", type=int, default=4)
    p.add_argument("--aug-weight", type=float, default=0.5)
    p.add_argument("--aug-reduce", choices=["max", "mean"], default="max")
    p.add_argument("--active-fraction", type=float, default=1.0)
    p.add_argument("--reg-target-ratio", type=float, default=0.05)
    p.add_argument("--reg-every", type=int, default=2)
    p.add_argument("--consistency-weight", type=float, default=0.2)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--train-quantile", type=float, default=0.95)
    p.add_argument("--speed-slack", type=float, default=0.2)
    p.add_argument("--accel-slack", type=float, default=0.2)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--max-dx", type=float, default=0.35)
    p.add_argument("--min-substeps", type=int, default=2)
    p.add_argument("--hotspot-limit", type=int, default=256)
    p.add_argument("--pgd-limit", type=int, default=80)
    p.add_argument("--solver-samples", type=int, default=64)
    p.add_argument(
        "--active-limit", type=int, default=256, help="held-out real midpoint queries per regime"
    )
    p.add_argument("--pgd-steps", type=int, default=12)
    p.add_argument("--pgd-restarts", type=int, default=2)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--skip-audit", action="store_true")
    p.add_argument("--force-restart", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    if args.microsteps < 2:
        raise ValueError("microsteps must be >=2")
    if args.reg_every < 1:
        raise ValueError("reg_every must be >=1")
    if args.out is None:
        args.out = (
            args.checkpoint_root / f"rho_{args.rho}" / args.arch / args.arm / f"seed_{args.seed}"
        )
    del args.checkpoint_root
    out = args.out.absolute()
    out.mkdir(parents=True, exist_ok=True)
    if args.force_restart and (out / "COMPLETE.txt").exists():
        (out / "COMPLETE.txt").unlink()
    for k in ("best.pt", "last.pt", "train_history.csv"):
        if args.force_restart and (out / k).exists():
            (out / k).unlink()
    config = vars(args).copy()
    config["out"] = str(out)
    config["data"] = str(args.data)
    config["device"] = str(device)
    cf = out / "config.json"
    if cf.exists() and not args.force_restart:
        prev = json.loads(cf.read_text())
        # Resume must not silently change the optimization budget or augmentation regime.
        ignored = {"device", "out", "force_restart"}
        changed = [k for k in config if k not in ignored and config[k] != prev.get(k)]
        if changed:
            raise RuntimeError(
                f"Different run settings in {out}: {changed}. Choose a fresh output."
            )
    if (out / "COMPLETE.txt").exists() and not args.force_restart:
        print("[DONE] existing completed run:", out)
        return
    cf.write_text(json.dumps(config, indent=2))
    print("[START] ", json.dumps(config), flush=True)
    seed_all(args.seed + 9107)
    if args.synthetic:
        dataset = load_synthetic(seed=20261105 + args.seed)
    else:
        dataset = load_data(args.data, seed=20261105 + args.seed, channels=3)
    if args.train_limit:
        dataset.train = dataset.train[: args.train_limit]
        dataset.y_train = dataset.y_train[: args.train_limit]
        dataset.val = dataset.val[: max(8, min(len(dataset.val), args.train_limit // 3))]
        dataset.y_val = dataset.y_val[: len(dataset.val)]
    limits = dense_train_bounds(dataset.train, args.train_quantile)
    (out / "regularity.json").write_text(
        json.dumps(
            {
                "bounds": limits,
                "rho": args.rho,
                "scheme": "train-quantile + reference-dependent feasibility; NOT true physical path bounds",
                "dataset_split": dataset.split_kind,
                "normalization": {"mean": dataset.norm_mean, "std": dataset.norm_std},
                "train_samples": len(dataset.train),
                "val_samples": len(dataset.val),
                "test_samples": len(dataset.test),
            },
            indent=2,
        )
    )
    train = prepare_split(
        dataset.train,
        dataset.y_train,
        args.train_obs,
        "uniform",
        args.seed + 100,
        args.microsteps,
        limits,
        args.rho,
        args.speed_slack,
        args.accel_slack,
    )
    val = prepare_split(
        dataset.val,
        dataset.y_val,
        args.train_obs,
        "uniform",
        args.seed + 200,
        args.microsteps,
        limits,
        args.rho,
        args.speed_slack,
        args.accel_slack,
    )
    amps = np.concatenate([p.amp for p in train])
    (out / "augmentation_stats.json").write_text(
        json.dumps(
            {
                "fraction_positive_budget": float(np.mean(amps > 1e-8)),
                "amp_quantiles": np.quantile(amps, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist(),
                "L_train_q": limits["L_train_q"],
                "M_train_q": limits["M_train_q"],
            },
            indent=2,
        )
    )
    if np.mean(amps > 1e-8) < 0.1:
        raise RuntimeError(
            "Fewer than 10% intervals permit nonzero augmentation; inspect calibration"
        )
    print(
        "[DATA]",
        dataset.split_kind,
        "train",
        len(train),
        "val",
        len(val),
        "test",
        len(dataset.test),
        "fraction_nonzero",
        np.mean(amps > 1e-8),
        flush=True,
    )
    seed_all(args.seed + 20261217)
    model = make_model(len(dataset.labels), args).to(device)
    rng = np.random.default_rng(args.seed + 30031)
    info = train_arm(args, model, train, val, rng, out, device)
    print("[TRAIN_DONE]", info, flush=True)
    val_logits, val_y = eval_canonical(model, val, device, args.eval_batch)
    (out / "best_validation.json").write_text(
        json.dumps({"training": info, "validation": classification(val_logits, val_y)}, indent=2)
    )
    full_evaluation(args, model, dataset, limits, out, device)
    if not args.skip_audit:
        from ncde.robustness.diagnostics import physical_coverage, solver_refinement

        checks = []
        for regime in ("uniform", "irregular"):
            prep = prepare_split(
                dataset.test,
                dataset.y_test,
                args.train_obs,
                regime,
                args.seed + 300,
                args.microsteps,
                limits,
                args.rho,
                args.speed_slack,
                args.accel_slack,
            )
            check = physical_coverage(dataset.test, prep, f"{regime}_{args.train_obs}")
            checks.append(check)
        cover = pd.concat(checks, ignore_index=True)
        cover.to_csv(out / "heldout_constraint_coverage.csv", index=False)
        summary = cover.groupby("regime", as_index=False).agg(
            n=("sample_id", "count"),
            speed_coverage=("speed_covered", "mean"),
            acceleration_coverage=("acceleration_covered", "mean"),
            corridor_coverage=("corridor_covered", "mean"),
            joint_coverage=("all_covered", "mean"),
        )
        summary.to_csv(out / "constraint_coverage_summary.csv", index=False)
        print("[HELDOUT_FEASIBILITY]", summary.to_string(index=False), flush=True)
        solver = solver_refinement(
            model,
            dataset.test,
            dataset.y_test,
            args.train_obs,
            "uniform",
            args.seed + 300,
            args.microsteps,
            limits,
            args.rho,
            args.speed_slack,
            args.accel_slack,
            args.max_dx,
            device,
            n=min(args.solver_samples, len(dataset.test)),
        )
        solver.to_csv(out / "solver_refinement.csv", index=False)
        print(
            "[SOLVER_REFINEMENT]",
            solver[["max_logit_difference", "class_changed"]].mean().to_dict(),
            flush=True,
        )
        from ncde.robustness.audit import hotspot_audit

        hotspot_audit(args, model, dataset, limits, out, device)
    (out / "COMPLETE.txt").write_text(
        "Success: all requested training, evaluation and audit phases completed.\n"
    )
    print("COMPLETE", out, flush=True)
