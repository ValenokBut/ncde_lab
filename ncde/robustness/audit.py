"""Frozen-model, held-out bracket hotspot audit and perturbation search.

All candidate gaps are scored from the canonical skeleton WITHOUT using test
labels. Test labels are only used for reported classification metrics.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from ncde.brackets import predicted_pair_target, reference_forward, score_from_target
from ncde.robustness.geometry import bump_add, pack_batch, prepare_given_indices, prepare_split


def logits_margin(logits, a, b):
    return (logits.gather(1, a[:, None]) - logits.gather(1, b[:, None])).squeeze(1)


def pgd_coefficients(model, base, amp, a, b, microsteps, steps=12, restarts=2, seed=100):
    """White-box generic gradient optimizer over all bounded C2 bump coefficients.

    Attack is stronger than any single-gap search: every gap and 3D direction
    are optimized simultaneously, under the same per-gap amplitude constraints.
    Returns worst margin found and coefficient vector; not a certified optimum.
    """
    rng = np.random.default_rng(seed)
    best = float("inf")
    best_c = None
    for k in range(restarts):
        if k == 0:
            coeff = torch.zeros((*amp.shape, base.shape[-1]), device=base.device)
        else:
            raw = torch.as_tensor(
                rng.normal(size=(*amp.shape, base.shape[-1])), device=base.device, dtype=base.dtype
            )
            coeff = 0.2 * amp[:, :, None] * raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        for t in range(steps + 1):
            coeff = coeff.detach().requires_grad_(True)
            logits = model.integrate(bump_add(base, coeff, microsteps))
            mar = logits_margin(logits, a, b)
            curr = float(mar.detach().mean())
            if curr < best:
                best = curr
                best_c = coeff.detach().clone()
            if t == steps:
                break
            grad = torch.autograd.grad(mar.sum(), coeff)[0]
            norm = grad.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            coeff = coeff.detach() - (0.40 * amp[:, :, None]) * grad.detach() / norm
            coeff = coeff * torch.minimum(
                torch.ones_like(amp[:, :, None]),
                amp[:, :, None] / coeff.norm(dim=-1, keepdim=True).clamp_min(1e-12),
            )
    return best, best_c


def gini(x):
    x = np.sort(np.maximum(np.asarray(x, dtype=float), 0))
    if not x.size or x.sum() < 1e-12:
        return 0.0
    return float((2 * np.arange(1, len(x) + 1) - len(x) - 1).dot(x) / (len(x) * x.sum()))


def hotspot_audit(args, model, dataset, limits, out, device):
    model.eval()
    interval_rows = []
    case_rows = []
    attack_rows = []
    active_rows = []
    if args.hotspot_limit <= 0:
        print("[AUDIT] skipped by --hotspot-limit 0")
        return
    for regime in ("uniform", "irregular"):
        prepared = prepare_split(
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
        subset = np.random.default_rng(605122).choice(
            len(prepared), size=min(args.hotspot_limit, len(prepared)), replace=False
        )
        pgd_set = set(np.sort(subset)[: min(args.pgd_limit, len(subset))].tolist())
        print(
            f"[AUDIT] regime={regime}: {len(subset)} full hotspot cases, {len(pgd_set)} PGD cases",
            flush=True,
        )
        for z, idx in enumerate(subset):
            b = pack_batch(prepared, [int(idx)], device)
            G = b["amp"].shape[1]
            with torch.enable_grad():
                states, logits = reference_forward(model, b["base"], True)
                target, a, other = predicted_pair_target(logits)
                c, w, h = score_from_target(
                    model, states, target, args.microsteps, b["wdx"], b["amp"]
                )
            # All inputs to audit ranking are computed from a single reference spline.
            c, w, h = c.detach()[0], w.detach()[0], h.detach()[0]
            direction = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            coeff = b["amp"][0, :, None] * direction
            p0 = int(a.item())
            p1 = int(other.item())
            original_margin = float(target.detach())
            original_pred = p0
            loss = []
            nflip = []
            pairdiff = []
            for j in range(G):
                local = torch.zeros_like(coeff)
                local[j] = coeff[j]
                with torch.no_grad():
                    lp = model.integrate(bump_add(b["base"], local[None], args.microsteps))
                    lm = model.integrate(bump_add(b["base"], -local[None], args.microsteps))
                mp = float((lp[0, p0] - lp[0, p1]).detach())
                mm = float((lm[0, p0] - lm[0, p1]).detach())
                reduc = max(original_margin - mp, original_margin - mm)
                flip = int(int(lp.argmax()) != original_pred or int(lm.argmax()) != original_pred)
                loss.append(reduc)
                nflip.append(flip)
                pairdiff.append(mm - mp)
                interval_rows.append(
                    dict(
                        seed=args.seed,
                        arm=args.arm,
                        arch=args.arch,
                        regime=regime,
                        sample_id=int(idx),
                        gap=j,
                        time_left=float(prepared[int(idx)].times[j]),
                        time_right=float(prepared[int(idx)].times[j + 1]),
                        length=float(np.diff(prepared[int(idx)].times)[j]),
                        sensitivity=float(c[j].norm()),
                        geometry=float(b["amp"][0, j] * b["wdx"][0, j].norm()),
                        amp=float(b["amp"][0, j]),
                        H_pred=float(h[j]),
                        predicted_signed_pair_gap=float(2 * h[j]),
                        actual_signed_pair_gap=pairdiff[j],
                        actual_margin_reduction=reduc,
                        flip_possible=flip,
                    )
                )
            H = h.cpu().numpy()
            C = c.norm(dim=-1).cpu().numpy()
            area = (b["amp"][0] * b["wdx"][0].norm(dim=-1)).cpu().numpy()
            lengths = np.diff(prepared[int(idx)].times)
            reductions = np.asarray(loss)
            oracle = int(reductions.argmax())
            sel_H = int(H.argmax())
            corr = (
                float(spearmanr(H, reductions).statistic)
                if np.std(H) > 1e-12 and np.std(reductions) > 1e-12
                else float("nan")
            )
            ht = sorted(H, reverse=True)
            case_rows.append(
                dict(
                    seed=args.seed,
                    arm=args.arm,
                    arch=args.arch,
                    regime=regime,
                    sample_id=int(idx),
                    label=int(b["y"].item()),
                    predicted_class=p0,
                    second_class=p1,
                    reference_margin=original_margin,
                    gaps=G,
                    max_H=float(max(H)),
                    sum_H=float(sum(H)),
                    top20_concentration=float(
                        sum(ht[: max(1, math.ceil(0.2 * G))]) / max(sum(H), 1e-12)
                    ),
                    gini_H=gini(H),
                    spearman_H_effect=corr,
                    top1_oracle=int(sel_H == oracle),
                    top2_oracle=int(oracle in np.argsort(H)[-min(2, G) :]),
                    any_local_flip=int(any(nflip)),
                    max_local_reduction=float(max(loss)),
                )
            )
            # For each selection rule, evaluate both signed orientations so all
            # methods get the same favorable orientation oracle.
            random_i = int(np.random.default_rng(100001 + int(idx)).integers(G))
            choices = {
                "maxH": sel_H,
                "sensitivity": int(C.argmax()),
                "geometry": int(area.argmax()),
                "longest": int(lengths.argmax()),
                "random": random_i,
                "oracle_local": oracle,
            }
            for policy, j in choices.items():
                attack_rows.append(
                    dict(
                        seed=args.seed,
                        arm=args.arm,
                        arch=args.arch,
                        regime=regime,
                        sample_id=int(idx),
                        policy=policy,
                        selected_gap=j,
                        margin_reduction=float(loss[j]),
                        class_flip=nflip[j],
                        reference_margin=original_margin,
                        pgd=False,
                    )
                )
            # Actual ONE-STEP acquisition: policy sees only sparse score; the
            # hidden dense test path is used ONLY to reveal a queried midpoint.
            if args.active_limit > 0 and z < args.active_limit:
                observed_ix = prepared[int(idx)].indices
                dense_path = dataset.test[int(idx)]
                query_nll = []
                query_acc = []
                for j in range(G):
                    left, right = int(observed_ix[j]), int(observed_ix[j + 1])
                    mid = (left + right) // 2
                    if mid == left or mid == right:
                        query_nll.append(float("inf"))
                        query_acc.append(0)
                        continue
                    next_ix = np.sort(np.r_[observed_ix, mid])
                    next_p = prepare_given_indices(
                        dense_path,
                        int(b["y"].item()),
                        next_ix,
                        args.microsteps,
                        limits,
                        args.rho,
                        args.speed_slack,
                        args.accel_slack,
                    )
                    with torch.no_grad():
                        next_logits = model.integrate(
                            torch.from_numpy(next_p.base).to(device)[None]
                        )
                        next_logp = torch.log_softmax(next_logits, dim=-1)
                        query_nll.append(float(-next_logp[0, b["y"].item()]))
                        query_acc.append(int(int(next_logits.argmax()) == int(b["y"].item())))
                good = np.isfinite(query_nll)
                if good.any():
                    obs_nll = float(-torch.log_softmax(logits.detach(), dim=-1)[0, int(b["y"])])
                    policy_idx = {
                        "maxH": int(H.argmax()),
                        "sensitivity": int(C.argmax()),
                        "geometry": int(area.argmax()),
                        "longest": int(lengths.argmax()),
                        "random": random_i,
                        "oracle_nll": int(np.argmin(query_nll)),
                    }
                    for pol, j in policy_idx.items():
                        if not good[j]:
                            continue
                        active_rows.append(
                            dict(
                                arm=args.arm,
                                arch=args.arch,
                                seed=args.seed,
                                regime=regime,
                                sample_id=int(idx),
                                policy=pol,
                                initial_nll=obs_nll,
                                after_nll=query_nll[j],
                                nll_improvement=obs_nll - query_nll[j],
                                after_correct=query_acc[j],
                                selected_gap=j,
                            )
                        )
            if int(idx) in pgd_set:
                with torch.enable_grad():
                    pgdm, pgdc = pgd_coefficients(
                        model,
                        b["base"],
                        b["amp"],
                        a,
                        other,
                        args.microsteps,
                        args.pgd_steps,
                        args.pgd_restarts,
                        seed=201100 + int(idx),
                    )
                with torch.no_grad():
                    attack_pred = model.integrate(bump_add(b["base"], pgdc, args.microsteps))
                attack_rows.append(
                    dict(
                        seed=args.seed,
                        arm=args.arm,
                        arch=args.arch,
                        regime=regime,
                        sample_id=int(idx),
                        policy="PGD_all_gaps",
                        selected_gap=-1,
                        margin_reduction=original_margin - pgdm,
                        class_flip=int(int(attack_pred.argmax()) != p0),
                        reference_margin=original_margin,
                        pgd=True,
                    )
                )
                with torch.no_grad():
                    # All-gap constructed attack: also stronger than single-gap methods.
                    ag = model.integrate(bump_add(b["base"], coeff[None], args.microsteps))
                    m = float(ag[0, p0] - ag[0, p1])
                attack_rows.append(
                    dict(
                        seed=args.seed,
                        arm=args.arm,
                        arch=args.arch,
                        regime=regime,
                        sample_id=int(idx),
                        policy="Bracket_all_gaps",
                        selected_gap=-1,
                        margin_reduction=original_margin - m,
                        class_flip=int(int(ag.argmax()) != p0),
                        reference_margin=original_margin,
                        pgd=False,
                    )
                )
            if (z + 1) % max(1, min(50, len(subset))) == 0:
                print("[AUDIT]", regime, z + 1, "/", len(subset), flush=True)
    intervals = pd.DataFrame(interval_rows)
    cases = pd.DataFrame(case_rows)
    attacks = pd.DataFrame(attack_rows)
    intervals.to_csv(out / "hotspot_intervals.csv", index=False)
    cases.to_csv(out / "hotspot_cases.csv", index=False)
    attacks.to_csv(out / "attack_comparison.csv", index=False)
    if active_rows:
        pd.DataFrame(active_rows).to_csv(out / "active_one_step.csv", index=False)
    metrics = {
        "hotspot_cases": len(cases),
        "mean_H_concentration": float(cases.top20_concentration.mean()),
        "top1_oracle_rate": float(cases.top1_oracle.mean()),
        "top2_oracle_rate": float(cases.top2_oracle.mean()),
        "mean_local_flip_rate": float(cases.any_local_flip.mean()),
        "spearman_median": float(cases.spearman_H_effect.median()),
        "active_by_policy": (
            pd.DataFrame(active_rows)
            .groupby("policy")
            .agg(
                n=("sample_id", "count"),
                mean_nll_improvement=("nll_improvement", "mean"),
                accuracy_after=("after_correct", "mean"),
            )
            .to_dict(orient="index")
            if active_rows
            else {}
        ),
        "attack_by_policy": attacks.groupby("policy")
        .agg(
            n=("sample_id", "count"),
            avg_margin_reduction=("margin_reduction", "mean"),
            class_flip_rate=("class_flip", "mean"),
        )
        .to_dict(orient="index"),
    }
    (out / "hotspot_summary.json").write_text(json.dumps(metrics, indent=2))
    print("[AUDIT_DONE]", json.dumps(metrics, indent=2), flush=True)
