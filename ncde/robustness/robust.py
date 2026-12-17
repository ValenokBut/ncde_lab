"""Fine-tune a Mixed Cubic NCDE or audit an existing checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline

from ncde.checkpoints import digest, load_network, resolve_data, select
from ncde.paths import add_bumps as bump_add
from ncde.paths import phi as c2_phi
from ncde.paths import phi_d1 as c2_phi_prime
from ncde.paths import phi_d2 as c2_phi_d2
from ncde.robustness.certification import continuum_analytic_cert, interval_cert_batched
from ncde.runtime import resolve_device, seed_all

IPHI = 16.0 / 35.0
PAIRS = ((0, 1), (0, 2), (1, 2))
BRANCHES = ("clean", "random_full", "bracket_select5", "bracket_direct")
AUDIT_BRANCHES = ("pretrained",) + BRANCHES
PHI_MAX_D1 = 3.5  # conservative, exact <3 (checked numerically)
PHI_MAX_D2 = 25.0  # conservative, exact <25 (checked numerically)


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py robust")
    p.add_argument("command", choices=["train", "evaluate", "summarize", "test"])
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument(
        "--checkpoint", type=Path, help="Input best.pt for the requested train or evaluate command"
    )
    p.add_argument("--data", type=Path)
    p.add_argument("--checkpoint-root", "--root", dest="root", type=Path, default=None)
    p.add_argument("--out", type=Path, default=Path("outputs/robust"))
    p.add_argument("--branch", choices=AUDIT_BRANCHES, default="clean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--grid", type=int, default=193)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--weight-decay", type=float, default=0.0001)
    p.add_argument("--aug-weight", type=float, default=0.5)
    p.add_argument("--consistency-weight", type=float, default=0.0)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument(
        "--nu",
        type=float,
        default=12.0,
        help="Bound on sup_t ||d/dt perturbation||; normalized time",
    )
    p.add_argument(
        "--eta", type=float, default=800.0, help="Bound on sup_t ||d2/dt2 perturbation||"
    )
    p.add_argument("--candidates", type=int, default=5)
    p.add_argument("--nobs-choices", type=str, default="5,8,13,17")
    p.add_argument("--eval-nobs", type=int, default=9)
    p.add_argument("--eval-regime", choices=["uniform", "irregular"], default="irregular")
    p.add_argument("--eval-samples", type=int, default=500)
    p.add_argument("--eps-grid", type=str, default="0,0.025,0.05,0.1,0.15,0.2")
    p.add_argument("--pgd-steps", type=int, default=35)
    p.add_argument("--pgd-restarts", type=int, default=4)
    p.add_argument("--random-attacks", type=int, default=24)
    p.add_argument(
        "--cert-iterations",
        type=int,
        default=0,
        help="Optional interval-certificate bisection steps; 0 reports grid lower radius only",
    )
    p.add_argument(
        "--no-interval-cert",
        action="store_true",
        help="Only continuum bound and attack, no interval RK4 certificate",
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def load_project(a):
    from ncde.data import load_data, load_synthetic

    device = resolve_device(a.device)
    if a.command == "evaluate" and a.branch != "pretrained":
        ck = a.checkpoint or a.out / a.branch / "best.pt"
        cfgfile = ck.parent / "train_config.json"
        cfg = json.loads(cfgfile.read_text()) if cfgfile.is_file() else {}
        if cfg.get("branch", a.branch) != a.branch or cfg.get("seed", a.seed) != a.seed:
            raise ValueError(f"Branch or seed mismatch for {ck}")
    else:
        ck, cfg = select(a.root or a.project / "runs", "mixed", "cubic", a.seed, a.checkpoint)
    if cfg.get("synthetic", False) != a.synthetic:
        raise ValueError("Synthetic flag differs from checkpoint")
    ds = (
        load_synthetic(seed=20261105, channels=3)
        if a.synthetic
        else load_data(resolve_data(cfg, a.data), seed=20261105, channels=3)
    )
    model = load_network(ck, cfg, device, len(ds.labels))
    return model, ds, device, ck, cfg


def compute_caps(h, eps, nu, eta):
    h = np.asarray(h, float)
    assert np.all(h > 0)
    parts = [np.full_like(h, eps)]
    if nu > 0:
        parts.append(nu * h / PHI_MAX_D1)
    if eta > 0:
        parts.append(eta * h * h / PHI_MAX_D2)
    return np.minimum.reduce(parts)


def choose_nobs(epoch, batch_id, seed, choices):
    return int(choices[(epoch * 10007 + batch_id * 11 + seed * 3) % len(choices)])


def build_sample(raw, nobs, grid, kind, regime, seed):
    """One visible-only canonical spline and exact C2 bump basis on its observed gaps.
    channels are 3 MEASURED sensors; no channel is assumed to be time.
    """
    from ncde.data import init_indices

    n = len(raw)
    inds = init_indices(n, min(nobs, n), regime, seed)
    t = inds / (n - 1)
    x = np.asarray(raw, dtype=np.float64)[inds]
    g = len(t) - 1
    q = max(2, math.ceil((grid - 1) / g))
    u = np.arange(q, dtype=np.float64) / q
    grid_time = np.concatenate(
        [(t[:-1, None] + np.diff(t)[:, None] * u[None, :]).reshape(-1), t[-1:]]
    )
    if kind == "cubic":
        cs = CubicSpline(t, x, axis=0, bc_type="natural")
        y = cs(grid_time)
    elif kind == "linear":
        y = np.stack([np.interp(grid_time, t, x[:, j]) for j in range(3)], axis=-1)
        cs = None
    else:
        raise ValueError(kind)
    y[::q] = x
    nodes, ww = np.polynomial.legendre.leggauss(12)
    quadr = (nodes + 1) / 2
    weight = ww / 2
    if kind == "cubic":
        eval_t = (t[:-1, None] + np.diff(t)[:, None] * quadr[None, :]).reshape(-1)
        deriv = cs(eval_t, 1).reshape(g, len(quadr), 3)
        wdx = (np.diff(t)[:, None] * np.einsum("q,gqd->gd", weight * c2_phi(quadr), deriv)) / IPHI
    else:
        wdx = np.diff(x, axis=0)
    return dict(
        x=y.astype(np.float32),
        t=t,
        knots=x.astype(np.float32),
        q=q,
        wdx=wdx.astype(np.float32),
        indices=inds,
        cs=cs,
    )


def batch_samples(ds_paths, indices, nobs, grid, regime, seed, kind="cubic"):
    out = [
        build_sample(ds_paths[int(ind)], nobs, grid, kind, regime, seed + 7919 * int(ind))
        for ind in indices
    ]
    # All same nobs for a batch, and identical q/grid length (except nobs > n_raw).
    qs = {v["q"] for v in out}
    shapes = {v["x"].shape for v in out}
    if len(qs) > 1 or len(shapes) > 1:
        raise RuntimeError(
            "Variable input mesh length inside batch; cap nobs by dataset min length"
        )
    return (
        np.stack([v["x"] for v in out]),
        np.stack([v["wdx"] for v in out]),
        np.stack([np.diff(v["t"]) for v in out]),
        int(out[0]["q"]),
        out,
    )


def sample_alphas(batch, g, d, caps, R, generator, device):
    # fixed norm distribution and 5 candidates for both random and bracket_selected
    normal = torch.randn((batch, R, g, d), generator=generator, device="cpu", dtype=torch.float32)
    normal = normal / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(1e-9)
    radii = torch.rand((batch, R, g, 1), generator=generator, device="cpu") * 0.65 + 0.35
    return normal.to(device) * radii.to(device) * caps[:, None, :, None]


def consistent_loss(clean_logits, aug_logits, y, aug_weight, cons_weight):
    ce0 = F.cross_entropy(clean_logits, y)
    ce1 = F.cross_entropy(aug_logits, y)
    kl = F.kl_div(
        F.log_softmax(aug_logits, dim=-1),
        F.softmax(clean_logits.detach(), dim=-1),
        reduction="batchmean",
    )
    return ce0 + aug_weight * ce1 + cons_weight * kl, (
        float(ce0.detach()),
        float(ce1.detach()),
        float(kl.detach()),
    )


def train(a):
    if a.branch == "pretrained":
        raise ValueError("pretrained is evaluation-only, no fine tuning")
    model, ds, device, ck, cfg = load_project(a)
    out = a.out / a.branch
    out.mkdir(parents=True, exist_ok=True)
    cfg_run = dict(
        command="train",
        branch=a.branch,
        original_checkpoint=str(ck.resolve()),
        seed=a.seed,
        sha256=digest(ck),
        synthetic=a.synthetic,
        max_dx=model.max_dx,
        min_substeps=model.min_substeps,
        epochs=a.epochs,
        grid=a.grid,
        lr=a.lr,
        batch=a.batch,
        eps=a.epsilon,
        nu=a.nu,
        eta=a.eta,
        candidates=a.candidates,
        aug_weight=a.aug_weight,
        consistency_weight=a.consistency_weight,
        nobs_choices=a.nobs_choices,
        architecture="original Mixed+Cubic",
        split=ds.split_kind,
    )
    cfgpath = out / "train_config.json"
    if cfgpath.exists() and not a.force and json.loads(cfgpath.read_text()) != cfg_run:
        raise RuntimeError(f"Config mismatch: {cfgpath}; use a fresh output dir")
    if (out / "TRAIN_DONE").exists() and not a.force:
        print("SKIP TRAIN COMPLETE", a.branch, flush=True)
        return
    if a.force:
        for f in ("last.pt", "best.pt", "history.csv", "TRAIN_DONE"):
            (out / f).unlink(missing_ok=True)
    cfgpath.write_text(json.dumps(cfg_run, indent=2))
    seed_all(a.seed + 2718)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    start = 1
    best = 1e10
    history = []
    if (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["epoch"] + 1
        best = state["best"]
        hist = out / "history.csv"
        if hist.exists():
            history = list(csv.DictReader(hist.open()))
        print("RESUME", a.branch, start, flush=True)
    from ncde.paths import batched_fixed, mixed_training_epoch

    full_val, _ = batched_fixed(ds.val, ds.y_val, "cubic", int(cfg["grid"]), None, "uniform", 0)
    val_mixed, _ = mixed_training_epoch(
        ds.val, full_val, epoch=12345, seed=29107, kind="cubic", grid=int(cfg["grid"])
    )
    val_full = torch.tensor(full_val, device=device)
    val_mix = torch.tensor(val_mixed, device=device)
    yval = torch.tensor(ds.y_val, dtype=torch.long, device=device)

    def val_nll():
        model.eval()
        vals = []
        with torch.no_grad():
            for bx in (val_full, val_mix):
                zz = []
                for i in range(0, len(bx), a.batch):
                    zz.append(model.integrate(bx[i : i + a.batch]))
                vals.append(float(F.cross_entropy(torch.cat(zz), yval)))
        return sum(vals) / 2, vals

    choices = [int(x) for x in a.nobs_choices.split(",")]
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for epoch in range(start, a.epochs + 1):
        model.train()
        starttime = time.time()
        ids = np.random.default_rng(a.seed * 100003 + epoch * 907).permutation(len(ds.train))
        total = 0
        total_ce = 0
        for batch_no, st in enumerate(range(0, len(ids), a.batch)):
            idx = ids[st : st + a.batch]
            nobs = choose_nobs(epoch, batch_no, a.seed, choices)
            x, wdx, h, q, _ = batch_samples(
                ds.train,
                idx,
                nobs,
                a.grid,
                "irregular",
                seed=epoch * 99991 + a.seed * 53,
                kind="cubic",
            )
            bx = torch.tensor(x, dtype=torch.float32, device=device)
            by = torch.tensor(ds.y_train[idx], dtype=torch.long, device=device)
            caps = torch.tensor(
                compute_caps(h, a.epsilon, a.nu, a.eta), dtype=torch.float32, device=device
            )
            wdx_t = torch.tensor(wdx, dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            if a.branch.startswith("bracket"):
                from ncde.brackets import logit_pair_target, score_from_target

                states, logits = model.integrate(bx, return_states=True)
                margin, _ = logit_pair_target(logits, by)
                c, w, H = score_from_target(
                    model, states, margin, q, wdx_t, caps, create_graph=False
                )
                w = w.detach()
                del states
            else:
                logits = model.integrate(bx)
            if a.branch == "clean":
                loss = (1 + a.aug_weight) * F.cross_entropy(logits, by)
            else:
                gen = torch.Generator("cpu")
                gen.manual_seed(a.seed * 1700011 + epoch * 1371 + batch_no * 233 + 2027)
                B, G = caps.shape
                coeff = sample_alphas(B, G, 3, caps, a.candidates, gen, device)
                if a.branch == "random_full":
                    chosen = coeff[:, 0]
                elif a.branch == "bracket_select5":
                    # +w reduces true-vs-strongest-rival margin. 5 SURROGATE evaluations, not 5 CDE forwards.
                    values = torch.einsum("brgd,bgd->br", coeff, w)
                    chosen = coeff[torch.arange(B, device=device), values.argmax(dim=1)].detach()
                elif a.branch == "bracket_direct":
                    chosen = (w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * caps[:, :, None]
                    chosen = chosen.detach()
                else:
                    raise ValueError(a.branch)
                aug = bump_add(bx, chosen, q)
                auglogits = model.integrate(aug)
                loss, _ = consistent_loss(logits, auglogits, by, a.aug_weight, a.consistency_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
            total_ce += float(F.cross_entropy(logits.detach(), by)) * len(idx)
        score, (vfull, vmixed) = val_nll()
        best_update = score < best - 1e-5
        if best_update:
            best = score
        row = dict(
            epoch=epoch,
            train_loss=total / len(ds.train),
            train_clean_ce=total_ce / len(ds.train),
            val_full_nll=vfull,
            val_mixed_nll=vmixed,
            val_score=score,
            best=best,
            seconds=time.time() - starttime,
        )
        history.append(row)
        with (out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)
        state = dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, best=best)
        tmp = out / "last.tmp"
        torch.save(state, tmp)
        os.replace(tmp, out / "last.pt")
        if best_update:
            tmp = out / "best.tmp"
            torch.save(state, tmp)
            os.replace(tmp, out / "best.pt")
        print(
            f"[ROBUST TRAIN] {a.branch} ep={epoch}/{a.epochs} train={row['train_loss']:.4f} "
            f"full_val={vfull:.4f} mix_val={vmixed:.4f} best={best:.4f} secs={row['seconds']:.1f}",
            flush=True,
        )
    (out / "TRAIN_DONE").write_text(f"best={best}\n")


def project_alpha(alpha, caps):
    mag = alpha.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return alpha * torch.minimum(torch.ones_like(mag), caps[:, :, None] / mag)


def pgd(model, ref, y, caps, q, steps, restarts, randtests, seed):
    B, G = caps.shape
    device = ref.device
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    with torch.no_grad():
        clean = model.integrate(ref)
        clean_correct = clean.argmax(dim=-1) == y
    worst = torch.zeros(B, device=device, dtype=torch.bool)
    flip = torch.zeros(B, device=device, dtype=torch.bool)
    clean_pred = clean.argmax(-1)
    minmargin = torch.full((B,), float("inf"), device=device)
    # Both independent random-search and PGD attack. Same threat set for every model.
    for r in range(randtests):
        alph = sample_alphas(B, G, 3, caps, 1, gen, device)[:, 0]
        with torch.no_grad():
            lg = model.integrate(bump_add(ref, alph, q))
            isbad = lg.argmax(-1) != y
            worstrival = lg.clone()
            worstrival.scatter_(1, y[:, None], float("-inf"))
            mm = lg.gather(1, y[:, None]).squeeze(1) - worstrival.max(dim=1).values
            minmargin = torch.minimum(minmargin, mm)
            worst |= isbad
            flip |= lg.argmax(-1) != clean_pred
    for r in range(restarts):
        alpha = sample_alphas(B, G, 3, caps, 1, gen, device)[:, 0].detach()
        for step in range(steps):
            alpha.requires_grad_(True)
            lg = model.integrate(bump_add(ref, alpha, q))
            other = lg.detach().clone()
            other.scatter_(1, y[:, None], float("-inf"))
            bad = other.argmax(1)
            loss = (lg.gather(1, bad[:, None]) - lg.gather(1, y[:, None])).sum()
            grad = torch.autograd.grad(loss, alpha)[0].detach()
            update = grad / (grad.norm(dim=-1, keepdim=True).clamp_min(1e-9))
            alpha = project_alpha(
                (alpha.detach() + (1.15 * caps[:, :, None] / steps) * update).detach(), caps
            ).detach()
        with torch.no_grad():
            lg = model.integrate(bump_add(ref, alpha, q))
            isbad = lg.argmax(1) != y
            other = lg.clone()
            other.scatter_(1, y[:, None], float("-inf"))
            mm = lg.gather(1, y[:, None]).squeeze(1) - other.max(1).values
            minmargin = torch.minimum(minmargin, mm)
            worst |= isbad
            flip |= lg.argmax(-1) != clean_pred
    return clean_correct, worst, flip, minmargin


def evaluate(a):
    model, ds, device, ck, pre_cfg = load_project(a)
    for p in model.parameters():
        p.requires_grad_(False)
    out = a.out / a.branch
    out.mkdir(parents=True, exist_ok=True)
    epsvalues = [float(x) for x in a.eps_grid.split(",")]
    ids = np.sort(
        np.random.default_rng(20261208).choice(
            len(ds.test), size=min(a.eval_samples, len(ds.test)), replace=False
        )
    )
    config = dict(
        ids=list(map(int, ids)),
        epsvalues=epsvalues,
        eval_nobs=a.eval_nobs,
        eval_regime=a.eval_regime,
        pgd_steps=a.pgd_steps,
        pgd_restarts=a.pgd_restarts,
        random_attacks=a.random_attacks,
        cert_iterations=a.cert_iterations,
        nu=a.nu,
        eta=a.eta,
        grid=a.grid,
        seed=a.seed,
        trained_checkpoint=str(ck),
        branch=a.branch,
        sha256=digest(ck),
        interval_cert=not a.no_interval_cert,
    )
    if (
        (out / "audit_config.json").exists()
        and not a.force
        and json.loads((out / "audit_config.json").read_text()) != config
    ):
        raise RuntimeError("Audit config changed; choose different output directory or --force")
    (out / "audit_config.json").write_text(json.dumps(config, indent=2))
    rows = []
    sample_dir = out / "audit_per_sample"
    sample_dir.mkdir(exist_ok=True)
    nsteps = 0
    for j in ids:
        fn = sample_dir / f"{j:06d}.csv"
        if fn.exists() and not a.force:
            try:
                saved = list(csv.DictReader(fn.open()))
                if len(saved) == len(epsvalues):
                    rows += saved
                    continue
            except Exception:
                pass
        sample = build_sample(
            ds.test[int(j)], a.eval_nobs, a.grid, "cubic", a.eval_regime, seed=12345 + 7919 * int(j)
        )
        ref = torch.tensor(sample["x"][None], device=device)
        label = int(ds.y_test[int(j)])
        y = torch.tensor([label], device=device)
        with torch.no_grad():
            clean = model.integrate(ref)
            cls = int(clean.argmax(-1)[0])
            clean_nll = float(F.cross_entropy(clean, y))
        exact_radius, TV = continuum_analytic_cert(
            model, clean[0].detach().cpu().numpy(), sample, a.nu
        )
        if not np.isfinite(exact_radius):
            exact_radius = 1e100
        one = []
        for eps in epsvalues:
            caps = torch.tensor(
                compute_caps(np.diff(sample["t"]), eps, a.nu, a.eta)[None],
                device=device,
                dtype=torch.float32,
            )
            if eps == 0:
                clean_correct = bool(cls == label)
                bad = False
                flip = False
                mm = 0.0
                solver_safe = True
                ibp_safe = True
                IBPwidth = 0.0
            else:
                correct, bad_t, flip_t, mm_t = pgd(
                    model,
                    ref,
                    y,
                    caps,
                    sample["q"],
                    a.pgd_steps,
                    a.pgd_restarts,
                    a.random_attacks,
                    seed=a.seed * 991 + int(j) * 101 + int(round(eps * 10000)),
                )
                clean_correct = bool(correct[0])
                bad = bool(bad_t[0])
                flip = bool(flip_t[0])
                mm = float(mm_t[0])
                solver_safe = False
                ibp_safe = False
                IBPwidth = np.nan
                if not a.no_interval_cert:
                    safe, fixed, width = interval_cert_batched(
                        model, ref, caps, sample["q"], clean.argmax(1), eps
                    )
                    solver_safe = bool(fixed[0])
                    ibp_safe = bool(safe[0])
                    IBPwidth = float(width[0])
            rr = dict(
                branch=a.branch,
                model_seed=a.seed,
                test_id=int(j),
                true_class=label,
                clean_pred=cls,
                clean_correct=int(cls == label),
                clean_nll=clean_nll,
                eval_nobs=a.eval_nobs,
                regime=a.eval_regime,
                eps=float(eps),
                attack_changed_true_class=int(bad),
                attack_flipped_clean_prediction=int(flip),
                empirical_robust_correct=int(clean_correct and not bad),
                worst_found_margin=mm,
                analytical_conditional_radius=float(exact_radius),
                analytic_sufficient=int(eps < exact_radius),
                analytic_correct=int(clean_correct and eps < exact_radius),
                rk4_fixed_steps=int(solver_safe),
                rk4_ibp_robust=int(ibp_safe),
                rk4_ibp_robust_correct=int(ibp_safe and clean_correct),
                rk4_interval_width=float(IBPwidth),
                base_ref_TV_upper=float(TV),
                max_aug_coefficient=float(caps.max()),
                mean_aug_coefficient=float(caps.mean()),
            )
            one.append(rr)
        # Monotone lower certificate for the *discrete fixed-grid RK4 bump family*.
        # It is based on ALL admissible bump coefficients (interval arithmetic), not
        # on PGD failing to find a counterexample.
        eps_cert_grid = max([float(r["eps"]) for r in one if r["rk4_ibp_robust"]], default=0.0)
        eps_cert_refined = eps_cert_grid
        if a.cert_iterations > 0 and not a.no_interval_cert:
            lower = eps_cert_grid
            upper = max(epsvalues)
            if upper > lower:
                for _ in range(a.cert_iterations):
                    mid = (lower + upper) / 2
                    cap_mid = torch.tensor(
                        compute_caps(np.diff(sample["t"]), mid, a.nu, a.eta)[None],
                        device=device,
                        dtype=torch.float32,
                    )
                    safe_mid, _, _ = interval_cert_batched(
                        model, ref, cap_mid, sample["q"], clean.argmax(1), mid
                    )
                    if bool(safe_mid[0]):
                        lower = mid
                    else:
                        upper = mid
                eps_cert_refined = lower
        found_flip = next(
            (float(r["eps"]) for r in one if r["attack_changed_true_class"]), float("nan")
        )
        for r in one:
            r["smallest_tested_flip_epsilon"] = found_flip
            r["rk4_certified_epsilon_lb_grid"] = eps_cert_grid
            r["rk4_certified_epsilon_lb_refined"] = eps_cert_refined
            r["rk4_certified_correct_epsilon_lb"] = eps_cert_refined if cls == label else 0.0
        with fn.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=one[0].keys())
            writer.writeheader()
            writer.writerows(one)
        rows += one
        nsteps += 1
        if nsteps % 10 == 0:
            print(
                f"[ROBUST AUDIT] {a.branch} completed new {nsteps} / total {len(ids)} cases",
                flush=True,
            )
    table = out / "audit.csv"
    with table.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    import pandas as pd

    df = pd.DataFrame(rows)
    for col in (
        "eps",
        "attack_flipped_clean_prediction",
        "empirical_robust_correct",
        "rk4_ibp_robust",
        "rk4_ibp_robust_correct",
        "analytic_sufficient",
        "analytic_correct",
        "rk4_fixed_steps",
    ):
        df[col] = pd.to_numeric(df[col])
    summary = (
        df.groupby("eps")
        .agg(
            samples=("test_id", "nunique"),
            clean_accuracy=("clean_correct", "mean"),
            clean_nll=("clean_nll", "mean"),
            adversarial_error_rate=("attack_changed_true_class", "mean"),
            found_prediction_flip_rate=("attack_flipped_clean_prediction", "mean"),
            empirical_robust_accuracy=("empirical_robust_correct", "mean"),
            rk4_ibp_class_invariance=("rk4_ibp_robust", "mean"),
            rk4_ibp_certified_accuracy=("rk4_ibp_robust_correct", "mean"),
            continuum_conditional_class_invariance=("analytic_sufficient", "mean"),
            continuum_conditional_correct=("analytic_correct", "mean"),
            rk4_fixed_substeps_supported=("rk4_fixed_steps", "mean"),
            rk4_certified_radius_mean=("rk4_certified_correct_epsilon_lb", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "robust_summary.csv", index=False)
    print("[ROBUST RESULT]", a.branch, "\n", summary.to_string(index=False), flush=True)


def summarize(a):
    import pandas as pd

    results = []
    per_sample = []
    for arm in AUDIT_BRANCHES:
        p = a.out / arm / "robust_summary.csv"
        if p.exists():
            df = pd.read_csv(p)
            df.insert(0, "arm", arm)
            results.append(df)
        cases = a.out / arm / "audit.csv"
        if cases.exists():
            df = pd.read_csv(cases)
            per_sample.append(df)
    if not results:
        print("No completed robustness summaries")
        return
    total = pd.concat(results, ignore_index=True)
    a.out.mkdir(parents=True, exist_ok=True)
    total.to_csv(a.out / "robust_all_branches.csv", index=False)
    print(total.to_string(index=False), flush=True)
    if per_sample:
        all_cases = pd.concat(per_sample, ignore_index=True)
        pairs = []
        for competitor in ("bracket_select5", "bracket_direct"):
            lhs = all_cases.query("branch==@competitor")
            rhs = all_cases.query('branch=="random_full"')
            aa = lhs[
                ["test_id", "eps", "empirical_robust_correct", "rk4_ibp_robust_correct"]
            ].rename(
                columns={
                    "empirical_robust_correct": "method",
                    "rk4_ibp_robust_correct": "method_cert",
                }
            )
            bb = rhs[
                ["test_id", "eps", "empirical_robust_correct", "rk4_ibp_robust_correct"]
            ].rename(
                columns={
                    "empirical_robust_correct": "random",
                    "rk4_ibp_robust_correct": "random_cert",
                }
            )
            jj = aa.merge(bb, on=["test_id", "eps"], how="inner")
            for eps, grp in jj.groupby("eps"):
                delta = (grp.method - grp.random).to_numpy(float)
                delta_cert = (grp.method_cert - grp.random_cert).to_numpy(float)
                if len(delta) < 2:
                    continue
                rng = np.random.default_rng(
                    20261208 + int(round(1e4 * eps)) + (0 if competitor == "bracket_select5" else 1)
                )
                inds = rng.integers(0, len(delta), size=(2000, len(delta)))
                boot = delta[inds].mean(-1)
                boot_cert = delta_cert[inds].mean(-1)
                pairs.append(
                    dict(
                        method=competitor,
                        baseline="random_full",
                        eps=float(eps),
                        n=len(delta),
                        delta_empirical_robust_accuracy=float(delta.mean()),
                        ci95_empirical_low=float(np.quantile(boot, 0.025)),
                        ci95_empirical_high=float(np.quantile(boot, 0.975)),
                        delta_ibp_certified_accuracy=float(delta_cert.mean()),
                        ci95_cert_low=float(np.quantile(boot_cert, 0.025)),
                        ci95_cert_high=float(np.quantile(boot_cert, 0.975)),
                    )
                )
        pd.DataFrame(pairs).to_csv(a.out / "paired_bracket_vs_random.csv", index=False)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for arm, d in total.groupby("arm"):
            d = d.sort_values("eps")
            axs[0].plot(d.eps, d.empirical_robust_accuracy, marker="o", label=arm)
            axs[1].plot(d.eps, d.rk4_ibp_certified_accuracy, marker="o", label=arm)
        for ax in axs:
            ax.set_xlabel("epsilon (normalized input units)")
            ax.set_ylabel("Fraction of cases")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.22)
        axs[0].set_title("Empirical robust accuracy (PGD + random)")
        axs[1].set_title("Discrete RK4 interval-certified accuracy (conditional real arithmetic)")
        axs[1].legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(a.out / "robust_accuracy_vs_epsilon.png", dpi=180)
        plt.close(fig)
    except ImportError:
        pass


def unit_test():
    import numpy as np

    u = np.linspace(0, 1, 100001)
    assert abs(c2_phi(0)) < 1e-15 and abs(c2_phi(1)) < 1e-15
    assert abs(np.trapezoid(c2_phi(u), u) - IPHI) < 1e-9
    assert np.max(np.abs(c2_phi_prime(u))) < PHI_MAX_D1
    assert np.max(np.abs(c2_phi_d2(u))) < PHI_MAX_D2
    print("C2 bump derivative and integral checks PASSED")


def main(argv=None):
    a = args_parse(argv)
    if a.command == "test":
        unit_test()
        return
    a.project = a.project.resolve()
    a.out = a.out.resolve()
    if a.command == "train":
        train(a)
    if a.command == "evaluate":
        evaluate(a)
    if a.command == "summarize":
        summarize(a)
