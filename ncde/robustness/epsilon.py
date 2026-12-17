"""Random and PGD attacks on independently trained augmentation checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import CubicSpline, PchipInterpolator

from ncde.data import init_indices, load_data
from ncde.paths import add_bumps as attack_coefficients_bump
from ncde.paths import phi as phi
from ncde.paths import phi_d1 as phi_d1
from ncde.paths import phi_d2 as phi_d2
from ncde.runtime import resolve_device, write_csv

PHI_D1 = 3.5
PHI_D2 = 25.0  # strict conservative bound, true max=24


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        prog="python main.py epsilon",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--project", type=Path, default=Path("."))
    p.add_argument(
        "--out", type=Path, default=None, help="Dedicated audit directory, outside old results_full"
    )
    p.add_argument("--checkpoint-root", type=Path, default=None)
    p.add_argument("--arms", default="all", help="Comma-separated arm names or all")
    p.add_argument("--archs", default="all", help="e.g. original,no_endpoint or all")
    p.add_argument("--seeds", default="0", help="e.g. 0 or 0,1,2 or all")
    p.add_argument("--rhos", default="all", help="e.g. 0.25,1.25 or all")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--nobs", type=int, default=9)
    p.add_argument("--regimes", default="irregular", help="irregular,uniform")
    p.add_argument("--eps-grid", default="0,0.025,0.05,0.1,0.15,0.2")
    p.add_argument(
        "--nu",
        type=float,
        default=12.0,
        help="total derivative bound for perturbation alone, normalized time",
    )
    p.add_argument(
        "--eta", type=float, default=800.0, help="second derivative bound for perturbation alone"
    )
    p.add_argument("--q", type=int, default=5, help="reference samples per original observed gap")
    p.add_argument("--interp", choices=["natural", "linear", "pchip", "hermite"], default="natural")
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--pgd-steps", type=int, default=35)
    p.add_argument("--pgd-restarts", type=int, default=4)
    p.add_argument("--random-attacks", type=int, default=24)
    p.add_argument(
        "--chunk-size", type=int, default=12, help="atomic resumable chunks per checkpoint"
    )
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument(
        "--preflight",
        choices=["strict", "warn", "off"],
        default="strict",
        help="Compare FULL 1436-sample canonical eval with saved old test_canonical.csv",
    )
    p.add_argument("--preflight-nll-abs-tol", type=float, default=0.035)
    p.add_argument("--preflight-acc-abs-tol", type=float, default=0.008)
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop if a checkpoint fails; otherwise save error and continue",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--make-plot", action="store_true")
    p.add_argument(
        "--force", action="store_true", help="Clear existing chunk output for selected checkpoints"
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="TEST ONLY: use synthetic dataset from legacy loader",
    )
    a = p.parse_args(argv)
    a.project = a.project.resolve()
    a.checkpoint_root = (
        a.project / "runs-augmented" if a.checkpoint_root is None else a.checkpoint_root
    ).resolve()
    a.out = (a.project / "outputs/epsilon" if a.out is None else a.out).resolve()
    if a.samples <= 0 or a.q < 2 or a.batch <= 0 or a.chunk_size <= 0:
        raise ValueError("samples,q,batch,chunk-size must be positive")
    if a.pgd_steps < 0 or a.pgd_restarts < 0 or a.random_attacks < 0:
        raise ValueError("attack budgets must be nonnegative")
    a.eps = [float(v) for v in a.eps_grid.split(",")]
    if a.eps[0] != 0 or sorted(set(a.eps)) != a.eps or any(v < 0 for v in a.eps):
        raise ValueError("eps-grid needs 0, sorted ascending, unique, nonnegative")
    if a.nu <= 0 or a.eta <= 0:
        raise ValueError("nu, eta must be strictly positive")
    return a


def canon(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)):
        for y in reversed(x):
            if torch.is_tensor(y) and y.ndim == 2:
                return y
    if isinstance(x, dict):
        for k in ("logits", "output", "predictions"):
            if k in x:
                return canon(x[k])
    raise TypeError(f"Cannot extract logits from model output {type(x)}")


def logits_forward(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "integrate"):
        return canon(model.integrate(x))
    return canon(model(x))


def positive_caps(h, eps, nu, eta):
    h = np.asarray(h, np.float64)
    if np.any(h <= 0):
        raise ValueError("Non-monotone observation times")
    return np.minimum.reduce((np.full_like(h, eps), nu * h / PHI_D1, eta * h * h / PHI_D2))


def make_ref(raw: np.ndarray, indices: np.ndarray, q: int, method: str):
    """All channels measured; time is normalized to [0,1] and never added/perturbed."""
    inds = np.asarray(indices, int)
    t = inds / (len(raw) - 1)
    obs = np.asarray(raw, dtype=np.float64)[inds]
    uu = np.arange(q, dtype=np.float64) / q
    ts = np.concatenate([(t[:-1, None] + np.diff(t)[:, None] * uu[None, :]).reshape(-1), t[-1:]])
    if method == "natural":
        path = CubicSpline(t, obs, axis=0, bc_type="natural")(ts)
    elif method == "pchip":
        path = PchipInterpolator(t, obs, axis=0)(ts)
    elif method == "linear":
        path = np.column_stack([np.interp(ts, t, obs[:, j]) for j in range(3)])
    elif method == "hermite":
        # The same cubic order with measured secant derivatives (explicit, not silently 'natural').
        from scipy.interpolate import CubicHermiteSpline

        slopes = np.gradient(obs, t, axis=0, edge_order=2)
        path = CubicHermiteSpline(t, obs, slopes, axis=0)(ts)
    else:
        raise ValueError(method)
    path = np.asarray(path, dtype=np.float32)
    path[::q] = obs.astype(np.float32)
    return path, np.diff(t)


def refs_batch(paths, ids, nobs, regime, q, interp, mask_seed):
    refs = []
    hs = []
    for j in ids:
        raw = paths[int(j)]
        if nobs > len(raw):
            raise ValueError("Not enough dense samples for requested nobs")
        inds = init_indices(len(raw), nobs, regime, mask_seed + int(j) * 7919)
        ref, h = make_ref(raw, inds, q, interp)
        refs.append(ref)
        hs.append(h)
    return torch.from_numpy(np.stack(refs)), np.stack(hs)


def project_ball(a, caps):
    norms = a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return a * torch.minimum(torch.ones_like(norms), caps[..., None] / norms)


def random_ball(caps, gen, device):
    b, g = caps.shape
    z = torch.randn((b, g, 3), generator=gen, device="cpu")
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    r = torch.rand((b, g, 1), generator=gen, device="cpu").sqrt()  # perturb radial distribution
    return z.to(device) * r.to(device) * caps[..., None]


def sample_nll(logits, y):
    return F.cross_entropy(logits, y, reduction="none")


def observe(model, ref, y):
    with torch.no_grad():
        lg = logits_forward(model, ref)
        return lg.detach(), int(ref.shape[0])


def attack_batch(model, ref, y, caps, q, steps, restarts, nrandom, rand_seed):
    """PGD + independent random-search over the SAME bounded C2 full-path family.

    Return initial predictions, whether any adversarial wrong label was found,
    whether model prediction was flipped, worst-found (rival - true) margin,
    and baseline logits. Non-adversarial correct samples are counted as robust.
    """
    b, g = caps.shape
    dev = ref.device
    gen = torch.Generator("cpu")
    gen.manual_seed(int(rand_seed) % (2**63 - 1))
    with torch.no_grad():
        clean = logits_forward(model, ref)
        initial = clean.argmax(-1)
    worst = torch.full((b,), -float("inf"), device=dev)
    ever_wrong = (initial != y).clone()
    ever_flipped = torch.zeros(b, device=dev, dtype=torch.bool)

    def scan(lg):
        nonlocal worst, ever_wrong, ever_flipped
        pred = lg.argmax(-1)
        ever_wrong |= pred != y
        ever_flipped |= pred != initial
        other = lg.clone()
        other.scatter_(1, y[:, None], float("-inf"))
        adversarial_margin = other.max(-1).values - lg.gather(1, y[:, None]).squeeze(1)
        worst = torch.maximum(worst, adversarial_margin)

    with torch.no_grad():
        scan(clean)
    for _ in range(nrandom):
        alpha = random_ball(caps, gen, dev)
        with torch.no_grad():
            scan(logits_forward(model, attack_coefficients_bump(ref, alpha, q)))

    for _ in range(restarts):
        alpha = random_ball(caps, gen, dev).detach()
        with torch.no_grad():
            scan(logits_forward(model, attack_coefficients_bump(ref, alpha, q)))
        for step in range(steps):
            alpha = alpha.detach().requires_grad_(True)
            if not torch.is_grad_enabled():
                raise RuntimeError("PGD called under no_grad / inference_mode, invalid attack")
            logits = logits_forward(model, attack_coefficients_bump(ref, alpha, q))
            adversarial_logits = logits.clone()
            adversarial_logits.scatter_(1, y[:, None], float("-inf"))
            adversarial_margin = adversarial_logits.max(-1).values - logits.gather(
                1, y[:, None]
            ).squeeze(1)
            grad = torch.autograd.grad(adversarial_margin.sum(), alpha)[0].detach()
            direction = grad / grad.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            alpha = project_ball(
                alpha.detach() + (2.5 / float(max(1, steps))) * caps[:, :, None] * direction, caps
            ).detach()
            with torch.no_grad():
                scan(logits_forward(model, attack_coefficients_bump(ref, alpha, q)))
    return (
        initial.detach().cpu().numpy(),
        ever_wrong.detach().cpu().numpy(),
        ever_flipped.detach().cpu().numpy(),
        worst.detach().cpu().numpy(),
        clean.detach().cpu().numpy(),
    )


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def preflight_run(model, ds, cfg, a, output):
    """Reproduce canonical full-test metrics from original run BEFORE PGD.

    Works independently of the test mask seeding because uniform grid has no randomness.
    Strict tolerance detects wrong model, wrong normalizer, wrong spline, wrong label map.
    """
    old = Path(cfg["out"]) / "test_canonical.csv"
    if not old.exists():
        # Original out is an absolute path on *cluster*, often same as local path.
        old = (
            a.checkpoint_root
            / f"rho_{cfg['rho']}"
            / cfg["arch"]
            / cfg["arm"]
            / f"seed_{cfg['seed']}"
            / "test_canonical.csv"
        )
    if not old.exists():
        raise FileNotFoundError(f"Cannot preflight against missing {old}")
    records = read_csv_rows(old)
    entry = next((x for x in records if x["regime"] == "uniform_9"), None)
    if entry is None:
        raise ValueError(f"Missing uniform_9 from {old}")
    all_logits = []
    device = next(model.parameters()).device
    test_ids = np.arange(len(ds.test))
    labels = np.asarray(ds.y_test)
    for st in range(0, len(test_ids), a.batch):
        ix = test_ids[st : st + a.batch]
        rr, _ = refs_batch(ds.test, ix, 9, "uniform", int(cfg["microsteps"]), a.interp, mask_seed=0)
        with torch.no_grad():
            ls = logits_forward(model, rr.to(device))
        all_logits.append(ls.detach().cpu())
    raw = torch.cat(all_logits)
    nll = float(F.cross_entropy(raw, torch.tensor(labels, dtype=torch.long)).item())
    acc = float((raw.argmax(1).numpy() == labels).mean())
    exp_nll = float(entry["nll"])
    exp_acc = float(entry["accuracy"])
    out = dict(
        expected_nll=exp_nll,
        expected_acc=exp_acc,
        observed_nll=nll,
        observed_acc=acc,
        abs_nll_difference=abs(nll - exp_nll),
        abs_acc_difference=abs(acc - exp_acc),
        passes=abs(nll - exp_nll) <= a.preflight_nll_abs_tol
        and abs(acc - exp_acc) <= a.preflight_acc_abs_tol,
        source=str(old),
        canonical_method=a.interp,
        canonical_microsteps=int(cfg["microsteps"]),
        n=int(len(ds.test)),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight.json").write_text(json.dumps(out, indent=2))
    print(
        "[PREFLIGHT]",
        cfg["arch"],
        cfg["arm"],
        "rho",
        cfg["rho"],
        "seed",
        cfg["seed"],
        out,
        flush=True,
    )
    if not out["passes"]:
        msg = (
            f"Canonical preflight did NOT match original checkpoint evaluation. "
            f"expected NLL={exp_nll:.6f}, acc={exp_acc:.6f}; got NLL={nll:.6f}, acc={acc:.6f}. "
            f"Likely interpolation, model API, or normalization mismatch. "
            f"Change --interp / --q, or adapt model loader; do NOT report epsilon numbers until this matches."
        )
        if a.preflight == "strict":
            raise RuntimeError(msg)
        print("WARNING:", msg, flush=True)
    return out


def selected(p, a):
    parts = p.relative_to(a.checkpoint_root).parts
    if len(parts) < 5 or parts[0].startswith("rho_") is False:
        return False
    rho = parts[0][len("rho_") :]
    arch = parts[1]
    arm = parts[2]
    seed = parts[3]
    if a.rhos != "all" and rho not in a.rhos.split(","):
        return False
    if a.archs != "all" and arch not in a.archs.split(","):
        return False
    if a.arms != "all" and arm not in a.arms.split(","):
        return False
    if a.seeds != "all" and seed not in ["seed_" + v for v in a.seeds.split(",")]:
        return False
    return True


def get_cases(a):
    files = sorted(
        p for p in a.checkpoint_root.glob("rho_*/*/*/seed_*/config.json") if selected(p, a)
    )
    print("[DISCOVERY]", len(files), "checkpoint configurations", flush=True)
    if not files:
        raise FileNotFoundError(f"No runs found under {a.checkpoint_root}; check paths and filters")
    res = []
    for cfgf in files:
        cfg = json.loads(cfgf.read_text())
        path = cfgf.parent / "best.pt"
        if not path.exists():
            print("[MISSING CHECKPOINT]", path, flush=True)
            continue
        res.append((cfgf.parent, cfg, path))
    if not res:
        raise FileNotFoundError(
            "Config files exist but all best.pt are missing. Results CSV ZIP does NOT include weights."
        )
    return res


def check_normalization(ds, run_dir):
    original = run_dir / "regularity.json"
    if not original.exists():
        return
    old = json.loads(original.read_text())["normalization"]
    if not np.allclose(ds.norm_mean, old["mean"], rtol=0, atol=2e-6) or not np.allclose(
        ds.norm_std, old["std"], rtol=0, atol=2e-6
    ):
        raise RuntimeError(
            f"Dataset normalization differs from {original}, dataset split must match original training exactly!"
        )


def audit_one(run_dir, cfg, ck, ds, a, device, ids):
    rho_dir = run_dir.relative_to(a.checkpoint_root)
    out = a.out / rho_dir
    out.mkdir(parents=True, exist_ok=True)
    runmeta = dict(
        ck=str(ck.resolve()),
        sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        ck_size=ck.stat().st_size,
        ck_mtime_ns=ck.stat().st_mtime_ns,
        project=str(a.project),
        config=cfg,
        seed=int(cfg["seed"]),
        nobs=a.nobs,
        regimes=a.regimes,
        eps=a.eps,
        nu=a.nu,
        eta=a.eta,
        q=a.q,
        interp=a.interp,
        samples=list(map(int, ids)),
        batch=a.batch,
        pgd_steps=a.pgd_steps,
        pgd_restarts=a.pgd_restarts,
        random_attacks=a.random_attacks,
        chunk_size=a.chunk_size,
    )
    configpath = out / "epsilon_audit_config.json"
    chunkdir = out / "chunks"
    if configpath.exists():
        old = json.loads(configpath.read_text())
        if old != runmeta and not a.force:
            raise RuntimeError(
                f"Config mismatch: {configpath}. Use new --out or --force, not mixed results."
            )
    if a.force and chunkdir.exists():
        for fn in chunkdir.glob("*.csv"):
            fn.unlink()
    configpath.write_text(json.dumps(runmeta, indent=2, sort_keys=True))
    from ncde.checkpoints import load_network

    model = load_network(ck, cfg, device, len(ds.labels), frozen=True)
    if a.preflight != "off":
        preflight_run(model, ds, cfg, a, out)
    results = []
    n_new = 0
    for regime in a.regimes.split(","):
        if regime not in ("uniform", "irregular"):
            raise ValueError(regime)
        for start in range(0, len(ids), a.chunk_size):
            chunk_path = chunkdir / f"{regime}_{start:05d}.csv"
            if chunk_path.exists():
                existing = read_csv_rows(chunk_path)
                if len(existing) == min(a.chunk_size, len(ids) - start) * len(a.eps):
                    for item in existing:
                        for key in ("test_id", "seed", "obs"):
                            item[key] = int(item[key])
                        item["rho"] = str(cfg["rho"])
                    results.extend(existing)
                    continue
            local_ids = ids[start : start + a.chunk_size]
            chunk = []
            for st in range(0, len(local_ids), a.batch):
                case_ids = local_ids[st : st + a.batch]
                x, h = refs_batch(ds.test, case_ids, a.nobs, regime, a.q, a.interp, mask_seed=12345)
                ref = x.to(device)
                y = torch.tensor(ds.y_test[case_ids], device=device, dtype=torch.long)
                with torch.no_grad():
                    clean = logits_forward(model, ref)
                clean_np = clean.detach().cpu().numpy()
                nll = sample_nll(clean, y).detach().cpu().numpy()
                clean_pred = clean_np.argmax(-1)
                for eps in a.eps:
                    caps = torch.tensor(
                        positive_caps(h, eps, a.nu, a.eta), device=device, dtype=torch.float32
                    )
                    if eps == 0:
                        wrong = clean_pred != np.asarray(ds.y_test[case_ids])
                        flip = np.zeros(len(case_ids), bool)
                        margin = []
                        for j in range(len(case_ids)):
                            logits = clean_np[j].copy()
                            t = logits[int(y[j])]
                            logits[int(y[j])] = -np.inf
                            margin.append(float(t - logits.max()))
                        worst_margin = -np.asarray(margin)
                    else:
                        pred, wrong, flip, worst_margin, _ = attack_batch(
                            model,
                            ref,
                            y,
                            caps,
                            a.q,
                            a.pgd_steps,
                            a.pgd_restarts,
                            a.random_attacks,
                            rand_seed=int(1e6 * eps)
                            + int(case_ids[0]) * 1000003
                            + a.nobs * 21
                            + (0 if regime == "irregular" else 1),
                        )
                    for k, case in enumerate(case_ids):
                        correct = int(clean_pred[k]) == int(y[k].item())
                        chunk.append(
                            dict(
                                rho=str(cfg["rho"]),
                                arch=str(cfg["arch"]),
                                arm=str(cfg["arm"]),
                                seed=int(cfg["seed"]),
                                regime=regime,
                                obs=int(a.nobs),
                                test_id=int(case),
                                eps=float(eps),
                                label=int(y[k]),
                                clean_pred=int(clean_pred[k]),
                                clean_correct=int(correct),
                                clean_nll=float(nll[k]),
                                attacked_wrong_any=int(wrong[k]),
                                prediction_flipped_any=int(flip[k]),
                                empirical_robust_correct=int(correct and not bool(wrong[k])),
                                max_found_rival_minus_true_margin=float(worst_margin[k]),
                                epsilon_coeff_budget_max=float(caps[k].max()),
                                perturbation_family="C2 full-path bumps; observed knots fixed",
                                certificate_status="NOT_CERTIFIED",
                            )
                        )
            write_csv(chunk_path, chunk)
            results.extend(chunk)
            n_new += len(local_ids)
            print(
                f"[AUDIT] {rho_dir}: {regime} +{len(local_ids)} new; {start + len(local_ids)}/{len(ids)}",
                flush=True,
            )
    # Attach first OBSERVED flip radius on this eps grid, not a certificate.
    import pandas as pd

    done = pd.DataFrame(results)
    for col in (
        "test_id",
        "eps",
        "prediction_flipped_any",
        "empirical_robust_correct",
        "clean_correct",
    ):
        done[col] = pd.to_numeric(done[col])
    radii = {}
    for (reg, case), g in done.groupby(["regime", "test_id"]):
        f = g.loc[g["prediction_flipped_any"] > 0, "eps"]
        # Adversarial error among originally correct cases only.
        fail = g.loc[(g["clean_correct"] > 0) & (g["empirical_robust_correct"] == 0), "eps"]
        radii[(reg, case)] = (
            float(f.min()) if len(f) else float("nan"),
            float(fail.min()) if len(fail) else float("nan"),
        )
    for row in results:
        f, fail = radii[(row["regime"], int(row["test_id"]))]
        row["smallest_tested_prediction_flip_eps"] = f
        row["smallest_tested_robust_failure_eps"] = fail
    write_csv(out / "per_example_eps.csv", results)
    df = pd.DataFrame(results)
    for col in (
        "eps",
        "clean_correct",
        "empirical_robust_correct",
        "clean_nll",
        "attacked_wrong_any",
        "prediction_flipped_any",
    ):
        df[col] = pd.to_numeric(df[col])
    summary = df.groupby(
        ["rho", "arch", "arm", "seed", "regime", "obs", "eps"], as_index=False
    ).agg(
        samples=("test_id", "nunique"),
        clean_acc=("clean_correct", "mean"),
        clean_nll=("clean_nll", "mean"),
        empirical_robust_acc=("empirical_robust_correct", "mean"),
        adversarial_error_fraction=("attacked_wrong_any", "mean"),
        any_class_flip_fraction=("prediction_flipped_any", "mean"),
    )
    write_csv(out / "summary_eps.csv", summary.to_dict("records"))
    (out / "AUDIT_COMPLETE.txt").write_text(
        "Experiment completed. PGD/random-search results only, NOT CERTIFIED.\n"
    )
    print("[COMPLETE]", rho_dir, "new cases", n_new, flush=True)
    return summary


def collect(a):
    import pandas as pd

    runs = list(a.out.glob("rho_*/*/*/seed_*/summary_eps.csv"))
    if not runs:
        return None
    frames = [pd.read_csv(f) for f in runs]
    full = pd.concat(frames, ignore_index=True)
    full.to_csv(a.out / "summary_all_models.csv", index=False)
    files = sorted(a.out.glob("rho_*/*/*/seed_*/per_example_eps.csv"))
    paired = []
    if files:
        frame = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
        for rhs in ("random", "baseline"):
            for lhs in ("bracket", "bracket_reg", "bracket_reg_aug"):
                x = frame[frame.arm == lhs]
                y = frame[frame.arm == rhs]
                keys = ["rho", "arch", "seed", "regime", "obs", "test_id", "eps"]
                joins = x.merge(y, on=keys, suffixes=("_a", "_b"))
                for key, g in joins.groupby(["rho", "arch", "seed", "regime", "eps"]):
                    delta = (g.empirical_robust_correct_a - g.empirical_robust_correct_b).to_numpy(
                        float
                    )
                    if not len(delta):
                        continue
                    rng = np.random.default_rng(20261209 + int(float(key[-1]) * 1e6) + int(key[2]))
                    bs = []
                    for _ in range(500):
                        bs.append(float(delta[rng.integers(0, len(delta), size=len(delta))].mean()))
                    ci = np.quantile(bs, [0.025, 0.975])
                    paired.append(
                        dict(
                            rho=key[0],
                            arch=key[1],
                            seed=key[2],
                            regime=key[3],
                            eps=key[4],
                            method=lhs,
                            baseline=rhs,
                            n=len(delta),
                            paired_robust_accuracy_gain=float(delta.mean()),
                            ci_low=float(ci[0]),
                            ci_high=float(ci[1]),
                        )
                    )
        if paired:
            pd.DataFrame(paired).to_csv(a.out / "paired_bracket_vs_controls.csv", index=False)
    if a.make_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for (rho, arch, regime), g in full.groupby(["rho", "arch", "regime"]):
            fig, ax = plt.subplots(figsize=(8, 5))
            for arm, d in g.groupby("arm"):
                mean = d.groupby("eps").empirical_robust_acc.mean().sort_index()
                ax.plot(mean.index, mean.values, marker="o", label=arm)
            ax.set(
                xlabel="ε: sup-norm C2 perturbation budget",
                ylabel="Empirical robust accuracy",
                title=f"{arch}  rho {rho}  {regime}  (seed avg)",
            )
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(a.out / f"robust_{rho}_{arch}_{regime}.png", dpi=180)
            plt.close(fig)
    print("[AGGREGATE]", len(runs), "model summaries written to", a.out, flush=True)
    return full


def main(argv=None):
    a = parse_args(argv)
    if str(a.out).startswith(str(a.checkpoint_root) + "/"):
        raise ValueError("Output directory must be separate from OLD results_full/checkpoints")
    cases = get_cases(a)
    ids_all = None
    ds_cache = {}
    device = resolve_device(a.device)
    failures = []
    print(
        "[THREAT] phi(u)=64u^3(1-u)^3; each observed gap alpha_i in R3; "
        "||alpha_i|| <= min(eps, nu*h_i/3.5, eta*h_i^2/25). "
        "This is EMPIRICAL robustness within a fixed bump family, not a proof over all paths.",
        flush=True,
    )
    if a.dry_run:
        print("dry-run examples:", *[str(c[0]) for c in cases[:8]], sep="\n")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for num, (run_dir, cfg, ck) in enumerate(cases, 1):
        try:
            key = int(cfg["seed"])
            if key not in ds_cache:
                if a.synthetic:
                    from ncde.data import load_synthetic

                    ds = load_synthetic(seed=20261105 + key)
                else:
                    dataset = a.data or a.project / "data" / "CharacterTrajectories.zip"
                    if a.data is None and not dataset.exists():
                        dataset = Path(cfg.get("data", dataset))
                    ds = load_data(dataset, seed=20261105 + key, channels=3)
                ds_cache[key] = ds
            ds = ds_cache[key]
            check_normalization(ds, run_dir)
            n = min(a.samples, len(ds.test))
            if ids_all is None:
                ids_all = np.sort(
                    np.random.default_rng(20261208).choice(len(ds.test), size=n, replace=False)
                )
            print(f"[RUN {num}/{len(cases)}] {run_dir} test={n}", flush=True)
            audit_one(run_dir, cfg, ck, ds, a, device, ids_all)
        except Exception as exc:
            msg = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            err_out = a.out / run_dir.relative_to(a.checkpoint_root)
            err_out.mkdir(parents=True, exist_ok=True)
            (err_out / "AUDIT_ERROR.txt").write_text(msg)
            failures.append(dict(run=str(run_dir.relative_to(a.checkpoint_root)), error=repr(exc)))
            print(
                "[FAILED]",
                run_dir,
                repr(exc),
                "\nTraceback saved to",
                err_out / "AUDIT_ERROR.txt",
                flush=True,
            )
            if a.fail_fast:
                raise
    collect(a)
    if failures:
        write_csv(a.out / "failed_runs.csv", failures)
        raise SystemExit(
            f"{len(failures)} checkpoint(s) FAILED validation/audit. See {a.out / 'failed_runs.csv'} and per-model AUDIT_ERROR.txt"
        )
