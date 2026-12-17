#!/usr/bin/env python3
"""Post-hoc mechanism audit of Neural CDE Lie-bracket coefficients.

For each observed gap, decompose c_p(t)=<lambda_t, [V_j,V_k](z_t)>:
  C=||c||_2 = ||lambda||_2 * ||B||_F * alignment,
  alignment=||B lambda||_2/(||lambda||_2 ||B||_F) in [0,1].
Also decompose each bracket into DV_k V_j - DV_j V_k.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from ncde.brackets import brackets_batch, pair_indices, predicted_pair_target
from ncde.checkpoints import digest, discover, load_network, resolve_data
from ncde.data import load_data, load_synthetic
from ncde.model import NeuralCDE
from ncde.paths import observed_reference
from ncde.runtime import resolve_device, write_csv

EPS = 1e-12


def opts(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py sensitivity")
    p.add_argument("--data", type=Path)
    p.add_argument("--seeds", help="Comma-separated seed filter")
    p.add_argument("--checkpoint-root", "--root", dest="root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("mechanism"))
    p.add_argument("--nobs", default="13,17", help="Comma separated observation counts")
    p.add_argument("--regimes", default="uniform,irregular", help="uniform,irregular or both")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--microsteps", type=int, default=8)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument(
        "--target-pair",
        choices=["shared", "own"],
        default="shared",
        help="shared: same class pair from dense+linear anchor; own: each model own top-2",
    )
    p.add_argument("--example-plots", type=int, default=1, help="Per model/setting")
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--self-check",
        action="store_true",
        help="Run a standalone synthetic mathematical identity check",
    )
    return p.parse_args(argv)


def bracket_terms(field, z):
    """For state z[G,H], return [G,3,H] tensors u=DV_k V_j, v=DV_j V_k."""
    with torch.no_grad():
        h = torch.tanh(field.fc1(z))
        dh = 1 - h.square()
        vfields = field(z)  # [G,H,d]
        directional = torch.einsum("wh,ghd->gwd", field.fc1.weight, vfields)
        weights = field.fc2.weight.reshape(field.hidden, field.channels, field.width)
        plus = []
        minus = []
        for j, k in pair_indices(field.channels):
            plus.append(
                field.gain * torch.einsum("hw,gw->gh", weights[:, k, :], dh * directional[:, :, j])
            )
            minus.append(
                field.gain * torch.einsum("hw,gw->gh", weights[:, j, :], dh * directional[:, :, k])
            )
        return torch.stack(plus, dim=1), torch.stack(minus, dim=1)


def factorization(model, states, logits, n_gaps, microsteps, target_pair=None):
    """Compute exact computational-graph adjoint and analytic MLP Lie brackets."""
    with torch.enable_grad():
        if target_pair is None:
            margin, top, runner = predicted_pair_target(logits)
        else:
            ia, ib = target_pair
            top = torch.tensor([ia], device=logits.device, dtype=torch.long)
            runner = torch.tensor([ib], device=logits.device, dtype=torch.long)
            margin = logits[:, ia] - logits[:, ib]
        start_states = [states[i * microsteps] for i in range(n_gaps)]
        grads = torch.autograd.grad(
            margin.sum(), start_states + [states[-1]], retain_graph=False, create_graph=False
        )
    lam = torch.stack([x.detach()[0] for x in grads[:-1]])  # [G,H]
    lam_t = grads[-1].detach()[0]
    z = torch.stack([x.detach()[0] for x in start_states])
    plus, minus = bracket_terms(model.field, z)
    with torch.no_grad():
        hidden_activation = torch.tanh(model.field.fc1(z))
        tanh_derivative_mean = (1 - hidden_activation.square()).mean(dim=-1)
        field_norm = torch.linalg.vector_norm(model.field(z).flatten(1), dim=-1)
        state_norm = torch.linalg.vector_norm(z, dim=-1)
    b = plus - minus  # [G,P,H]
    c = torch.einsum("gh,gph->gp", lam, b)
    B = torch.linalg.vector_norm(b.flatten(1), dim=-1)
    L = torch.linalg.vector_norm(lam, dim=-1)
    C = torch.linalg.vector_norm(c, dim=-1)
    alignment = torch.where(L * B > EPS, C / (L * B).clamp_min(EPS), 0).clamp(0, 1)
    reconstructed = L * B * alignment
    err = (C - reconstructed).abs().max().item()
    if not torch.isfinite(C).all() or err > max(5e-5, 1e-4 * float(C.max().item())):
        raise RuntimeError(f"Bad factorization: max_abs_error={err}")
    # Sanity-check the field-bracket implementation used by the original study.
    b_ref = brackets_batch(model.field, z[None])[0].detach()
    if not torch.allclose(b, b_ref, rtol=3e-4, atol=5e-6):
        raise RuntimeError("Analytic bracket decomposition disagrees with bracket_ops")
    return dict(
        lam=lam.cpu().numpy(),
        lam_T=lam_t.cpu().numpy(),
        plus=plus.cpu().numpy(),
        minus=minus.cpu().numpy(),
        b=b.cpu().numpy(),
        c=c.cpu().numpy(),
        B=B.cpu().numpy(),
        L=L.cpu().numpy(),
        C=C.cpu().numpy(),
        alignment=alignment.cpu().numpy(),
        tanh_derivative_mean=tanh_derivative_mean.cpu().numpy(),
        field_norm=field_norm.cpu().numpy(),
        state_norm=state_norm.cpu().numpy(),
        top=int(top.item()),
        runner=int(runner.item()),
        baseline_margin=float(margin.detach().item()),
        max_factorization_error=err,
    )


def spearman(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 4 or np.ptp(x[valid]) < 1e-12 or np.ptp(y[valid]) < 1e-12:
        return float("nan")
    return float(spearmanr(x[valid], y[valid]).statistic)


def time_slope(t, x):
    """OLS slope of log(x) versus time, defined only for strictly positive values."""
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(t) & np.isfinite(x) & (x > EPS)
    if valid.sum() < 4:
        return float("nan")
    t = t[valid]
    x = np.log(x[valid])
    tt = t - t.mean()
    return float(np.dot(tt, x) / max(np.dot(tt, tt), EPS))


def mechanism_case(model, raw, sample, nobs, regime, cfg, q, device, target_pair=None):
    # Exact same held-out sample IDs and reference-sampling seeds as hotspots.py.
    ref0 = observed_reference(
        raw,
        nobs,
        regime,
        seed=60697 + 7919 * sample + 31 * nobs,
        kind=cfg["interp"],
        steps_per_gap=q,
    )
    ref = torch.as_tensor(ref0["control"][None], device=device)
    states, logits = model.integrate(ref, return_states=True)
    t = ref0["times"]
    length = ref0["lengths"]
    mid = (t[1:] + t[:-1]) / 2
    G = len(length)
    f = factorization(model, states, logits, G, q, target_pair=target_pair)
    own_top2 = logits.detach()[0].topk(2).indices.tolist()
    L = f["L"]
    B = f["B"]
    A = f["alignment"]
    C = f["C"]
    c = f["c"]
    b = f["b"]
    ref_readout_norm = np.linalg.norm(f["lam_T"])
    data = dict(
        mode=cfg["train_mode"],
        interp=cfg["interp"],
        seed=int(cfg["seed"]),
        nobs=nobs,
        regime=regime,
        sample=sample,
        gaps=G,
        class_pair=f"{f['top']}-{f['runner']}",
        baseline_margin=f["baseline_margin"],
        pair_mode="shared" if target_pair is not None else "own",
        own_top2=f"{own_top2[0]}-{own_top2[1]}",
        same_pair_as_own=int(own_top2 == [f["top"], f["runner"]]),
    )
    ints = []
    for i in range(G):
        row = dict(
            **data,
            gap=i,
            t_left=t[i],
            t_mid=mid[i],
            t_right=t[i + 1],
            length=length[i],
            lambda_norm=L[i],
            lambda_terminal_norm=ref_readout_norm,
            transport_gain=L[i] / max(ref_readout_norm, EPS),
            bracket_fro=B[i],
            alignment=A[i],
            C=C[i],
            mean_tanh_derivative=f["tanh_derivative_mean"][i],
            field_norm=f["field_norm"][i],
            state_norm=f["state_norm"][i],
            c01=c[i, 0],
            c02=c[i, 1],
            c12=c[i, 2],
        )
        for p, (j, k) in enumerate(pair_indices(3)):
            bv = b[i, p]
            pn = f["plus"][i, p]
            mn = f["minus"][i, p]
            bn = np.linalg.norm(bv)
            den = L[i] * bn
            row.update(
                {
                    f"b{j}{k}_norm": bn,
                    f"cos{j}{k}": np.dot(f["lam"][i], bv) / den if den > EPS else 0.0,
                    f"plus{j}{k}_norm": np.linalg.norm(pn),
                    f"minus{j}{k}_norm": np.linalg.norm(mn),
                    f"bracket{j}{k}_cancellation": bn
                    / max(np.linalg.norm(pn) + np.linalg.norm(mn), EPS),
                }
            )
        ints.append(row)
    measures = {
        "C": C,
        "lambda": L,
        "bracket": B,
        "alignment": A,
        "transport_gain": np.array([row["transport_gain"] for row in ints]),
        "mean_tanh_derivative": f["tanh_derivative_mean"],
        "field_norm": f["field_norm"],
        "state_norm": f["state_norm"],
        "c01_abs": np.abs(c[:, 0]),
        "c02_abs": np.abs(c[:, 1]),
        "c12_abs": np.abs(c[:, 2]),
        "c01_signed": c[:, 0],
        "c02_signed": c[:, 1],
        "c12_signed": c[:, 2],
    }
    case = dict(**data)
    for name, value in measures.items():
        case[f"rho_time_{name}"] = spearman(mid, value)
        case[f"rho_length_{name}"] = spearman(length, value)
    for name, x in [("C", C), ("lambda", L), ("bracket", B), ("alignment", A)]:
        case[f"logslope_{name}"] = time_slope(mid, x)
    vals = [case[f"logslope_{name}"] for name in ("C", "lambda", "bracket", "alignment")]
    case["logslope_identity_residual"] = (
        (vals[0] - sum(vals[1:])) if all(np.isfinite(v) for v in vals) else np.nan
    )
    # Top3 of pure c versus local field/adjoint factors. This is diagnostic, not causality.
    topc = np.argsort(-C)[: min(3, G)]
    case["top3_C_early_fraction"] = float(np.mean(mid[topc] < 1 / 3))
    for name, value in [("lambda", L), ("bracket", B), ("alignment", A)]:
        sel = np.argsort(-value)[: min(3, G)]
        case["top3_C_overlap_" + name] = int(len(set(topc) & set(sel)))
    return ints, case


def plot_case(path, ints, case):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([v["t_mid"] for v in ints])
    h = np.array([v["length"] for v in ints])
    C = np.array([v["C"] for v in ints])
    L = np.array([v["lambda_norm"] for v in ints])
    B = np.array([v["bracket_fro"] for v in ints])
    A = np.array([v["alignment"] for v in ints])
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for k in ("c01", "c02", "c12"):
        ax[0].plot(t, [v[k] for v in ints], "o-", label=k, ms=3)
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].set_ylabel("Signed c")
    ax[0].legend(ncol=3, fontsize=9)
    for a, name in ((L, "||lambda||"), (B, "||brackets||_F"), (C, "||c||")):
        ax[1].plot(t, a, "o-", label=name, ms=3)
    ax[1].set_yscale("symlog", linthresh=1e-4)
    ax[1].set_ylabel("Norm (symlog)")
    ax[1].legend(fontsize=9)
    ax[2].plot(t, A, "o-", color="tab:purple", label="alignment = C/(L*B)")
    ax[2].set_ylim(-0.03, 1.05)
    ax[2].set_ylabel("Alignment")
    ax[2].legend(fontsize=9)
    ax[3].bar(t, h, width=h * 0.8, color="gray", alpha=0.6)
    ax[3].set_ylabel("Gap length")
    ax[3].set_xlabel("Normalized original time")
    for i in np.argsort(-C)[: min(3, len(C))]:
        for a in ax:
            a.axvspan(ints[i]["t_left"], ints[i]["t_right"], alpha=0.12, color="orange")
    for a in ax:
        a.grid(alpha=0.12)
    fig.suptitle(
        f"{case['mode']}/{case['interp']}/seed{case['seed']}  nobs={case['nobs']}  {case['regime']}  sample={case['sample']}"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summarize(out, rows, cases):
    import pandas as pd

    iv = pd.DataFrame(rows)
    cs = pd.DataFrame(cases)
    if cs.empty:
        return
    cs.to_csv(out / "cases.csv", index=False)
    iv.to_csv(out / "intervals.csv", index=False)
    grouping = ["mode", "interp", "nobs", "regime"]
    cols = [
        x
        for x in cs.columns
        if x.startswith("rho_time_") or x.startswith("logslope_") or x.startswith("top3_C_")
    ]
    gseed = cs.groupby(grouping + ["seed"], sort=True)[cols].median(numeric_only=True).reset_index()
    gseed.to_csv(out / "by_seed.csv", index=False)
    summary = gseed.groupby(grouping, sort=True)[cols].median(numeric_only=True).reset_index()
    summary["seeds"] = gseed.groupby(grouping).size().values
    summary.to_csv(out / "summary.csv", index=False)
    # Normalized temporal profiles: case normalization avoids a few large-logit examples dominating.
    piv = []
    num_bins = 12
    norm_by = ["lambda_norm", "bracket_fro", "alignment", "C", "transport_gain"]
    for key, sub in iv.groupby(grouping + ["seed", "sample"], sort=True):
        subs = sub.copy()
        subs["bin"] = np.minimum((subs["t_mid"] * num_bins).astype(int), num_bins - 1)
        for n in norm_by:
            den = max(float(np.median(subs[n])), EPS)
            subs[f"{n}_rel"] = subs[n] / den
        agg = subs.groupby("bin")[[f"{n}_rel" for n in norm_by]].median()
        for bin_id, ss in agg.iterrows():
            piv.append(
                dict(
                    zip(grouping + ["seed", "sample"], key),
                    bin=int(bin_id),
                    time_center=(bin_id + 0.5) / num_bins,
                    **ss.to_dict(),
                )
            )
    pf = pd.DataFrame(piv)
    pf.to_csv(out / "profiles_per_case.csv", index=False)
    profile = (
        pf.groupby(grouping + ["bin", "time_center"])
        .agg(**{f"{n}_median": (f"{n}_rel", "median") for n in norm_by})
        .reset_index()
    )
    profile.to_csv(out / "profiles_binned.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for nobs in sorted(cs.nobs.unique()):
        for regime in sorted(cs.regime.unique()):
            fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
            for mode in ("dense", "mixed"):
                for interp in ("linear", "cubic"):
                    d = profile[
                        (profile["mode"] == mode)
                        & (profile["interp"] == interp)
                        & (profile["nobs"] == nobs)
                        & (profile["regime"] == regime)
                    ]
                    if d.empty:
                        continue
                    label = f"{mode} + {interp}"
                    for axes, kind in zip(
                        ax.ravel(), ("lambda_norm", "bracket_fro", "alignment", "C")
                    ):
                        axes.plot(d.time_center, d[f"{kind}_median"], "o-", ms=3, label=label)
                        axes.set_title(kind + " (normalized by case median)")
                        axes.grid(alpha=0.15)
            ax[0, 0].legend(fontsize=8)
            fig.suptitle(f"Factorized Lie sensitivity — {regime}, {nobs} observations")
            fig.tight_layout()
            fig.savefig(out / f"factor_profiles_n{nobs}_{regime}.png", dpi=150)
            plt.close(fig)
            fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
            for idx, (mode, interp) in enumerate(
                (("dense", "linear"), ("dense", "cubic"), ("mixed", "linear"), ("mixed", "cubic"))
            ):
                d = gseed[
                    (gseed["mode"] == mode)
                    & (gseed["interp"] == interp)
                    & (gseed["nobs"] == nobs)
                    & (gseed["regime"] == regime)
                ]
                labels = ["lambda", "bracket", "alignment", "C"]
                v = [d[f"logslope_{k}"].median() if len(d) else np.nan for k in labels]
                ax[idx].bar(labels, v)
                ax[idx].axhline(0, color="black", lw=0.7)
                ax[idx].tick_params(axis="x", rotation=35)
                ax[idx].set_title(f"{mode} + {interp}")
                ax[idx].grid(axis="y", alpha=0.12)
            fig.suptitle(f"Log-slope contributions (median over seeds) — {regime}, n={nobs}")
            fig.tight_layout()
            fig.savefig(out / f"logslope_n{nobs}_{regime}.png", dpi=150)
            plt.close(fig)
    # Paired Dense-Mixed rows: same held-out sample, seed, interpolation and sampling schedule.
    key = ["interp", "seed", "nobs", "regime", "sample"]
    ca = cs[cs["mode"] == "dense"].set_index(key)
    cb = cs[cs["mode"] == "mixed"].set_index(key)
    common = ca.index.intersection(cb.index)
    paired = []
    for ix in common:
        da = ca.loc[ix]
        db = cb.loc[ix]
        vals = dict(zip(key, ix))
        for k in ("C", "lambda", "bracket", "alignment"):
            vals[f"delta_rho_time_{k}"] = db[f"rho_time_{k}"] - da[f"rho_time_{k}"]
            vals[f"delta_logslope_{k}"] = db[f"logslope_{k}"] - da[f"logslope_{k}"]
        paired.append(vals)
    write_csv(out / "paired_dense_mixed.csv", paired)
    print("[SUMMARY]", out / "summary.csv", "paired", len(paired), flush=True)


def self_check():
    import numpy as np

    from ncde.data import synthetic

    torch.manual_seed(4)
    raw, _ = synthetic(42, channels=3)
    model = (
        NeuralCDE(classes=4, hidden=12, width=19, channels=3, max_dx=0.4, min_substeps=1)
        .cpu()
        .eval()
    )
    t = observed_reference(raw[0], 8, "irregular", seed=18, kind="cubic", steps_per_gap=3)
    ref = torch.tensor(t["control"][None])
    states, logits = model.integrate(ref, return_states=True)
    f = factorization(model, states, logits, 7, 3)
    assert f["max_factorization_error"] < 1e-4
    assert np.all(f["alignment"] >= 0) and np.all(f["alignment"] <= 1.00001)
    assert np.all(np.isfinite(f["c"]))
    print("[SELF CHECK PASS] factorization, exact analytic brackets, adjoint, finite scores")


def main(argv=None):
    a = opts(argv)
    if a.self_check:
        return self_check()
    counts = [int(x) for x in a.nobs.split(",") if x.strip()]
    regs = [x.strip() for x in a.regimes.split(",") if x.strip()]
    if a.regimes == "both":
        regs = ["uniform", "irregular"]
    if not counts or not all(v >= 5 for v in counts):
        raise SystemExit("nobs must be >=5")
    if not set(regs) <= set(["uniform", "irregular"]):
        raise SystemExit("regimes must be uniform/irregular")
    a.out.mkdir(parents=True, exist_ok=True)
    # Resume markers are target-definition specific; do not silently reuse another audit.
    a.out = a.out / a.target_pair
    a.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(a.device)
    files = discover(a.root, a.seeds)
    if not files:
        raise SystemExit(f"No runs/*/*/seed_*/best.pt inside {a.root}")
    cache = {}
    anchor_models = {}
    anchor_pairs = {}
    anchor_cp = {}
    for checkpoint in files:
        anchor_cfg = json.loads((checkpoint.parent / "config.json").read_text())
        if anchor_cfg.get("train_mode") == "dense" and anchor_cfg.get("interp") == "linear":
            anchor_cp[int(anchor_cfg["seed"])] = checkpoint
    if a.target_pair == "shared" and any(
        int(json.loads((z.parent / "config.json").read_text())["seed"]) not in anchor_cp
        for z in files
    ):
        raise SystemExit(
            "Missing dense/linear anchor checkpoint for some seed; train Dense Linear for the requested seed or use --target-pair own"
        )
    allints = []
    allcases = []
    run_spec = {
        "nobs": counts,
        "regimes": regs,
        "samples": a.samples,
        "microsteps": a.microsteps,
        "target_pair": a.target_pair,
        "example_plots": a.example_plots,
    }
    for cp in files:
        cfg = json.loads((cp.parent / "config.json").read_text())
        key = "synthetic" if cfg.get("synthetic", False) else str(cfg.get("data", ""))
        if key not in cache:
            if key == "synthetic":
                ds = load_synthetic(seed=20261105, channels=3)
            else:
                file = resolve_data(cfg, a.data)
                ds = load_data(file, seed=20261105, channels=3)
            cache[key] = ds
        ds = cache[key]
        sampleids = np.sort(
            np.random.default_rng(20261130).choice(
                len(ds.test), size=min(a.samples, len(ds.test)), replace=False
            )
        )
        mode = cfg["train_mode"]
        interp = cfg["interp"]
        seed = int(cfg["seed"])
        dest = a.out / "_runs" / mode / interp / f"seed_{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        run_spec.update(
            model=digest(cp), anchor=digest(anchor_cp[seed]) if a.target_pair == "shared" else None
        )
        spec_file = dest / "run_spec.json"
        old_spec = json.loads(spec_file.read_text()) if spec_file.exists() else None
        if (dest / "DONE").exists() and old_spec == run_spec and not a.force:
            import pandas as pd

            allints.extend(pd.read_csv(dest / "intervals.csv").to_dict("records"))
            allcases.extend(pd.read_csv(dest / "cases.csv").to_dict("records"))
            print("[SKIP]", dest, flush=True)
            continue
        model = load_network(cp, cfg, device, len(ds.labels))
        if a.target_pair == "shared" and seed not in anchor_models:
            acp = anchor_cp[seed]
            acfg = json.loads((acp.parent / "config.json").read_text())
            anchor_models[seed] = load_network(acp, acfg, device, len(ds.labels))
        interval_rows = []
        case_rows = []
        for nobs in counts:
            for regime in regs:
                for pos, sample in enumerate(sampleids):
                    sample = int(sample)
                    fixed_pair = None
                    if a.target_pair == "shared":
                        cache_key = (seed, key, sample, nobs, regime)
                        fixed_pair = anchor_pairs.get(cache_key)
                        if fixed_pair is None:
                            anchor_ref = observed_reference(
                                ds.test[sample],
                                nobs,
                                regime,
                                seed=60697 + 7919 * sample + 31 * nobs,
                                kind="linear",
                                steps_per_gap=a.microsteps,
                            )
                            with torch.no_grad():
                                yy = anchor_models[seed].integrate(
                                    torch.as_tensor(anchor_ref["control"][None], device=device)
                                )
                                fixed_pair = tuple(int(x) for x in yy[0].topk(2).indices.tolist())
                            anchor_pairs[cache_key] = fixed_pair
                    ins, case = mechanism_case(
                        model,
                        ds.test[sample],
                        sample,
                        nobs,
                        regime,
                        cfg,
                        a.microsteps,
                        device,
                        target_pair=fixed_pair,
                    )
                    interval_rows.extend(ins)
                    case_rows.append(case)
                    if pos < a.example_plots:
                        plot_case(dest / f"case_n{nobs}_{regime}_sample{sample}.png", ins, case)
                    if (pos + 1) % max(1, min(16, len(sampleids))) == 0:
                        print(
                            f"[PROGRESS] {mode}/{interp}/seed{seed} n{nobs} {regime} {pos + 1}/{len(sampleids)}",
                            flush=True,
                        )
        write_csv(dest / "intervals.csv", interval_rows)
        write_csv(dest / "cases.csv", case_rows)
        spec_file.write_text(json.dumps(run_spec, indent=2))
        (dest / "DONE").write_text(f"cases={len(case_rows)}\n")
        allints.extend(interval_rows)
        allcases.extend(case_rows)
        print("[COMPLETE]", mode, interp, seed, "cases", len(case_rows), flush=True)
    summarize(a.out, allints, allcases)
    print("[ALL DONE] no checkpoints were modified")
