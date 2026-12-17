#!/usr/bin/env python3
"""Post-training study of signed c_i^{jk} and empirical top-k response effects.

NO training, active sensing, geometry augmentation, or additional objectives.
All perturbations are for post-hoc diagnostics, in a fixed C2 bump family.
The 'actual' top-k effect is the full nonlinear NeuralCDE response to an
EXPLICIT preselected bracket-aligned pair, NOT the maximum over all paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from ncde.brackets import predicted_pair_target, reference_forward, score_from_target
from ncde.checkpoints import digest, discover, load_network, resolve_data
from ncde.data import load_data, load_synthetic
from ncde.paths import NOBS, add_bumps, bump_amplitude, observed_reference
from ncde.runtime import resolve_device, write_csv


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py hotspots")
    p.add_argument("--data", type=Path)
    p.add_argument("--seeds", help="Comma-separated seed filter")
    p.add_argument("--checkpoint-root", "--root", dest="root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("analysis"))
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument(
        "--samples",
        type=int,
        default=48,
        help="Same held-out examples for all 4 model conditions and 3 seeds",
    )
    p.add_argument("--microsteps", type=int, default=8)
    p.add_argument("--forward-batch", type=int, default=32)
    p.add_argument("--max-example-plots", type=int, default=2)
    p.add_argument(
        "--cap",
        type=float,
        default=0.25,
        help="Fixed amplitude cap; not a physical speed certificate",
    )
    p.add_argument("--reference-h", type=float, default=0.125)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def rank_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.ptp(a) < 1e-10 or np.ptp(b) < 1e-10:
        return np.nan
    return float(spearmanr(a, b).statistic)


def forward_masks(model, ref, coefficient_vectors, q, masks, top_a, top_b, batch_size):
    """For each gap-mask, evaluate nonlinear CDE on + and - constructed paths.

    Returns gap of target margin between +/- paths, and greatest margin reduction
    from their baseline pair. No optimization or linearized output used here.
    """
    masks = np.asarray(masks, dtype=np.float32)
    full = coefficient_vectors[None, :, :] * torch.as_tensor(masks, device=ref.device)[:, :, None]
    n = len(masks)
    outputs = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            cc = full[start : start + batch_size]
            b = ref.expand(len(cc), -1, -1)
            pp = model.integrate(add_bumps(b, cc, q))
            mm = model.integrate(add_bumps(b, -cc, q))
            outputs.append(
                torch.stack([pp[:, top_a] - pp[:, top_b], mm[:, top_a] - mm[:, top_b]], dim=1).cpu()
            )
    return torch.cat(outputs).numpy()


def plot_one(out, rc, tt, x_observed, c, C, H, gap_lengths, local_abs, top3):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    len(C)
    mid = (tt[:-1] + tt[1:]) / 2
    fig, ax = plt.subplots(
        4, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.2, 1.0, 1.1]}
    )
    for i in top3:
        for a in ax:
            a.axvspan(tt[i], tt[i + 1], color="#eca84c", alpha=0.14)
    for j in range(x_observed.shape[1]):
        ax[0].plot(tt, x_observed[:, j], ".-", ms=3, label=f"input {j}", lw=1)
    ax[0].legend(fontsize=8, ncol=3, loc="upper right")
    ax[0].set_ylabel("Observed channels")
    for k, name in enumerate(("c01", "c02", "c12")):
        ax[1].plot(mid, c[:, k], "o-", label=name, lw=1.5, ms=3)
    ax[1].axhline(0, color="gray", linewidth=0.8)
    ax[1].set_ylabel("Signed bracket c_i")
    ax[1].legend(fontsize=8, ncol=3)

    def rel(x):
        return np.asarray(x) / max(float(np.max(x)), 1e-10)

    ax[2].plot(mid, rel(C), "o-", label="||c|| / max")
    ax[2].plot(mid, rel(H), "s-", label="H / max")
    ax[2].plot(mid, rel(local_abs), "x--", label="true local pair gap / max")
    ax[2].set_ylabel("Normalized to own max")
    ax[2].legend(fontsize=8, ncol=3)
    ax[3].bar(mid, gap_lengths, width=0.85 * gap_lengths, alpha=0.6)
    ax[3].set_ylabel("Gap length")
    ax[3].set_xlabel("Normalized original time")
    for a in ax:
        a.grid(alpha=0.12)
    fig.suptitle(rc + " | orange shading: top-3 H", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def audit_one(model, model_cfg, ds, device, a, run_dir):
    interpolation = model_cfg["interp"]
    seed = int(model_cfg["seed"])
    mode = model_cfg["train_mode"]
    q = a.microsteps
    rng = np.random.default_rng(20261130)
    sampleids = np.sort(rng.choice(len(ds.test), size=min(a.samples, len(ds.test)), replace=False))
    intervals = []
    cases = []
    topk = []
    made = 0
    for nobs in NOBS:
        for regime in ("uniform", "irregular"):
            for pos, sample in enumerate(sampleids):
                sample = int(sample)
                raw = ds.test[sample]
                ref0 = observed_reference(
                    raw,
                    nobs,
                    regime,
                    seed=60697 + 7919 * sample + 31 * nobs,
                    kind=interpolation,
                    steps_per_gap=q,
                )
                G = len(ref0["lengths"])
                T = ref0["times"]
                L = ref0["lengths"]
                W = ref0["wdx"]
                amp = bump_amplitude(L, a.cap, a.reference_h)
                ref = torch.as_tensor(ref0["control"][None], device=device)
                tw = torch.as_tensor(W[None], device=device)
                ta = torch.as_tensor(amp[None], device=device)
                with torch.enable_grad():
                    states, logits = reference_forward(model, ref, True)
                    target, ta_idx, tb_idx = predicted_pair_target(logits)
                    coeff, w, H_t = score_from_target(model, states, target, q, tw, ta)
                Cvec = coeff.detach()[0].cpu().numpy()
                w = w.detach()[0]
                H = H_t.detach()[0].cpu().numpy()
                C = np.linalg.norm(Cvec, axis=1)
                geo = (16 / 35) * amp * np.linalg.norm(W, axis=1)
                direction = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                signedcoeff = torch.as_tensor(amp, device=device)[:, None] * direction
                ac = int(ta_idx.item())
                bc = int(tb_idx.item())
                base_margin = float(target.detach())
                h_order = np.argsort(-H, kind="stable")
                c_order = np.argsort(-C, kind="stable")
                len_order = np.argsort(-L, kind="stable")
                rand_order = np.random.default_rng(
                    100009 + sample * 977 + nobs * 131 + ("irregular" == regime) * 8191
                ).permutation(G)
                orders = {"H": h_order, "C": c_order, "longest": len_order, "random": rand_order}
                # Batch nonlinear evaluations: all individual gaps, all-k for each ranking,
                # and complement-of-H-top-k; + and - receive the same mask budget.
                masks = []
                tags = []
                for i in range(G):
                    mask = np.zeros(G, dtype=np.float32)
                    mask[i] = 1
                    masks.append(mask)
                    tags.append(("local", i))
                masks.append(np.ones(G, dtype=np.float32))
                tags.append(("all", G))
                for r, ordering in orders.items():
                    for k in range(1, G + 1):
                        mask = np.zeros(G, dtype=np.float32)
                        mask[ordering[:k]] = 1
                        masks.append(mask)
                        tags.append((r, k))
                for k in range(1, G):
                    mask = np.ones(G, dtype=np.float32)
                    mask[h_order[:k]] = 0
                    masks.append(mask)
                    tags.append(("remaining_H", k))
                margins = forward_masks(model, ref, signedcoeff, q, masks, ac, bc, a.forward_batch)
                pair_gap = np.abs(margins[:, 0] - margins[:, 1])
                margin_reduction = np.maximum(0, base_margin - margins.min(axis=1))
                values = {
                    tag: (float(pair_gap[i]), float(margin_reduction[i]))
                    for i, tag in enumerate(tags)
                }
                local = np.array([values["local", i][0] for i in range(G)])
                all_effect = values["all", G][0]
                group = dict(
                    mode=mode,
                    interp=interpolation,
                    seed=seed,
                    nobs=nobs,
                    regime=regime,
                    sample=sample,
                    classes=f"{ac}-{bc}",
                    label=int(ds.y_test[sample]),
                    reference_margin=base_margin,
                    gaps=G,
                )
                for i in range(G):
                    intervals.append(
                        dict(
                            **group,
                            gap=i,
                            t_left=T[i],
                            t_mid=(T[i] + T[i + 1]) / 2,
                            t_right=T[i + 1],
                            length=L[i],
                            chord=float(
                                np.linalg.norm(raw[ref0["index"][i + 1]] - raw[ref0["index"][i]])
                            ),
                            c01=Cvec[i, 0],
                            c02=Cvec[i, 1],
                            c12=Cvec[i, 2],
                            C=C[i],
                            amp=amp[i],
                            geometry=geo[i],
                            H=H[i],
                            actual_local_pair_gap=local[i],
                            top3=int(i in h_order[: min(3, G)]),
                        )
                    )
                sel = h_order[: min(3, G)]
                cases.append(
                    dict(
                        **group,
                        top3_H_share=float(H[sel].sum() / max(H.sum(), 1e-12)),
                        top3_local_effect_share=float(local[sel].sum() / max(local.sum(), 1e-12)),
                        top3_overlaps_longest=int(len(set(sel) & set(len_order[: len(sel)]))),
                        rho_H_length=rank_corr(H, L),
                        rho_C_length=rank_corr(C, L),
                        rho_H_local=rank_corr(H, local),
                        rho_C_local=rank_corr(C, local),
                        concentration_H_top1=float(H.max() / max(H.sum(), 1e-12)),
                        all_constructed_pair_gap=all_effect,
                        signed_c_total_variation=float(np.abs(np.diff(Cvec, axis=0)).sum()),
                        sign_changes_c01=int(np.sum(Cvec[1:, 0] * Cvec[:-1, 0] < 0)),
                        sign_changes_c02=int(np.sum(Cvec[1:, 1] * Cvec[:-1, 1] < 0)),
                        sign_changes_c12=int(np.sum(Cvec[1:, 2] * Cvec[:-1, 2] < 0)),
                    )
                )
                for (r, k), (gap, red) in values.items():
                    if r == "local":
                        continue
                    if r == "all":
                        row = dict(
                            **group,
                            ranker="all",
                            k=G,
                            k_fraction=1.0,
                            H_share=1.0,
                            local_effect_share=1.0,
                            actual_pair_gap=gap,
                            margin_reduction=red,
                            relative_to_all=1.0,
                            ratio_defined=int(all_effect > 1e-4),
                        )
                    else:
                        if r == "remaining_H":
                            ids = np.setdiff1d(np.arange(G), h_order[:k])
                            num_selected = len(ids)
                        else:
                            ids = orders[r][:k]
                            num_selected = k
                        row = dict(
                            **group,
                            ranker=r,
                            k=k,
                            k_fraction=num_selected / G,
                            H_share=float(H[ids].sum() / max(H.sum(), 1e-12)),
                            local_effect_share=float(local[ids].sum() / max(local.sum(), 1e-12)),
                            actual_pair_gap=gap,
                            margin_reduction=red,
                            relative_to_all=float(gap / all_effect)
                            if all_effect > 1e-4
                            else np.nan,
                            ratio_defined=int(all_effect > 1e-4),
                        )
                    topk.append(row)
                if pos < a.max_example_plots and regime == "irregular":
                    pic = (
                        run_dir / f"{interpolation}_{mode}_seed{seed}_nobs{nobs}_sample{sample}.png"
                    )
                    plot_one(
                        pic,
                        f"{interpolation}/{mode}/seed{seed} | nobs={nobs} | sample={sample}",
                        T,
                        raw[ref0["index"]],
                        Cvec,
                        C,
                        H,
                        L,
                        local,
                        sel,
                    )
                    made += 1
                if (pos + 1) % max(1, min(16, len(sampleids))) == 0:
                    print(
                        f"[HOTSPOT] {mode}/{interpolation}/seed{seed} {regime}/{nobs} {pos + 1}/{len(sampleids)}",
                        flush=True,
                    )
    write_csv(run_dir / "intervals.csv", intervals)
    write_csv(run_dir / "cases.csv", cases)
    write_csv(run_dir / "topk.csv", topk)
    (run_dir / "DONE").write_text(f"cases={len(cases)}\nplots={made}\n")
    return len(cases)


def main(argv=None):
    a = args_parse(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(a.device)
    runs = discover(a.root, a.seeds)
    if not runs:
        raise SystemExit(f"No checkpoints in {a.root}")
    cache = {}
    for checkpoint in runs:
        cfg = json.loads((checkpoint.parent / "config.json").read_text())
        if bool(cfg.get("synthetic", False)):
            data_key = "synthetic"
            data = cache.setdefault(data_key, load_synthetic(seed=20261105, channels=3))
        else:
            data_key = str(cfg.get("data", ""))
            data = cache.get(data_key)
            if data is None:
                data_path = resolve_data(cfg, a.data)
                data = load_data(data_path, seed=20261105, channels=3)
                cache[data_key] = data
        mode = cfg["train_mode"]
        interp = cfg["interp"]
        seed = int(cfg["seed"])
        run_dir = a.out / mode / interp / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        signature = dict(
            samples=a.samples,
            microsteps=a.microsteps,
            cap=a.cap,
            reference_h=a.reference_h,
            forward_batch=a.forward_batch,
            model=digest(checkpoint),
            data=None if data_key == "synthetic" else digest(resolve_data(cfg, a.data)),
        )
        spec = run_dir / "run_spec.json"
        if (run_dir / "DONE").exists() and not a.force:
            if not spec.exists() or json.loads(spec.read_text()) != signature:
                raise ValueError(f"Incompatible hotspot run in {run_dir}")
            print("[HOTSPOT SKIP COMPLETE]", run_dir, flush=True)
            continue
        (run_dir / "DONE").unlink(missing_ok=True)
        spec.write_text(json.dumps(signature, indent=2))
        model = load_network(checkpoint, cfg, device, len(data.labels))
        print("[HOTSPOT START]", mode, interp, seed, "device", device, flush=True)
        n = audit_one(model, cfg, data, device, a, run_dir)
        print("[HOTSPOT COMPLETE]", mode, interp, seed, n, flush=True)
    print("[DONE] Raw hotspot tables saved. Run python main.py summarize", flush=True)
