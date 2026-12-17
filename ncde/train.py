"""Train one dense or mixed NCDE. The checkpoint is selected by validation NLL."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from ncde.data import load_data, load_synthetic
from ncde.model import NeuralCDE
from ncde.paths import NOBS, batched_fixed, mixed_training_epoch
from ncde.runtime import resolve_device, seed_all, write_csv


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python main.py train")
    p.add_argument("--train-mode", required=True, choices=["dense", "mixed"])
    p.add_argument("--interp", required=True, choices=["linear", "cubic"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out",
        type=Path,
        help="Exact run directory. Defaults to CHECKPOINT_ROOT/MODE/INTERP/seed_N",
    )
    p.add_argument("--checkpoint-root", type=Path, default=Path("runs"))
    p.add_argument("--data", type=Path, default=Path("data/CharacterTrajectories.zip"))
    p.add_argument("--synthetic", action="store_true", help="Only for program smoke checks")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--min-epochs", type=int, default=18)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument(
        "--grid",
        type=int,
        default=192,
        help="Numerical solver mesh; interpolation uses ALL recorded knots for dense",
    )
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--max-dx", type=float, default=0.35)
    p.add_argument("--min-substeps", type=int, default=2)
    p.add_argument(
        "--train-only", action="store_true", help="Stop after validation and checkpoint selection"
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def metric(logits, y):
    labels = y.cpu().numpy()
    pred = logits.argmax(-1).cpu().numpy()
    return dict(
        nll=float(F.cross_entropy(logits, y).item()),
        accuracy=float(np.mean(pred == labels)),
        macro_f1=float(f1_score(labels, pred, average="macro", zero_division=0)),
    )


@torch.no_grad()
def forward_dataset(model, x, y, device, batch_size):
    model.eval()
    logits = []
    for start in range(0, len(x), batch_size):
        z = torch.as_tensor(x[start : start + batch_size], device=device)
        logits.append(model.integrate(z).detach().cpu())
    return metric(torch.cat(logits), torch.as_tensor(y, dtype=torch.long))


def save_ckpt(path, model, optimizer, epoch, best, best_epoch, stale):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best": best,
            "best_epoch": best_epoch,
            "stale": stale,
        },
        tmp,
    )
    os.replace(tmp, path)


def main(argv=None):
    a = args_parse(argv)
    if a.grid < 24:
        raise SystemExit("--grid must be >=24")
    if a.epochs < 1 or a.batch < 1:
        raise ValueError("Positive epochs and batch size required")
    if a.out is None:
        a.out = a.checkpoint_root / a.train_mode / a.interp / f"seed_{a.seed}"
    from ncde.checkpoints import digest, guard_training

    a.data_hash = None if a.synthetic else digest(a.data)
    guard_training(a.out, a)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.force:
        for name in ["DONE", "last.pt", "best.pt", "history.csv", "test.csv"]:
            p = a.out / name
            if p.exists():
                p.unlink()
    if (a.out / "DONE").exists():
        print("SKIP COMPLETE", a.out, flush=True)
        return
    device = resolve_device(a.device)
    seed_all(a.seed)
    ds = (
        load_synthetic(seed=20261105, channels=3)
        if a.synthetic
        else load_data(a.data, seed=20261105, channels=3)
    )
    model = NeuralCDE(
        len(ds.labels),
        hidden=a.hidden,
        width=a.width,
        max_dx=a.max_dx,
        min_substeps=a.min_substeps,
        channels=3,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg.update(
        {
            "data_split": ds.split_kind,
            "n_train": len(ds.train),
            "n_val": len(ds.val),
            "n_test": len(ds.test),
            "dataset_seed": 20261105,
            "classes": ds.labels,
            "pipeline": "original NeuralCDE, one fixed architecture",
            "train_policy": "dense: all raw knots; mixed: equally likely full/5/8/13/17 and random times",
            "checkpoint_metric": "0.5*full_val_NLL+0.5*fixed_mixed_val_NLL",
        }
    )
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(
        "[DATA]",
        ds.split_kind,
        len(ds.train),
        len(ds.val),
        len(ds.test),
        "device",
        device,
        flush=True,
    )
    full_train, _ = batched_fixed(ds.train, ds.y_train, a.interp, a.grid, None, "uniform", 0)
    full_val, _ = batched_fixed(ds.val, ds.y_val, a.interp, a.grid, None, "uniform", 0)
    # Fixed and identical validation sparse views for all models/conditions; no test label access.
    sparse_val, _ = mixed_training_epoch(
        ds.val, full_val, epoch=12345, seed=29107, kind=a.interp, grid=a.grid
    )
    start = 1
    best = float("inf")
    best_epoch = 0
    stale = 0
    if (a.out / "last.pt").exists():
        ck = torch.load(a.out / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start = int(ck["epoch"]) + 1
        best = float(ck["best"])
        best_epoch = int(ck["best_epoch"])
        stale = int(ck["stale"])
        print("[RESUME] epoch", start, flush=True)
    history = []
    if (a.out / "history.csv").exists():
        with open(a.out / "history.csv", newline="") as f:
            history = list(csv.DictReader(f))
    for epoch in range(start, a.epochs + 1):
        starttime = time.perf_counter()
        model.train()
        if a.train_mode == "dense":
            xx = full_train
        else:
            xx, _ = mixed_training_epoch(ds.train, full_train, epoch, a.seed, a.interp, a.grid)
        ids = np.random.default_rng(a.seed * 100003 + epoch * 907).permutation(len(xx))
        total = 0.0
        correct = 0
        count = 0
        for st in range(0, len(ids), a.batch):
            sel = ids[st : st + a.batch]
            bx = torch.as_tensor(xx[sel], device=device)
            by = torch.as_tensor(ds.y_train[sel], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model.integrate(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(sel)
            correct += int((logits.argmax(-1) == by).sum())
            count += len(sel)
        vfull = forward_dataset(model, full_val, ds.y_val, device, a.eval_batch)
        vmixed = forward_dataset(model, sparse_val, ds.y_val, device, a.eval_batch)
        score = (vfull["nll"] + vmixed["nll"]) / 2
        improved = score < best - 1e-5
        if improved:
            best = score
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        row = dict(
            epoch=epoch,
            train_loss=total / count,
            train_accuracy=correct / count,
            val_full_nll=vfull["nll"],
            val_mixed_nll=vmixed["nll"],
            val_full_accuracy=vfull["accuracy"],
            val_mixed_accuracy=vmixed["accuracy"],
            val_score=score,
            best_epoch=best_epoch,
            seconds=time.perf_counter() - starttime,
        )
        history.append(row)
        write_csv(a.out / "history.csv", history)
        save_ckpt(a.out / "last.pt", model, optimizer, epoch, best, best_epoch, stale)
        if improved:
            save_ckpt(a.out / "best.pt", model, optimizer, epoch, best, best_epoch, stale)
        print(
            f"[TRAIN] {a.train_mode}/{a.interp}/seed{a.seed} epoch={epoch}/{a.epochs} "
            f"loss={row['train_loss']:.4f} score={score:.4f} "
            f"val_full_acc={vfull['accuracy']:.3f} val_mix_acc={vmixed['accuracy']:.3f} "
            f"best={best_epoch} sec={row['seconds']:.1f}",
            flush=True,
        )
        if epoch >= a.min_epochs and stale >= a.patience:
            print("[EARLY STOP]", epoch, flush=True)
            break
    if not (a.out / "best.pt").exists():
        raise RuntimeError("No best checkpoint")
    if a.train_only:
        (a.out / "DONE").write_text(f"best_epoch={best_epoch}\nbest_val_score={best}\n")
        return
    model.load_state_dict(
        torch.load(a.out / "best.pt", map_location=device, weights_only=True)["model"]
    )
    test_rows = []
    for obs, regime in [(None, "full")] + [(n, r) for n in NOBS for r in ["uniform", "irregular"]]:
        x, _ = batched_fixed(
            ds.test,
            ds.y_test,
            a.interp,
            a.grid,
            obs,
            "uniform" if obs is None else regime,
            seed=60697,
        )
        m = forward_dataset(model, x, ds.y_test, device, a.eval_batch)
        row = dict(
            train_mode=a.train_mode,
            interpolation=a.interp,
            seed=a.seed,
            nobs="full" if obs is None else int(obs),
            regime=regime,
            **m,
        )
        test_rows.append(row)
        print("[EVAL]", row, flush=True)
    write_csv(a.out / "test.csv", test_rows)
    (a.out / "DONE").write_text(f"best_epoch={best_epoch}\nbest_val_score={best}\n")
    print("[COMPLETE]", a.out, flush=True)
