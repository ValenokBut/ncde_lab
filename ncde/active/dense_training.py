"""Strict DENSE-ONLY training for a 3-channel Neural CDE.

All training inputs contain every recorded time sample. Variable-length paths are
padded ONLY by repeating the final observed control value (dX=0), which does
not change an autonomous CDE. No sparse masks are generated during training,
model selection, or learning-rate scheduling.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def dense_batches(paths: list, labels, order, batch_size: int, device):
    """Bucket variable lengths to avoid GPU time wasted on terminal padding.

    All selected records are dense; no resampling of the original paths.
    """
    for offset in range(0, len(order), batch_size):
        ids = order[offset : offset + batch_size]
        group = [paths[int(i)] for i in ids]
        max_len = max(len(p) for p in group)
        x = np.empty((len(group), max_len, group[0].shape[1]), dtype=np.float32)
        for k, p in enumerate(group):
            x[k, : len(p)] = p
            x[k, len(p) :] = p[-1]
        yield (
            torch.from_numpy(x).to(device),
            torch.tensor(labels[ids], device=device, dtype=torch.long),
        )


def shuffled_length_buckets(paths: list, rng: np.random.Generator, batch_size: int):
    """Length bucketing reduces padding; randomizes examples and batch order."""
    ids = rng.permutation(len(paths))
    bucket_size = batch_size * 10
    chunks = []
    for start in range(0, len(ids), bucket_size):
        group = ids[start : start + bucket_size]
        group = group[np.argsort([len(paths[int(i)]) for i in group])]
        for off in range(0, len(group), batch_size):
            chunks.append(group[off : off + batch_size])
    rng.shuffle(chunks)
    return chunks


@torch.no_grad()
def evaluate_dense(model, paths, labels, device, batch_size: int = 16):
    """Evaluate ALL validation paths, at their ORIGINAL dense sampling."""
    model.eval()
    all_logits, all_ys = [], []
    order = np.argsort([len(p) for p in paths])
    for x, y in dense_batches(paths, labels, order, batch_size, device):
        logits = model.integrate(x)
        all_logits.append(logits.cpu())
        all_ys.append(y.cpu())
    pred = torch.cat(all_logits, dim=0)
    ys = torch.cat(all_ys)
    return dict(
        nll=float(F.cross_entropy(pred, ys).item()),
        accuracy=float((pred.argmax(-1) == ys).float().mean().item()),
        n=len(ys),
    )


def train_dense_only(
    model,
    data,
    device,
    seed: int,
    out_dir: Path,
    epochs=60,
    batch_size=24,
    lr=1e-3,
    patience=10,
    val_every=2,
):
    """Train dense-only, select best checkpoint ONLY by dense val NLL."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=4, min_lr=1e-5
    )
    path = out_dir / f"model_seed_{seed}.pt"
    history = []
    best_nll = float("inf")
    best_epoch = -1
    stale = 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        total = 0
        # IMPORTANT: no sparse masks, use full original trajectories exclusively.
        batches = shuffled_length_buckets(data.train, rng, batch_size)
        for ids in batches:
            for x, y in dense_batches(data.train, data.y_train, ids, batch_size, device):
                opt.zero_grad(set_to_none=True)
                logits = model.integrate(x)
                loss = F.cross_entropy(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite dense train loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_loss += float(loss.detach()) * len(y)
                total += len(y)
        record = {
            "epoch": epoch,
            "dense_train_nll": total_loss / max(total, 1),
            "seconds": time.time() - start,
            "lr": opt.param_groups[0]["lr"],
            "checkpoint_selection": "dense_validation_nll_ONLY",
            "training_input": "original_dense_only",
        }
        if epoch == 1 or epoch % val_every == 0 or epoch == epochs:
            validation = evaluate_dense(
                model, data.val, data.y_val, device, batch_size=min(batch_size, 16)
            )
            record.update(
                dense_validation_nll=validation["nll"],
                dense_validation_accuracy=validation["accuracy"],
            )
            sched.step(validation["nll"])
            if validation["nll"] < best_nll - 1e-5:
                best_nll = validation["nll"]
                best_epoch = epoch
                stale = 0
                torch.save(model.state_dict(), path)
            else:
                stale += 1
            print(
                f"epoch {epoch:03d}/{epochs} train(dense)={record['dense_train_nll']:.4f} "
                f"val(dense)={validation['nll']:.4f} val_acc={validation['accuracy']:.3f} "
                f"best={best_epoch} stale={stale} lr={record['lr']:.2g}",
                flush=True,
            )
        else:
            print(
                f"epoch {epoch:03d}/{epochs} train(dense)={record['dense_train_nll']:.4f}",
                flush=True,
            )
        history.append(record)
        pd.DataFrame(history).to_csv(out_dir / f"training_history_seed_{seed}.csv", index=False)
        if epoch >= 14 and stale >= patience:
            print("Early stop: dense validation NLL did not improve.", flush=True)
            break
    if best_epoch < 0:
        raise RuntimeError("Dense-only checkpoint was never saved")
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    info = {
        "best_epoch": best_epoch,
        "best_dense_validation_nll": best_nll,
        "dense_validation": evaluate_dense(
            model, data.val, data.y_val, device, batch_size=min(batch_size, 16)
        ),
        "training": "100% original dense inputs",
        "checkpoint_selection": "dense validation NLL only",
    }
    (out_dir / f"dense_training_summary_seed_{seed}.json").write_text(
        __import__("json").dumps(info, indent=2)
    )
    return info
