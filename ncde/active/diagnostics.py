"""Post-training diagnostics. NEVER used to choose checkpoint or training samples."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ncde.data import init_indices


@torch.no_grad()
def sparse_headroom(model, data, device, seed: int, batch_size=20):
    """Uniform and irregular evaluation on VAL only, plus exact dense reference.

    Diagnostic only: model selection strictly used dense VAL NLL.
    """
    model.eval()
    rows = []
    modes = [
        ("uniform", 3),
        ("uniform", 5),
        ("uniform", 9),
        ("uniform", 17),
        ("irregular", 5),
        ("irregular", 9),
        ("dense", 0),
    ]
    for regime, n_initial in modes:
        logits = []
        ys = []
        for i, p in enumerate(data.val):
            if regime == "dense":
                obs = p
            else:
                idx = init_indices(len(p), n_initial, regime, seed + i * 701 + n_initial)
                obs = p[idx]
            z = model.integrate(torch.from_numpy(obs[None]).to(device))[0]
            logits.append(z.cpu())
            ys.append(int(data.y_val[i]))
        scores = torch.stack(logits)
        labels = torch.tensor(ys)
        rows.append(
            {
                "regime": regime,
                "n_observations": n_initial if regime != "dense" else -1,
                "n_val": len(ys),
                "accuracy": float((scores.argmax(1) == labels).float().mean()),
                "nll": float(F.cross_entropy(scores, labels)),
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def solver_check(model, data, device, seed: int, n_val=10):
    """Self-convergence RK4 / vs 2x control-space resolution on VAL."""
    model.eval()
    rng = np.random.default_rng(seed + 504)
    ids = rng.choice(len(data.val), size=min(len(data.val), n_val), replace=False)
    rows = []
    for i in ids:
        p = data.val[int(i)]
        for kind, k in [("u5", 5), ("u9", 9), ("dense", None)]:
            obs = p if k is None else p[init_indices(len(p), k, "uniform", seed + int(i) + k)]
            x = torch.as_tensor(obs[None], device=device)
            a = model.integrate(x, max_dx=model.max_dx)[0]
            b = model.integrate(x, max_dx=model.max_dx / 2)[0]
            rows.append(
                {
                    "sample_id": int(i),
                    "regime": kind,
                    "max_abs_logit_diff": float((a - b).abs().max()),
                    "same_class": int(a.argmax() == b.argmax()),
                }
            )
    return pd.DataFrame(rows)
