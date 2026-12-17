"""Recompute pre-attack predictions on the held-out records, one path per solver call."""

import json
from pathlib import Path

import pandas as pd
import torch

from ncde.checkpoints import load_network
from ncde.data import load_data
from ncde.robustness.robust import build_sample


@torch.inference_mode()
def replay(
    reference: Path,
    count: int,
    weights=Path("weights/robust"),
    data=Path("data/CharacterTrajectories.zip"),
):
    if not 1 <= count <= 500:
        raise ValueError("Choose 1 to 500 records per checkpoint")
    ds = load_data(data, 20261105, channels=3)
    results = []
    for branch in ("clean", "random_full", "bracket_select5"):
        directory = weights / branch
        cfg = json.loads((directory / "train_config.json").read_text())
        model = load_network(directory / "best.pt", cfg, "cpu", len(ds.labels), frozen=True)
        audit = (
            pd.read_csv(reference / "robust" / branch / "audit.csv").query("eps == 0").head(count)
        )
        if len(audit) != count or audit.test_id.nunique() != count:
            raise ValueError(f"Incomplete reference predictions for {branch}")
        for row in audit.itertuples():
            j = row.test_id
            y = int(ds.y_test[j])
            if y != row.true_class:
                raise ValueError(f"Dataset split differs at index {j}")
            path = build_sample(
                ds.test[j], row.eval_nobs, cfg["grid"], "cubic", row.regime, seed=12345 + 7919 * j
            )
            logits = model.integrate(torch.from_numpy(path["x"][None]))
            nll = -torch.log_softmax(logits, dim=-1)[0, y].item()
            results.append(
                dict(
                    branch=branch,
                    test_id=j,
                    prediction=logits.argmax().item(),
                    saved=row.clean_pred,
                    abs_nll_diff=abs(nll - row.clean_nll),
                )
            )
        print(f"{branch}  {len(audit)} predictions", flush=True)
    return pd.DataFrame(results)
