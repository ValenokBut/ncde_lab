"""One strict checkpoint format reader for training and scientific audits."""

import hashlib
import json
from pathlib import Path

import torch

from ncde.model import NeuralCDE


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def guard_training(directory, args):
    config = directory / "config.json"
    if args.force:
        return
    if not config.is_file():
        if any((directory / name).exists() for name in ("best.pt", "last.pt", "DONE")):
            raise ValueError(f"Missing config for existing run in {directory}")
        return
    old = json.loads(config.read_text())
    ignore = {"device", "force", "out", "checkpoint_root", "data"}
    changes = [k for k, v in vars(args).items() if k not in ignore and old.get(k) != v]
    if changes:
        raise ValueError(
            f"Training options changed in {directory} ({', '.join(changes)}). Choose a fresh output."
        )


def resolve_data(config, override=None):
    if override is not None:
        path = Path(override)
    else:
        saved = Path(config.get("data") or ".")
        path = saved if saved.is_file() else Path("data/CharacterTrajectories.zip")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Pass --data PATH.")
    if config.get("data_hash") and digest(path) != config["data_hash"]:
        raise ValueError("Dataset hash differs from training.")
    return path


def discover(root, seeds=None):
    files = sorted(p for p in root.rglob("best.pt") if (p.parent / "config.json").is_file())
    requested = None if seeds is None else set(map(int, seeds.split(",")))
    result = []
    found = set()
    for path in files:
        cfg = json.loads((path.parent / "config.json").read_text())
        if "train_mode" not in cfg:
            continue
        key = (cfg["train_mode"], cfg["interp"], int(cfg["seed"]))
        if requested is not None and key[-1] not in requested:
            continue
        if key in found:
            raise ValueError(f"Duplicate checkpoint for {key}")
        found.add(key)
        result.append(path)
    if requested and (missing := requested - {k[-1] for k in found}):
        raise FileNotFoundError(f"Missing seeds {sorted(missing)} in {root}")
    return result


def select(root, mode, interp, seed, direct=None):
    path = Path(direct) if direct else Path(root) / mode / interp / f"seed_{seed}" / "best.pt"
    meta = path.parent / "config.json"
    if not path.is_file() or not meta.is_file():
        raise FileNotFoundError(
            f"Expected {path} and {meta}. Use --checkpoint-root or train this configuration first."
        )
    config = json.loads(meta.read_text())
    for key, expected in [("train_mode", mode), ("interp", interp), ("seed", seed)]:
        if config.get(key) != expected:
            raise ValueError(f"{meta} has {key}={config.get(key)}, expected {expected}")
    return path, config


def read_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("model", "model_state_dict", "state_dict"):
        if isinstance(state.get(k), dict):
            state = state[k]
            break
    for prefix in ("module.", "_orig_mod.", "model."):
        if state and all(k.startswith(prefix) for k in state):
            state = {k.removeprefix(prefix): v for k, v in state.items()}
    return state


def load_network(path, config, device, classes=None, *, frozen=False):
    state = read_state(path)
    count = int(state["readout.3.weight"].shape[0])
    if classes is not None and classes != count:
        raise ValueError(f"Expected {classes} classes, found {count} in {path}")
    model = NeuralCDE(
        count,
        hidden=int(config.get("hidden", state["field.fc1.weight"].shape[1])),
        width=int(config.get("width", state["field.fc1.weight"].shape[0])),
        max_dx=float(config.get("max_dx", 0.35)),
        min_substeps=int(config.get("min_substeps", 2)),
        endpoint=config.get("arch", "original") != "no_endpoint",
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    if frozen:
        model.requires_grad_(False)
    return model
